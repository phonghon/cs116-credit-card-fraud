"""E17: fixed Per-Value/Multiscale TE, matched shallow LightGBM, guarded nested CV."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='2'
import argparse,json,sys,time,threading,traceback,subprocess,gc,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import psutil,joblib,lightgbm as lgb
from threadpoolctl import threadpool_limits,threadpool_info
from src.common import ROOT,sha256,save_json,load_config
from src.per_value_hierarchical_te import ORIGINAL,FEATURES,PV_FEATURES,MULTI_FEATURES,prepare,validate_frame
from src.digit_key_target_encoder import FEATURE_NAMES,index_hash
from src.shallow_training import convergence,inspect_model
from src.public_methods_math import verify_splits,metrics,align_oof
from scripts.run_tabm_pilot import cv_splits,cv_validate_a1,supervise_pilot
from scripts.run_classical_ml_benchmark import atomic_model,atomic_csv,worker_watchdog,telemetry_records
from scripts.catboost_process_tree_watchdog import safe_publish_json

OUT=ROOT/'results/evaluations/experiment17_per_value_hierarchical_te';PROTOCOL=OUT/'representation_protocol.json'
P10=ROOT/'configs/experiment10_digit_te_protocol.json'
START_RAM=3*1024**3;MIN_RAM=2*1024**3;MAX_RSS=3*1024**3;BUDGET=10800


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def publish(p,v):safe_publish_json(p,v)


class Lock:
    def __enter__(self):
        OUT.mkdir(parents=True,exist_ok=True);self.f=(OUT/'runner.lock').open('a+b');self.f.seek(0,2)
        if self.f.tell()==0:self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        import msvcrt
        try:msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:self.f.close();raise RuntimeError('Experiment17 runner/report đang chạy')
        return self
    def __exit__(self,*args):
        import msvcrt
        self.f.seek(0);msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1);self.f.close()


def sample():
    m=psutil.Process().memory_info()
    return dict(time_unix=time.time(),rss_bytes=m.rss,private_bytes=getattr(m,'private',0),available_ram_bytes=psutil.virtual_memory().available)


def memory_reason(state,start=False):
    if state['available_ram_bytes']<(START_RAM if start else MIN_RAM):return 'Available RAM <3GiB start target' if start else 'Available RAM <2GiB hard guard'
    if state['rss_bytes']>MAX_RSS:return 'RSS >3GiB'
    return None


def active_revision():
    path=OUT/'operational_amendment_01.json'
    return sha256(path) if path.exists() else 'original'


def verify():
    p=read(PROTOCOL);assert sha256(PROTOCOL)==read(OUT/'protocol_manifest.json')['sha256']
    sources=dict(p['sources']);amend=OUT/'operational_amendment_01.json'
    if amend.exists():
        a=read(amend);assert sha256(amend)==read(OUT/'operational_amendment_manifest.json')['sha256'] and a['original_protocol_sha256']==sha256(PROTOCOL)
        assert a['model_fits_before_amendment']==0 and a['candidate_scores_seen']==[] and a['scientific_parameters_changed'] is False
        for name,h in a['sources'].items():
            assert name in sources and sha256(ROOT/a['archived_sources'][name]['path'])==sources[name]
            assert a['archived_sources'][name]['sha256']==sources[name];sources[name]=h
    reporting=OUT/'reporting_amendment_02.json'
    if reporting.exists():
        import ast
        a=read(reporting);assert sha256(reporting)==read(OUT/'reporting_amendment_manifest.json')['sha256'] and a['original_protocol_sha256']==sha256(PROTOCOL)
        assert a['reporting_only'] and a['scientific_parameters_changed'] is False
        for name,h in a['sources'].items():
            archived=ROOT/a['archived_sources'][name]['path'];assert sha256(archived)==sources[name]
            if name.endswith('run_per_value_hierarchical_te.py'):
                def protected(path):
                    tree=ast.parse(path.read_text(encoding='utf-8'))
                    return [ast.dump(n,include_attributes=False) for n in tree.body if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) or n.name not in ['verify','collect']]
                assert protected(archived)==protected(ROOT/name),'Training/guards/gates/CLI changed in reporting amendment'
            else:assert name=='src/per_value_hierarchical_reporting.py'
            sources[name]=h
    for name,h in {**sources,**p['inputs']}.items():assert sha256(ROOT/name)==h,name
    assert p['features']==FEATURES and p['parameters']==read(P10)['parameters']
    for package,value in p['versions'].items():assert metadata.version(package)==value
    assert p['resources']==dict(threads=2,sequential=True,start_available_bytes=START_RAM,min_available_bytes=MIN_RAM,max_combined_rss_bytes=MAX_RSS,active_worker_seconds=BUDGET)
    return p


def verify_control(truth):
    """Reuse the E14 A1 replay only if it is the exact E10 inner control, never a public prediction."""
    old=read(P10);split=cv_splits(42);i,j=split['inner_train_1'],split['inner_valid_1']
    baseline=read(ROOT/'results/evaluations/experiment10_digit_te/folds/digit_te_seed42_1.json')
    folder=ROOT/'results/evaluations/experiment14_generator_te/fits/screen_A1';meta=read(folder/'complete.json')
    assert meta['parameters']==old['parameters'] and meta['feature_count']==42
    assert meta['best_iteration']==baseline['best_iteration'] and meta['max_rounds']==6000
    assert meta['evaluated_rounds']==baseline['evaluated_rounds'] and meta['converged']
    schema=read(folder/'model_schema.json');assert schema==baseline['inner_schema'] and schema['features']==FEATURES['C0']
    for name,h in meta['files'].items():assert sha256(folder/name)==h
    cache=ROOT/meta['cache_path'];assert sha256(cache/'complete.json')==meta['cache_sha256']
    for name,h in read(cache/'complete.json')['files'].items():assert sha256(cache/name)==h
    key=read(cache/'complete.json')['key'];assert key['phase']=='inner'
    assert key['training_index_sha256']==index_hash(i) and key['validation_index_sha256']==index_hash(j)
    proof=read(cache/'integrity.json')['original'];assert proof['training_index_sha256']==index_hash(i) and proof['validation_index_sha256']==index_hash(j)
    assigned=np.load(cache/'encoder_folds.npy');assert len(assigned)==len(i)
    for part in proof['encoder_folds']:
        fit=i[assigned!=part['encoding_fold']];assert abs(part['prior']-truth.is_fraud.to_numpy()[fit].mean())<1e-15
    pred=np.load(folder/'prediction.npy');scores=metrics(truth.is_fraud.to_numpy()[j],pred)
    assert abs(scores['roc_auc']-baseline['inner_best_auc'])<1e-12
    assert abs(scores['roc_auc']-meta['roc_auc'])<1e-12 and abs(scores['average_precision']-meta['average_precision'])<1e-12
    trained=read(ROOT/'results/evaluations/experiment10_digit_te/experiment_config.json')
    assert trained['protocol_sha256']==sha256(P10)
    assert sha256(ROOT/'src/digit_key_target_encoder.py')==trained['source_sha256']['src/digit_key_target_encoder.py']
    return dict(passed=True,control='C0 exactA1',source='Self-generated E14 screen_A1 replay, matched to E10 fold1inner',folder=str(folder.relative_to(ROOT)),cache=str(cache.relative_to(ROOT)),
        metadata_sha256=sha256(folder/'complete.json'),schema_sha256=sha256(folder/'model_schema.json'),prediction_sha256=sha256(folder/'prediction.npy'),
        i_sha256=index_hash(i),j_sha256=index_hash(j),roc_auc=scores['roc_auc'],average_precision=scores['average_precision'],
        best_iteration=meta['best_iteration'],evaluated_rounds=meta['evaluated_rounds'],converged=True,
        training_auc=meta['inner_training_auc'],recorded_training_seconds=meta['inner_training_seconds'],fresh_C0_replay_required=False,
        parity_policy='First E17 screening encoding must match saved42-feature I/J matrices before any new learner fit.')


def preflight():
    import inspect,unittest
    load_config();OUT.mkdir(parents=True,exist_ok=True)
    if PROTOCOL.exists():
        verify()
        if (OUT/'operational_amendment_01.json').exists() and read(OUT/'test_results.json').get('source_sha256')!=sha256(ROOT/'tests/test_per_value_hierarchical_te.py'):
            with (OUT/'recovery_tests.txt').open('w',encoding='utf-8') as log:
                result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_per_value_hierarchical_te']))
            publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],skipped=result.skipped,main_fits=0,source_sha256=sha256(ROOT/'tests/test_per_value_hierarchical_te.py')));assert result.wasSuccessful()
        return
    if not (OUT/'input_manifest.json').exists():
        publish(OUT/'input_manifest.json',{str(q.relative_to(ROOT)):sha256(q) for q in ROOT.rglob('*') if q.is_file() and OUT not in q.parents and not any(k in q.parts for k in ['.git','__pycache__','.ipynb_checkpoints'])})
    old=read(P10);assert old['original_features']==ORIGINAL and old['new_features']==FEATURE_NAMES
    e16=ROOT/'results/evaluations/experiment16_public_methods_audit';assert read(e16/'run_state.json')['status']=='analysis_complete_exploratory'
    sources=read(e16/'public_sources_manifest.json')
    for key,row in sources.items():assert sha256(row['path'])==row['sha256'] and not row['source_executed']
    public=read(Path(sources['B']['path']));assert 'def add_te' in ''.join(public['cells'][10]['source'])
    assert 'def digit_frame' in ''.join(public['cells'][38]['source']) and 'def lead_frame' in ''.join(public['cells'][40]['source'])
    assert 'Hierarchical TE for the trees' in ''.join(public['cells'][56]['source'])
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);assert len(truth)==699960 and truth.id.is_unique and set(truth.is_fraud)=={0,1}
    peek=pd.read_csv(ROOT/'data/raw/train.csv',nrows=1000)[ORIGINAL];validate_frame(peek)
    baseline={};hashes={}
    for seed in [42,2026]:
        split=cv_splits(seed);verify_splits(split,old['split_hashes'][str(seed)],len(truth));hashes[str(seed)]={k:index_hash(v) for k,v in split.items()}
        _,baseline[str(seed)]=cv_validate_a1(seed,truth)
    try:control=verify_control(truth)
    except Exception as exc:control=dict(passed=False,fresh_C0_replay_required=True,reason=repr(exc),control_rows='saved42fold1I/J',replay_budget=1)
    publish(OUT/'baseline_verification.json',control)
    defaults=lgb.LGBMClassifier(**old['parameters']).get_params()
    assert defaults['reg_alpha']==0. and defaults['reg_lambda']==1.
    publish(OUT/'protocol_conflicts.json',dict(feature_definition_conflict=False,clarifications=[
        'C2 independently smoothed coarse/leading keys; no negative parent-shrinkcascade.',
        'Prompt shorthand L1 resolved against E10: reg_alpha(default)=0,reg_lambda=1 is L2, no learner parameter changed.',
        'Exact screening checkpoint is reused as same-population seed42fold1 full-inner result if promoted; no duplicate estimator fit. FullCV still12 logical fits/candidate.']))
    versions={n:metadata.version(n) for n in ['lightgbm','numpy','pandas','scikit-learn','scipy','psutil','joblib','threadpoolctl']}
    publish(OUT/'environment.json',dict(python=sys.executable,versions=versions,resources=sample(),fit_signature=str(inspect.signature(lgb.LGBMClassifier.fit)),packages_installed=False))
    publish(OUT/'split_verification.json',dict(passed=True,hashes=hashes,C0=baseline,rows=699960,positive_rows=int(truth.is_fraud.sum()),duplicates=0))
    publish(OUT/'feature_schema.json',dict(original=ORIGINAL,dtypes={c:str(peek[c].dtype) for c in ORIGINAL},features=FEATURES,counts={k:len(v) for k,v in FEATURES.items()}))
    publish(OUT/'model_protocol.json',dict(parameters=old['parameters'],resolved_reg_alpha=defaults['reg_alpha'],resolved_reg_lambda=defaults['reg_lambda'],patience=200,source_protocol_sha256=sha256(P10)))
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf-8') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_per_value_hierarchical_te']))
    publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],skipped=result.skipped,main_fits=0));assert result.wasSuccessful()
    inputs=['data/raw/train.csv','configs/experiment10_digit_te_protocol.json','results/evaluations/experiment10_digit_te/experiment_config.json','results/evaluations/stage2/cv_splits.npz','results/evaluations/stage3a/cv_splits_seed2026.npz',
        'results/evaluations/experiment10_digit_te/oof_digit_te_seed42.csv','results/evaluations/experiment10_digit_te/oof_digit_te_seed2026.csv',
        'results/evaluations/experiment16_public_methods_audit/experiment17_specification.md','results/evaluations/experiment16_public_methods_audit/experiment18_specification.md',
        'results/evaluations/experiment16_public_methods_audit/public_sources_manifest.json','results/evaluations/experiment16_public_methods_audit/source_reporting_amendment_01.json']
    if control['passed']:
        base=ROOT/control['folder'];cache=ROOT/control['cache']
        inputs +=[str(q.relative_to(ROOT)) for q in [base/'complete.json',base/'prediction.npy',base/'model.txt',base/'model_schema.json',cache/'complete.json',cache/'integrity.json',cache/'encoder_folds.npy',cache/'data.joblib']]
    code=['scripts/run_per_value_hierarchical_te.py','src/per_value_hierarchical_te.py','src/per_value_hierarchical_reporting.py','tests/test_per_value_hierarchical_te.py',
        'src/digit_key_target_encoder.py','src/shallow_training.py','src/common.py','src/catboost_digit_te.py','scripts/run_tabm_pilot.py','scripts/run_classical_ml_benchmark.py','scripts/catboost_process_tree_watchdog.py']
    protocol=dict(experiment=17,features=FEATURES,parameters=old['parameters'],patience=200,versions=versions,
        formulas=dict(legacy='unchanged exactE10',exact_value='native exact numeric,categorystring,bool0/1; signedzeros pooled; no rounding',
            coarse='floor(float64x/10)',leading='i=floor(float64x+1e-9); tuple(sign(i),len(str(abs(i))),first1/first2); zero=(0,1,0)',smoothing=20,crossfit_folds=5,encoder_seed=731,parent_shrinkage=False),
        screening=dict(seed=42,fold=1,partition='savedI/J',order=['C1','C2'],promote='delta_auc>0 and valid encoder/convergence/no truncation; no feature pruning',control=control),
        full_cv=dict(seeds=[42,2026],folds=[1,2,3],order='C1 thenC2; seed42 then2026; fold1/2/3; inner beforeouter',screening_inner_reuse='Same frozen model/data/phase hashes only; seed42fold1I/J, counted once physically'),
        fit_budget=dict(new_screening=2,full_logical=24,optional_control_replay=int(control['fresh_C0_replay_required']),maximum_physical_attempts=26+int(control['fresh_C0_replay_required'])),
        gate=dict(mean_delta_min_each_seed=.0005,positive_folds_min=2,worst_fold_min=-.001,methodology_and_convergence_required=True),
        candidate_tie='Maximize minimum seed mean delta; within1e-4 prefer fewerfeaturesC1',bootstrap=dict(replicates=1000,seed=110731,strata='fold,target within splitseed',estimator='mean-fold pairedAUC difference',selected_candidates_bias_not_corrected=True),
        resources=dict(threads=2,sequential=True,start_available_bytes=START_RAM,min_available_bytes=MIN_RAM,max_combined_rss_bytes=MAX_RSS,active_worker_seconds=BUDGET),
        inference_and_submissions='No fulltraining/testinference/submission/E18/3407 inE17',source_provenance='E16 verified sourceB10/12/37/38/40, A43; B56 parent-shrinknegative excluded',
        inputs={q:sha256(ROOT/q) for q in inputs},sources={q:sha256(ROOT/q) for q in code})
    protocol['retry_policy']='Retry identical interrupted logical fits only on explicit future --run; all estimator attempts including failures count against26(+1 optional control). Encoding-only attempts consume time. Completed fits never repeated.'
    protocol['convergence_policy']='A cap-limited inner halts full CV, no outer fit or cap extension; retain completed checkpoints and report inconclusive.'
    publish(PROTOCOL,protocol);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)))
    publish(OUT/'fit_ledger.json',[]);atomic_csv(pd.DataFrame(columns=['fit_id','status','variant','mode']),OUT/'fit_ledger.csv')
    publish(OUT/'run_state.json',dict(status='code_ready_training_pending',preflight_passed=True,completed_fits=0,code_complete=True))
    print('FrozenE17',sha256(PROTOCOL),'C0reuse',control['passed'],flush=True)


def cache_phase(job,check):
    p=verify();phase='inner' if job['mode'] in ['screen','inner','control'] else 'outer';split=cv_splits(job['seed'])
    ti,vi=[split[f'{phase}_{role}_{job["fold"]}'] for role in ['train','valid']]
    revision=active_revision();key=dict(protocol_sha256=sha256(PROTOCOL),pipeline_revision=revision,variant=job['variant'],phase=phase,training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi))
    folder=OUT/'encoding'/f'{job["variant"]}_seed{job["seed"]}_fold{job["fold"]}_{phase}_{revision[:12]}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        complete=read(folder/'complete.json');assert complete['key']==key
        for name,h in complete['files'].items():check();assert sha256(folder/name)==h
        tx,vx,yt,yv=joblib.load(folder/'data.joblib',mmap_mode='r');assert (yv is not None)==(phase=='inner')
        return tx,vx,yt,yv,folder
    check();frame=pd.read_csv(ROOT/'data/raw/train.csv',usecols=ORIGINAL);training,validation=frame.iloc[ti],frame.iloc[vi];del frame
    needed=np.union1d(ti,vi) if phase=='inner' else ti;parts=[]
    for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud'],chunksize=50000):
        check();parts.append(chunk.loc[chunk.index.isin(needed)])
    labels=pd.concat(parts);yt=labels.loc[ti,'is_fraud'].to_numpy(dtype=np.uint8);yv=labels.loc[vi,'is_fraud'].to_numpy(dtype=np.uint8) if phase=='inner' else None
    del parts,labels,chunk
    tx,vx,encoder,diagnostics,proof,assigned=prepare(training,yt,validation,ti,vi,job['variant'],check=check,reference_indices=ti)
    check();probe=validation.iloc[:1000].copy();del training,validation;gc.collect()
    atomic_model(folder/'data.joblib',(tx,vx,yt,yv));atomic_model(folder/'encoder.joblib',encoder);atomic_model(folder/'raw_probe.joblib',probe)
    np.save(folder/'encoder_folds.npy',assigned);publish(folder/'schema.json',encoder.schema);publish(folder/'integrity.json',dict(proof,key=key,validation_labels_stored=phase=='inner'))
    atomic_csv(pd.DataFrame(diagnostics),folder/'diagnostics.csv')
    names=['data.joblib','encoder.joblib','raw_probe.joblib','encoder_folds.npy','schema.json','integrity.json','diagnostics.csv']
    cache_bytes=sum((folder/n).stat().st_size for n in names)
    publish(folder/'complete.json',dict(key=key,cache_bytes=cache_bytes,files={n:sha256(folder/n) for n in names}))
    return tx,vx,yt,yv,folder


def legacy_parity(tx,vx,yt,yv,folder,check):
    baseline=read(OUT/'baseline_verification.json')
    if not baseline['passed']:return
    old=ROOT/baseline['cache'];a,b,ta,tb=joblib.load(old/'data.joblib',mmap_mode='r')
    np.testing.assert_array_equal(yt,ta);np.testing.assert_array_equal(yv,tb)
    for name in FEATURES['C0']:
        check();np.testing.assert_array_equal(tx[name].to_numpy(),a[name].to_numpy());np.testing.assert_array_equal(vx[name].to_numpy(),b[name].to_numpy())
    publish(folder/'legacy_reference_parity.json',dict(passed=True,rowsI=len(tx),rowsJ=len(vx),features=FEATURES['C0'],maximum_legacy_TE_difference=0.,labels_equal=True,scope='FullI/J matrices, saved E14 A1 matchedE10 reference before estimator fit'))
    del a,b,ta,tb;gc.collect()


def worker(job_path):
    p=verify();job=read(job_path);folder=Path(job['folder']);assert folder.parent==OUT/'fits'
    assert job['protocol_sha256']==sha256(PROTOCOL) and job['pipeline_revision']==active_revision() and job['variant'] in FEATURES and job['seed'] in [42,2026] and job['fold'] in [1,2,3]
    job['worker_started_unix']=time.time();stop=threading.Event()
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    thread=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);thread.start()
    def check():
        if not thread.is_alive():raise RuntimeError('Worker watchdog died')
        reason=memory_reason(sample())
        if reason:raise MemoryError(reason)
    try:
        with threadpool_limits(limits=2):
            if job['mode']=='bootstrap':
                bootstrap_worker(job,check);publish(folder/'complete.json',dict(protocol_sha256=sha256(PROTOCOL),bootstrap=True,estimator_fits=0));return
            tx,vx,yt,yv,cache=cache_phase(job,check);assert tx.columns.tolist()==FEATURES[job['variant']]
            if job['mode']=='screen':legacy_parity(tx,vx,yt,yv,folder,check)
            proof=read(cache/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder']
            inner=job['mode'] in ['screen','inner','control'];assert (yv is not None)==inner
            check();params=dict(p['parameters']);history={};tracked={'stop_at':None}
            def guard_callback(env):
                if env.iteration%25==0:check()
            guard_callback.order=5;guard_callback.before_iteration=True
            callbacks=[guard_callback]
            if inner:
                early=lgb.early_stopping(p['patience'],first_metric_only=True,verbose=False)
                def tracked_stop(env):
                    try:early(env)
                    except lgb.callback.EarlyStopException:tracked['stop_at']=env.iteration+1;raise
                tracked_stop.order=early.order;tracked_stop.before_iteration=early.before_iteration
                callbacks +=[lgb.record_evaluation(history),tracked_stop]
            else:params['n_estimators']=job['rounds']
            model=lgb.LGBMClassifier(**params)
            publish(folder/'estimator_fit_started.json',dict(time_unix=time.time(),mode=job['mode'],protocol_sha256=sha256(PROTOCOL)))
            started=time.perf_counter();kwargs=dict(categorical_feature=list(read(cache/'schema.json')['categories']),callbacks=callbacks)
            if inner:kwargs.update(eval_X=vx,eval_y=yv,eval_metric='auc')
            model.fit(tx,yt,**kwargs);fit_seconds=time.perf_counter()-started;check()
            pred=model.predict_proba(vx)[:,1];assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            np.save(folder/'prediction.npy',pred)  # No outerV labels in worker/cache; parent scores only after this commit.
            train_auc=metrics(yt,model.predict_proba(tx)[:,1])['roc_auc']
            info=inspect_model(model);assert info['actual_depth_max']<=2 and info['actual_leaves_max']<=4
            if inner:
                curve=next(iter(history.values()))['auc'];rounds=int(model.best_iteration_ or 6000)
                conv=convergence(rounds,len(curve),6000,tracked['stop_at']);valid_convergence=conv['early_stopping_triggered'] and not conv['cap_limited']
                publish(folder/'curve.json',curve);scores=metrics(yv,pred)
            else:
                rounds=job['rounds'];conv={};valid_convergence=None;scores={}
                assert info['tree_count']==rounds
            model.booster_.save_model(str(folder/'model.txt'));check()
            loaded=lgb.Booster(model_file=str(folder/'model.txt'));raw_probe=joblib.load(cache/'raw_probe.joblib')
            encoder=joblib.load(cache/'encoder.joblib');fresh=encoder.transform(raw_probe)
            for name in FEATURES[job['variant']]:np.testing.assert_array_equal(fresh[name].to_numpy(),vx[name].iloc[:len(fresh)].to_numpy())
            q=loaded.predict(fresh,num_threads=2);parity=float(np.max(np.abs(pred[:len(q)]-q)));assert parity<=1e-12
            assert loaded.feature_name()==FEATURES[job['variant']]
            publish(folder/'feature_importance.json',dict(zip(loaded.feature_name(),loaded.feature_importance(importance_type='gain').tolist())))
            result=dict(fit_id=job['fit_id'],attempt=job['attempt'],variant=job['variant'],mode=job['mode'],seed=job['seed'],fold=job['fold'],
                protocol_sha256=sha256(PROTOCOL),pipeline_revision=active_revision(),job_sha256=sha256(job_path),parameters=p['parameters'],actual_rounds=rounds,converged=valid_convergence,
                fit_seconds=fit_seconds,train_auc=train_auc,**scores,**conv,complexity=info,features=FEATURES[job['variant']],feature_count=len(tx.columns),
                training_rows=len(tx),validation_rows=len(vx),training_index_sha256=proof['training_index_sha256'],validation_index_sha256=proof['validation_index_sha256'],
                validation_labels_available=inner,outer_eval_set_used=False,cache_path=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),
                reload_parity=parity,encoder_reload_matrix_parity=True,cpu_thread_pools=threadpool_info(),
                files={q.name:sha256(q) for q in folder.iterdir() if q.name in ['model.txt','prediction.npy','curve.json','feature_importance.json','legacy_reference_parity.json']})
            check();publish(folder/'complete.json',result)
            print('Completed',job['fit_id'],'rounds',rounds,'fit_seconds',fit_seconds,flush=True)
    except BaseException as exc:
        publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();thread.join(timeout=5)


def verified_fit(folder):
    meta=read(folder/'complete.json');job=read(folder/'job.json');p=verify()
    assert meta['protocol_sha256']==sha256(PROTOCOL) and meta['job_sha256']==sha256(folder/'job.json') and meta['pipeline_revision']==job['pipeline_revision']==active_revision()
    assert all(meta[k]==job[k] for k in ['fit_id','attempt','variant','mode','seed','fold'])
    assert meta['features']==FEATURES[meta['variant']] and meta['parameters']==p['parameters'] and meta['reload_parity']<=1e-12
    required={'model.txt','prediction.npy','feature_importance.json'}
    if meta['mode'] in ['screen','inner','control']:required.add('curve.json')
    assert required<=set(meta['files'])
    for name,h in meta['files'].items():assert sha256(folder/name)==h
    prefix='outer' if meta['mode']=='outer' else 'inner';split=cv_splits(meta['seed'])
    assert meta['training_index_sha256']==index_hash(split[f'{prefix}_train_{meta["fold"]}'])
    assert meta['validation_index_sha256']==index_hash(split[f'{prefix}_valid_{meta["fold"]}'])
    a=np.load(folder/'prediction.npy',allow_pickle=False,mmap_mode='r');assert a.shape==(meta['validation_rows'],) and np.isfinite(a).all() and ((a>=0)&(a<=1)).all()
    cache=ROOT/meta['cache_path'];assert sha256(cache/'complete.json')==meta['cache_sha256']
    integrity=read(cache/'integrity.json');assert integrity['variant']==meta['variant'] and integrity['self_label_excluded'] and not integrity['validation_labels_available_to_encoder']
    if meta['mode']=='outer':assert not meta['validation_labels_available'] and not meta['outer_eval_set_used'] and not integrity['validation_labels_stored'] and meta['actual_rounds']==job['rounds']
    return meta


def save_ledger(rows):
    publish(OUT/'fit_ledger.json',rows);atomic_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=['fit_id','status','variant','mode']),OUT/'fit_ledger.csv')


def reconcile():
    rows=read(OUT/'fit_ledger.json');changed=False
    for row in rows:
        folder=ROOT/row['folder']
        if (folder/'complete.json').exists():
            verified_fit(folder)
            if row['status']=='complete':assert row['metadata_sha256']==sha256(folder/'complete.json')
            else:row.update(status='complete',metadata_sha256=sha256(folder/'complete.json'),reconciled=True);changed=True
        elif row['status']=='started':row['status']='interrupted';changed=True
        started=(folder/'estimator_fit_started.json').exists()
        if row.get('estimator_started')!=started:row['estimator_started']=started;changed=True
        if row.get('wall_seconds') is None:
            if (folder/'supervisor_result.json').exists():row['wall_seconds']=read(folder/'supervisor_result.json')['wall_seconds']
            else:
                samples=telemetry_records(folder/'supervisor_resources.jsonl')
                row['budget_charge_seconds']=(max(r['elapsed_seconds'] for r in samples)+7) if samples else read(folder/'job.json')['remaining_seconds']
                row['wall_time_scope']='NR; conservative budget charge from telemetry+7s or fullremaining budget'
            changed=True
    assert len({r['fit_id'] for r in rows if r['status']=='complete'})==sum(r['status']=='complete' for r in rows)
    if changed:save_ledger(rows)
    return rows


def consumed(rows):
    analyses=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else []
    changed=False
    for r in analyses:
        if r.get('wall_seconds') is None:
            folder=ROOT/r['folder']
            if (folder/'supervisor_result.json').exists():r['wall_seconds']=read(folder/'supervisor_result.json')['wall_seconds']
            else:
                samples=telemetry_records(folder/'supervisor_resources.jsonl');r['budget_charge_seconds']=max([s['elapsed_seconds'] for s in samples],default=read(folder/'job.json')['remaining_seconds'])+7
            r['status']='interrupted';changed=True
    if changed:publish(OUT/'analysis_ledger.json',analyses)
    return sum(r.get('budget_charge_seconds',r.get('wall_seconds') or 0) for r in rows)+sum(r.get('budget_charge_seconds',r.get('wall_seconds') or 0) for r in analyses)


def execute(spec):
    p=verify();rows=reconcile();matches=[r for r in rows if r['fit_id']==spec['fit_id'] and r['status']=='complete']
    if matches:return verified_fit(ROOT/matches[0]['folder']),ROOT/matches[0]['folder']
    state=sample();reason=memory_reason(state,start=True);remaining=BUDGET-consumed(rows)
    publish(OUT/f'pre_fit_probe_{spec["fit_id"]}.json',dict(state,reason=reason))
    if reason or remaining<=0:
        publish(OUT/'run_state.json',dict(status='code_ready_training_pending',execution_status='resource_blocked' if reason else 'budget_blocked',reason=reason or '3h active budget exhausted',code_complete=True,completed_fits=sum(r['status']=='complete' for r in rows)));return None,None
    physical=sum(r.get('estimator_started',False) for r in rows)
    if physical>=p['fit_budget']['maximum_physical_attempts']:
        publish(OUT/'run_state.json',dict(status='code_ready_training_pending',execution_status='fit_budget_exhausted',actual_estimator_attempts=physical));return None,None
    if spec['mode']=='control' and any(r['mode']=='control' and r.get('estimator_started') for r in rows):
        publish(OUT/'run_state.json',dict(status='code_ready_training_pending',execution_status='control_replay_budget_exhausted'));return None,None
    attempt=1+sum(r['fit_id']==spec['fit_id'] for r in rows);folder=OUT/'fits'/f'{spec["fit_id"]}_attempt{attempt}';folder.mkdir(parents=True,exist_ok=False)
    job=dict(spec,attempt=attempt,folder=str(folder),protocol_sha256=sha256(PROTOCOL),pipeline_revision=active_revision(),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining)
    publish(folder/'job.json',job);rows.append(dict(spec,attempt=attempt,folder=str(folder.relative_to(ROOT)),status='started',estimator_started=False));save_ledger(rows)
    try:
        result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining)
        rows[-1].update(wall_seconds=result['wall_seconds'],estimator_started=(folder/'estimator_fit_started.json').exists())
        if result['reason'] or result['exit_code']:
            failure=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else read(folder/'worker_error.json') if (folder/'worker_error.json').exists() else result
            raise RuntimeError(json.dumps(failure))
        fitted=verified_fit(folder);rows[-1].update(status='complete',metadata_sha256=sha256(folder/'complete.json'));save_ledger(rows)
        publish(OUT/'run_state.json',dict(status='running',completed_fits=sum(r['status']=='complete' for r in rows),last_fit=spec['fit_id']))
        print('Completed',spec['fit_id'],'physicalfits',sum(r.get('estimator_started',False) for r in rows),flush=True)
        return fitted,folder
    except BaseException as exc:
        rows[-1].update(status='interrupted',error=repr(exc),estimator_started=(folder/'estimator_fit_started.json').exists());save_ledger(rows)
        resource=any(t in str(exc) for t in ['RAM','RSS','resource_blocked'])
        publish(OUT/'run_state.json',dict(status='code_ready_training_pending' if resource else 'runtime_blocked',execution_status='resource_blocked' if resource else 'runtime_blocked',reason=repr(exc),code_complete=True,completed_fits=sum(r['status']=='complete' for r in rows)));return None,None


def promote(rows):
    if {r['variant'] for r in rows}!={'C0','C1','C2'}:raise ValueError('Need exactly C0/C1/C2 screening records')
    base=next(r for r in rows if r['variant']=='C0')['roc_auc']
    return [r['variant'] for r in rows if r['variant']!='C0' and r['roc_auc']>base and r['converged'] and r['valid_encoding']]


def screening():
    p=verify();control=read(OUT/'baseline_verification.json');rows=[]
    if control['passed']:
        rows.append(dict(variant='C0',roc_auc=control['roc_auc'],average_precision=control['average_precision'],best_iteration=control['best_iteration'],converged=True,valid_encoding=True,training_auc=control['training_auc'],feature_count=42,fit_seconds=control['recorded_training_seconds'],evidence='SavedE14matchedE10 control; historicaltime scope'))
    else:
        meta,folder=execute(dict(fit_id='control_C0',variant='C0',mode='control',seed=42,fold=1))
        if meta is None:return None
        rows.append(dict(variant='C0',roc_auc=meta['roc_auc'],average_precision=meta['average_precision'],best_iteration=meta['actual_rounds'],converged=meta['converged'],valid_encoding=True,training_auc=meta['train_auc'],feature_count=42,fit_seconds=meta['fit_seconds'],evidence='OneC0replay registeredbeforecandidate scores'))
    for variant in ['C1','C2']:
        meta,folder=execute(dict(fit_id=f'screen_{variant}',variant=variant,mode='screen',seed=42,fold=1))
        if meta is None:
            atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv');return None
        rows.append(dict(variant=variant,roc_auc=meta['roc_auc'],average_precision=meta['average_precision'],best_iteration=meta['actual_rounds'],converged=meta['converged'],valid_encoding=True,training_auc=meta['train_auc'],feature_count=meta['feature_count'],fit_seconds=meta['fit_seconds'],evidence=str(folder.relative_to(ROOT))))
        for r in rows:r['delta_auc_vs_C0']=r['roc_auc']-rows[0]['roc_auc']
        atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv')
    chosen=promote(rows);decision=dict(promoted=chosen,rule='Strict positive innerdelta+valid encoder/convergence; not scientific confirmation',screening_sha256=sha256(OUT/'screening_results.csv'),protocol_sha256=sha256(PROTOCOL))
    publish(OUT/'screening_decision.json',decision)
    publish(OUT/'run_state.json',dict(status='screening_passed' if chosen else 'screening_not_promising',promoted=chosen,full_cv_executed=False,incumbent='A1_unchanged'))
    return chosen


def full_cv(chosen):
    mapping=read(OUT/'cv_execution_map.json') if (OUT/'cv_execution_map.json').exists() else {}
    for variant in chosen:
        for seed in [42,2026]:
            for fold in [1,2,3]:
                key=f'{variant}_seed{seed}_fold{fold}'
                inner_id=f'screen_{variant}' if (seed,fold)==(42,1) else f'cv_{key}_inner'
                inner,folder=execute(dict(fit_id=inner_id,variant=variant,mode='screen' if (seed,fold)==(42,1) else 'inner',seed=seed,fold=fold))
                if inner is None:return False
                assert inner['training_index_sha256']==index_hash(cv_splits(seed)[f'inner_train_{fold}'])
                mapping[key]=dict(inner=str(folder.relative_to(ROOT)),screening_reused=(seed,fold)==(42,1));publish(OUT/'cv_execution_map.json',mapping)
                if not inner['converged']:
                    publish(OUT/'run_state.json',dict(status='full_cv_inconclusive',reason=f'{key}: inner cap-limited; no outer refit or cap extension',code_complete=True));return False
                outer,outfolder=execute(dict(fit_id=f'cv_{key}_outer',variant=variant,mode='outer',seed=seed,fold=fold,rounds=inner['actual_rounds']))
                if outer is None:return False
                mapping[key]['outer']=str(outfolder.relative_to(ROOT));publish(OUT/'cv_execution_map.json',mapping)
    return True


def gate(deltas,valid=True):
    a=np.asarray(deltas,dtype=float)
    return bool(valid and len(a)==3 and a.mean()>=.0005 and (a>0).sum()>=2 and a.min()>=-.001)


def select_candidate(rows):
    eligible=[]
    for variant in ['C1','C2']:
        part=[r for r in rows if r['variant']==variant]
        if len(part)==2 and {r['seed'] for r in part}=={42,2026} and all(r['gate_passed'] for r in part):
            eligible.append((variant,min(r['mean_delta_auc'] for r in part)))
    if not eligible:return None
    best=max(x[1] for x in eligible)
    return min((v for v,s in eligible if best-s<=1e-4),key=lambda v:len(FEATURES[v]))


def resource_report(rows):
    details=[]
    consumed_seconds=consumed(rows)
    analyses=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else []
    for row in rows+analyses:
        folder=ROOT/row['folder'];samples=telemetry_records(folder/'supervisor_resources.jsonl')
        details.append(dict(fit_id=row.get('fit_id','bootstrap'),variant=row.get('variant'),mode=row.get('mode','bootstrap'),status=row['status'],
            wall_seconds=row.get('wall_seconds'),budget_charge_seconds=row.get('budget_charge_seconds'),
            peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples],default=None),
            minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples],default=None),samples=len(samples)))
    return dict(fits=details,active_worker_seconds=consumed_seconds,peak_combined_rss_bytes=max([r['peak_combined_rss_bytes'] for r in details if r['samples']],default=None),
        minimum_available_ram_bytes=min([r['minimum_available_ram_bytes'] for r in details if r['samples']],default=None),
        resource_probe=sample(),guard_available_bytes=MIN_RAM,guard_rss_bytes=MAX_RSS,threads=2,sequential=True)


def collect():
    """Recompute scores only from committed own predictions. Partial folds never become full OOF."""
    p=verify();rows=reconcile();truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);folds=[];summary=[];paired=[];gates=[]
    a1={};vectors={};execution=read(OUT/'cv_execution_map.json') if (OUT/'cv_execution_map.json').exists() else {}
    for seed in [42,2026]:
        a1[seed],_=cv_validate_a1(seed,truth);vectors[('C0',seed)]=a1[seed]
        for f in [1,2,3]:
            part=a1[seed].loc[a1[seed].fold==f];folds.append(dict(variant='C0',seed=seed,fold=f,**metrics(part.y_true,part.prediction),evidence='SavedA1E10',training_auc=None,train_validation_gap=None))
    for row in rows:
        if row['status']!='complete' or row['mode']!='outer':continue
        folder=ROOT/row['folder'];m=verified_fit(folder);v=cv_splits(m['seed'])[f'outer_valid_{m["fold"]}'];pred=np.load(folder/'prediction.npy')
        assert len(pred)==len(v);score=metrics(truth.is_fraud.to_numpy()[v],pred)
        inner=execution[f'{m["variant"]}_seed{m["seed"]}_fold{m["fold"]}']['inner'];im=verified_fit(ROOT/inner)
        folds.append(dict(variant=m['variant'],seed=m['seed'],fold=m['fold'],**score,training_auc=m['train_auc'],train_validation_gap=m['train_auc']-score['roc_auc'],rounds=m['actual_rounds'],
            inner_converged=im['converged'],fit_seconds=m['fit_seconds'],feature_count=m['feature_count'],model_sha256=sha256(folder/'model.txt'),evidence=str(folder.relative_to(ROOT))))
    for variant in ['C1','C2']:
        for seed in [42,2026]:
            part=[r for r in folds if r['variant']==variant and r['seed']==seed]
            if len(part)!=3:continue
            assert {r['fold'] for r in part}=={1,2,3}
            frame=pd.DataFrame(dict(row_index=np.arange(len(truth)),id=truth.id,y_true=truth.is_fraud,prediction=np.full(len(truth),np.nan),fold=np.zeros(len(truth),int),split_seed=seed,variant=variant))
            seen=np.zeros(len(truth),np.uint8)
            for r in part:
                v=cv_splits(seed)[f'outer_valid_{r["fold"]}'];frame.loc[v,'prediction']=np.load(ROOT/r['evidence']/'prediction.npy');frame.loc[v,'fold']=r['fold'];seen[v]+=1
            assert (seen==1).all();frame=align_oof(frame,truth,cv_splits(seed),seed)
            dest=OUT/f'oof_{variant}_seed{seed}.csv'
            if dest.exists():
                saved=align_oof(pd.read_csv(dest),truth,cv_splits(seed),seed);np.testing.assert_allclose(saved.prediction,frame.prediction,atol=2e-16,rtol=0)
            else:atomic_csv(frame,dest)
            vectors[(variant,seed)]=frame
    for (variant,seed),frame in vectors.items():
        part=[r for r in folds if r['variant']==variant and r['seed']==seed]
        summary.append(dict(variant=variant,seed=seed,mean_fold_auc=float(np.mean([r['roc_auc'] for r in part])),mean_ap=float(np.mean([r['average_precision'] for r in part])),pooled_oof_auc=metrics(frame.y_true,frame.prediction)['roc_auc'],rows=len(frame),feature_count=len(FEATURES[variant])))
    for seed in [42,2026]:
        for variant,control in [('C1','C0'),('C2','C0'),('C2','C1')]:
            available=[]
            for f in [1,2,3]:
                left=[r for r in folds if r['variant']==variant and r['seed']==seed and r['fold']==f];right=[r for r in folds if r['variant']==control and r['seed']==seed and r['fold']==f]
                if left and right:
                    r=dict(variant=variant,control=control,comparison=f'{variant}-{control}',seed=seed,fold=f,delta_auc=left[0]['roc_auc']-right[0]['roc_auc'],delta_ap=left[0]['average_precision']-right[0]['average_precision']);paired.append(r);available.append(r)
            if control=='C0' and len(available)==3:
                delta=[r['delta_auc'] for r in available];valid=all(r['inner_converged'] for r in folds if r['variant']==variant and r['seed']==seed)
                gates.append(dict(variant=variant,seed=seed,mean_delta_auc=float(np.mean(delta)),mean_delta_ap=float(np.mean([r['delta_ap'] for r in available])),positive_folds=int(np.sum(np.array(delta)>0)),worst_delta_auc=min(delta),valid_convergence=valid,gate_passed=gate(delta,valid)))
    selected=select_candidate(gates)
    for name,data,cols in [('fold_results',folds,['variant','seed','fold','roc_auc','average_precision']),('cv_summary',summary,['variant','seed','mean_fold_auc','mean_ap','pooled_oof_auc']),('paired_deltas',paired,['variant','control','comparison','seed','fold','delta_auc','delta_ap']),('selection_gate',gates,['variant','seed','mean_delta_auc','gate_passed'])]:
        atomic_csv(pd.DataFrame(data) if data else pd.DataFrame(columns=cols),OUT/f'{name}.csv')
    diagnostics=[];importance=[]
    for path in sorted((OUT/'encoding').glob('*/complete.json')):
        c=read(path);key=c['key'];cache=path.parent
        if key.get('pipeline_revision')!=active_revision():continue  # Preserve rejected pre-fit cache as audit evidence, never mix it into results.
        for name in ['diagnostics.csv','integrity.json']:assert sha256(cache/name)==c['files'][name]
        d=pd.read_csv(cache/'diagnostics.csv');d['scope']=cache.name;d['variant']=key['variant'];d['phase']=key['phase'];d['cache_bytes']=c['cache_bytes'];d['encoding_build_seconds']=read(cache/'integrity.json')['build_seconds'];diagnostics+=d.to_dict('records')
    for r in rows:
        if r['status']=='complete':
            for feature,gain in read(ROOT/r['folder']/'feature_importance.json').items():importance.append(dict(fit_id=r['fit_id'],variant=r['variant'],mode=r['mode'],seed=r['seed'],fold=r['fold'],feature=feature,gain=gain))
    atomic_csv(pd.DataFrame(diagnostics) if diagnostics else pd.DataFrame(columns=['feature','kind','scope','variant']),OUT/'encoder_diagnostics.csv')
    atomic_csv(pd.DataFrame(importance) if importance else pd.DataFrame(columns=['variant','feature','gain']),OUT/'feature_importance.csv')
    state=read(OUT/'run_state.json');screen=read(OUT/'screening_decision.json') if (OUT/'screening_decision.json').exists() else None
    full_done=bool(screen and screen['promoted']) and all((v,s) in vectors for v in screen['promoted'] for s in [42,2026])
    if screen and not screen['promoted']:state.update(status='screening_not_promising',experiment_complete=True)
    elif full_done:
        decision='representation_candidate_found' if selected else 'full_cv_no_material_gain'
        uncertainty_complete=all((OUT/f'bootstrap_seed{s}/complete.json').exists() for s in [42,2026])
        state.update(status=decision if uncertainty_complete else 'code_ready_training_pending',scientific_decision=decision,experiment_complete=uncertainty_complete,selected_representation=selected)
        if not uncertainty_complete:state.update(execution_status='bootstrap_pending',training_complete=True)
    else:state['experiment_complete']=False
    resource=resource_report(rows);publish(OUT/'resource_usage.json',resource);publish(OUT/'run_state.json',state)
    result=dict(state=state,protocol_sha256=sha256(PROTOCOL),pipeline_revision=active_revision(),screening=screen,selected_representation=selected,full_cv_complete=bool(full_done),cv_summary=summary,gate=gates,
        physical_estimator_attempts=sum(r.get('estimator_started',False) for r in rows),successful_physical_fits=sum(r['status']=='complete' for r in rows),
        full_logical_fits_completed=sum('inner' in r for r in execution.values())+sum('outer' in r for r in execution.values()),resource_usage=resource,
        incumbent='A1 unchanged',public_auc_of_E17=None,final_submission_created=False,seed3407_used=False,limitations='Repeated seeds share data; bootstrap conditional on selected models, no selection-bias correction; no public-LB estimate.')
    publish(OUT/'experiment_summary.json',result);return result


def bootstrap_worker(job,check):
    from src.catboost_digit_te import weighted_rank_auc
    seed=job['seed'];variants=job['bootstrap_variants'];truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);frames={}
    for v in ['C0']+variants:
        path=ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv' if v=='C0' else OUT/f'oof_{v}_seed{seed}.csv'
        assert sha256(path)==job['input_hashes'][v];frames[v]=align_oof(pd.read_csv(path),truth,cv_splits(seed),seed)
    scopes=[]
    for f in [1,2,3]:
        check();mask=frames['C0'].fold.to_numpy()==f;y=truth.is_fraud.to_numpy()[mask];pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);codes={}
        for v,frame in frames.items():
            unique,code=np.unique(frame.prediction.to_numpy()[mask],return_inverse=True);codes[v]=(code,len(unique))
        scopes.append((pos,neg,codes))
    root=OUT/f'bootstrap_seed{seed}';root.mkdir(exist_ok=True);cp=root/'checkpoint.joblib'
    identity=dict(seed=seed,inputs=job['input_hashes'],replicates=1000,protocol_sha256=sha256(PROTOCOL));rng=np.random.default_rng(110731)
    comparisons=[(v,'C0') for v in variants]+([('C2','C1')] if set(variants)=={'C1','C2'} else []);values={f'{a}-{b}':[] for a,b in comparisons}
    if cp.exists():
        saved=joblib.load(cp);assert saved['identity']==identity;values=saved['values'];rng.bit_generator.state=saved['rng'];assert len({len(a) for a in values.values()})==1
    n=len(next(iter(values.values())))
    for rep in range(n,1000):
        check();scores={v:[] for v in frames}
        for pos,neg,codes in scopes:
            pw=np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos));nw=np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg))
            for v,(code,size) in codes.items():scores[v].append(weighted_rank_auc(code,pos,neg,pw,nw,size))
        for a,b in comparisons:values[f'{a}-{b}'].append(float(np.mean(np.asarray(scores[a])-scores[b])))
        if (rep+1)%50==0:atomic_model(cp,dict(identity=identity,values=values,rng=rng.bit_generator.state));print('Bootstrap',seed,rep+1,flush=True)
    rows=[]
    for comparison,a in values.items():
        a=np.asarray(a);rows.append(dict(seed=seed,comparison=comparison,replicates=1000,bootstrap_mean=float(a.mean()),ci_lower=float(np.quantile(a,.025)),ci_upper=float(np.quantile(a,.975)),strata='fold,target',estimator='mean-fold pairedAUC difference',selected_candidate_bias_corrected=False))
    atomic_csv(pd.DataFrame(rows),root/'intervals.csv');publish(root/'complete.json',dict(identity=identity,files={n:sha256(root/n) for n in ['intervals.csv','checkpoint.joblib']}))


def bootstrap():
    summary=read(OUT/'experiment_summary.json');eligible={seed:[v for v in ['C1','C2'] if any(r['variant']==v and r['seed']==seed for r in summary['cv_summary'])] for seed in [42,2026]}
    consumed(reconcile());analyses=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else []
    for seed,variants in eligible.items():
        if not variants:continue
        inputs={v:sha256(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv' if v=='C0' else OUT/f'oof_{v}_seed{seed}.csv') for v in ['C0']+variants}
        dest=OUT/f'bootstrap_seed{seed}'
        if (dest/'complete.json').exists():
            completed=read(dest/'complete.json');assert completed['identity']['inputs']==inputs and completed['identity']['protocol_sha256']==sha256(PROTOCOL)
            for name,h in completed['files'].items():assert sha256(dest/name)==h
            continue
        reason=memory_reason(sample(),start=True);remaining=BUDGET-consumed(reconcile())
        if reason or remaining<=0:
            publish(OUT/'run_state.json',dict(status='code_ready_training_pending',execution_status='bootstrap_pending',reason=reason or 'active runtime exhausted',code_complete=True,training_complete=summary['full_cv_complete']));return False
        folder=OUT/'fits'/f'bootstrap_seed{seed}_attempt{1+sum(r["seed"]==seed for r in analyses)}';folder.mkdir(parents=True)
        job=dict(folder=str(folder),mode='bootstrap',variant=variants[0],seed=seed,fold=1,bootstrap_variants=variants,input_hashes=inputs,protocol_sha256=sha256(PROTOCOL),pipeline_revision=active_revision(),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining)
        publish(folder/'job.json',job);analyses.append(dict(seed=seed,folder=str(folder.relative_to(ROOT)),status='started',wall_seconds=None));publish(OUT/'analysis_ledger.json',analyses)
        result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining)
        analyses[-1].update(status='complete' if not result['reason'] and result['exit_code']==0 else 'interrupted',wall_seconds=result['wall_seconds']);publish(OUT/'analysis_ledger.json',analyses)
        if result['reason'] or result['exit_code']:
            publish(OUT/'run_state.json',dict(status='code_ready_training_pending',execution_status='bootstrap_pending',reason=str(result),code_complete=True,training_complete=summary['full_cv_complete']));return False
    allrows=[]
    for seed in [42,2026]:
        path=OUT/f'bootstrap_seed{seed}/intervals.csv'
        if path.exists():allrows+=pd.read_csv(path).to_dict('records')
    if allrows:atomic_csv(pd.DataFrame(allrows),OUT/'bootstrap_intervals.csv')
    return True


def report():
    result=collect()
    from src.per_value_hierarchical_reporting import generate
    generate(OUT,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true',help='Verify inputs, run synthetic tests, freeze protocol; no learner fitting')
    mode.add_argument('--run',action='store_true',help='Preflight then resume screening and conditional nested CV; guarded sequential execution')
    mode.add_argument('--report',action='store_true',help='Recompute tables, reports and execute notebook from saved artifacts; no fitting')
    mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS);args=parser.parse_args()
    if args.worker:worker(args.worker);return
    with Lock():
        if args.report:verify();report();return
        preflight()
        if args.preflight:report();return
        try:
            chosen=screening()
            if chosen:full_cv(chosen)
            collect();bootstrap()
        except BaseException as exc:
            publish(OUT/'run_state.json',dict(status='runtime_blocked',reason=repr(exc),traceback=traceback.format_exc(),code_complete=True));raise
        finally:report()


if __name__=='__main__':main()
