"""E19 fixed XGBoost24/42 representation study, matched saved nested CV and two fixed logit blends."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[n]='2'
import sys,json,argparse,time,threading,traceback,gc,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,joblib,psutil,xgboost as xgb
from threadpoolctl import threadpool_limits,threadpool_info
from src.common import ROOT,sha256,load_config
from src.xgboost_digit_te import FEATURES,RECIPES,XGBDesign,selection,logit_blend,gate,decision,correlation,pair_disagreements,scores
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL,prepare
from src.digit_key_target_encoder import FEATURE_NAMES,index_hash
from src.public_methods_math import metrics,align_oof,verify_splits
from scripts.run_tabm_pilot import cv_splits,cv_validate_a1,supervise_pilot
from scripts.run_classical_ml_benchmark import atomic_model,atomic_csv,worker_watchdog,telemetry_records
from scripts.catboost_process_tree_watchdog import safe_publish_json

OUT=ROOT/'results/evaluations/experiment19_xgboost_digit_te';PROTOCOL=OUT/'frozen_protocol.json';E15=ROOT/'results/evaluations/experiment15_classical_ml';E18=ROOT/'results/evaluations/experiment18_glm_initialized_lightgbm';P10=ROOT/'configs/experiment10_digit_te_protocol.json'
START=3*1024**3;MIN=2*1024**3;RSS=3*1024**3;BUDGET=10800;_CHECKED={}


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def publish(p,v):safe_publish_json(p,v)
def checked(path,expected):
    path=Path(path);s=path.stat();key=(s.st_size,s.st_mtime_ns,expected)
    if _CHECKED.get(str(path))!=key:assert sha256(path)==expected,str(path);assert (path.stat().st_size,path.stat().st_mtime_ns)==key[:2];_CHECKED[str(path)]=key
def sample():
    m=psutil.Process().memory_info();return dict(time_unix=time.time(),rss_bytes=m.rss,private_bytes=getattr(m,'private',0),available_ram_bytes=psutil.virtual_memory().available)
def memory_reason(s,start=False):
    if s['available_ram_bytes']<(START if start else MIN):return 'Available RAM <3GiB start target' if start else 'Available RAM <2GiB hard guard'
    if s['rss_bytes']>RSS:return 'Combined RSS >3GiB hard guard'
    return None


class Lock:
    def __enter__(self):
        import msvcrt
        OUT.mkdir(exist_ok=True,parents=True);self.f=(OUT/'runner.lock').open('a+b');self.f.seek(0,2)
        if not self.f.tell():self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:self.f.close();raise RuntimeError('E19 runner/report already running')
        return self
    def __exit__(self,*args):
        import msvcrt
        self.f.seek(0);msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1);self.f.close()


def state(status,**extra):publish(OUT/'run_state.json',dict(status=status,code_complete=True,**extra))


def verify():
    load_config();p=read(PROTOCOL);checked(PROTOCOL,read(OUT/'protocol_manifest.json')['sha256'])
    assert p['parameters']==read(E15/'benchmark_protocol.json')['model_configs']['xgboost'] and p['features']==FEATURES
    assert p['patience']==100 and p['recipes']==RECIPES and p['bootstrap']['finalists']==['X1','R19-A']
    assert p['resources']==dict(threads=2,sequential=True,start_available_bytes=START,min_available_bytes=MIN,max_combined_rss_bytes=RSS,active_worker_seconds=BUDGET)
    for name,h in {**p['sources'],**p['inputs']}.items():checked(ROOT/name,h)
    for name,v in p['versions'].items():assert metadata.version(name)==v
    assert read(OUT/'test_results.json')['passed'];return p


def reference_checkpoint(folder,seed,fold,phase,arm,truth):
    m=read(folder/'complete.json');job=read(folder/'job.json');assert m['job_sha256']==sha256(folder/'job.json')
    assert m['fold']==fold and m['training_index_sha256']==index_hash(cv_splits(seed)[f'{phase}_train_{fold}']) and m['validation_index_sha256']==index_hash(cv_splits(seed)[f'{phase}_valid_{fold}'])
    for n,h in m['files'].items():checked(folder/n,h)
    if arm=='B3':
        assert m['arm']=='B3' and m['seed']==seed and m['phase']==phase and m['converged']
        if 'features' in m:assert m['features']==FEATURES
        assert m['parameters']==read(E18/'frozen_protocol.json')['booster_parameters'];cache=ROOT/m['cache'];checked(cache/'complete.json',m['cache_sha256']);integrity=read(cache/'integrity.json');assert integrity['self_label_excluded'] and not integrity['validation_labels_available_to_encoder']
        if phase=='outer':assert not m['validation_labels_available'] and not m['outer_eval_set_used']
        glmfolder=ROOT/job['glm_folder'];checked(glmfolder/'complete.json',m['glm_checkpoint_sha256']);gm=read(glmfolder/'complete.json');assert gm['training_index_sha256']==m['training_index_sha256'] and gm['phase']==phase and gm['converged']
    else:
        assert seed==42 and m['model']=='xgboost' and m['mode']==phase and m['reload_parity']<=1e-7
        assert m['convergence_status']=='early_stopped' if phase=='inner' else not m['outer_eval_set_used']
        model=joblib.load(folder/'pipeline.joblib').named_steps['model'];params=read(E15/'benchmark_protocol.json')['model_configs']['xgboost']
        for name,v in params.items():assert model.get_params()[name]==(m['selected_rounds'] if name=='n_estimators' and phase=='outer' else v)
        assert model.get_params().get('early_stopping_rounds')==(100 if phase=='inner' else None)
    pred=np.load(folder/'prediction.npy');vi=cv_splits(seed)[f'{phase}_valid_{fold}'];assert pred.shape==(len(vi),) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all();metric=metrics(truth.is_fraud.to_numpy()[vi],pred)
    if arm=='B3' and phase=='inner':assert abs(metric['roc_auc']-m['roc_auc'])<1e-12
    if arm=='X0' and phase=='inner':assert abs(metric['roc_auc']-read(folder/'complexity.json')['inner_auc'])<1e-12
    return dict(passed=True,folder=str(folder.relative_to(ROOT)),metadata_sha256=sha256(folder/'complete.json'),prediction_sha256=sha256(folder/'prediction.npy'),training_index_sha256=m['training_index_sha256'],validation_index_sha256=m['validation_index_sha256'],**metric,selected_rounds=m.get('selected_rounds',m.get('rounds')),train_auc=m['train_auc'],files={str((folder/n).relative_to(ROOT)):h for n,h in m['files'].items()})


def preflight():
    if PROTOCOL.exists():verify();return True
    load_config();OUT.mkdir(parents=True,exist_ok=True);p15=read(E15/'benchmark_protocol.json');old=read(P10);truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);assert len(truth)==699960 and truth.id.is_unique and set(truth.is_fraud)=={0,1}
    assert p15['features']==ORIGINAL and old['original_features']+old['new_features']==FEATURES and p15['XGBoost']['patience']==100
    refs={};splitproof={}
    for seed in [42,2026]:
        verify_splits(cv_splits(seed),old['split_hashes'][str(seed)],len(truth));cv_validate_a1(seed,truth);splitproof[str(seed)]=old['split_hashes'][str(seed)]
        b=align_oof(pd.read_csv(E18/f'oof_B3_seed{seed}.csv'),truth,cv_splits(seed),seed)
        refs[f'B3_seed{seed}']=dict(path=str((E18/f'oof_B3_seed{seed}.csv').relative_to(ROOT)),sha256=sha256(E18/f'oof_B3_seed{seed}.csv'),folds=[])
        for f in [1,2,3]:
            folder=E18/'fits'/f'B3_seed{seed}_fold{f}_outer_attempt1';r=reference_checkpoint(folder,seed,f,'outer','B3',truth);v=cv_splits(seed)[f'outer_valid_{f}'];np.testing.assert_allclose(b.prediction.to_numpy()[v],np.load(folder/'prediction.npy'),rtol=0,atol=2e-16);refs[f'B3_seed{seed}']['folds'].append(r)
    x0=align_oof(pd.read_csv(E15/'oof_xgboost_seed42.csv'),truth,cv_splits(42),42);outerproof=[]
    for f in [1,2,3]:
        folder=E15/'fits'/f'xgboost_fold{f}_outer';r=reference_checkpoint(folder,42,f,'outer','X0',truth);v=cv_splits(42)[f'outer_valid_{f}'];np.testing.assert_allclose(x0.prediction.to_numpy()[v],np.load(folder/'prediction.npy'),rtol=0,atol=2e-16);outerproof.append(r)
    refs['X0_seed42']=dict(path=str((E15/'oof_xgboost_seed42.csv').relative_to(ROOT)),sha256=sha256(E15/'oof_xgboost_seed42.csv'),folds=outerproof,seed2026_available=False)
    try:refs['X0_inner']=reference_checkpoint(E15/'fits/xgboost_fold1_inner',42,1,'inner','X0',truth)
    except Exception as exc:refs['X0_inner']=dict(passed=False,reason=repr(exc),registered_control_replay=True)
    try:refs['B3_inner']=reference_checkpoint(E18/'fits/B3_seed42_fold1_inner_attempt1',42,1,'inner','B3',truth)
    except Exception as exc:refs['B3_inner']=dict(passed=False,status='inner_b3_predictions_unavailable',reason=repr(exc))
    publish(OUT/'reference_verification.json',refs);publish(OUT/'split_verification.json',dict(passed=True,rows=699960,saved_split_hashes=splitproof,preserve_saved_inner_row_order=True))
    versions={n:metadata.version(n) for n in ['xgboost','numpy','pandas','scipy','scikit-learn','joblib','psutil','threadpoolctl','lightgbm']};assert all(versions[k]==v for k,v in p15['versions'].items())
    publish(OUT/'environment.json',dict(python=sys.executable,versions=versions,resources=sample(),packages_installed=False,official_stable_docs='3.4.2; installed3.4.1 pinned and tested locally'))
    publish(OUT/'xgboost_config.json',dict(parameters=p15['model_configs']['xgboost'],patience=100,early_stopping_location='constructor, inner only',outer_rounds='best_iteration zero-based+1',dense_float32=True))
    publish(OUT/'feature_schema.json',dict(X0=ORIGINAL,X1=FEATURES,TE=FEATURE_NAMES,column_order='Exact E15 expanded original prefix then18TE',expected_columns_when_same_vocab=dict(X0=54,X1=72),actual_columns_recorded_per_fit=True))
    if memory_reason(sample()):publish(OUT/'test_results.json',dict(passed=False,tests_run=0,status='resource_pending'));state('code_ready_training_pending',reason='RAM below2GiB for preflight synthetic checks');return False
    import unittest
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf8') as log:result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_xgboost_digit_te','tests.test_per_value_hierarchical_te.EncoderTests']))
    publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],main_model_fits=0));assert result.wasSuccessful()
    inputs=['data/raw/train.csv','configs/experiment10_digit_te_protocol.json','results/evaluations/stage2/cv_splits.npz','results/evaluations/stage3a/cv_splits_seed2026.npz',str((E15/'benchmark_protocol.json').relative_to(ROOT)),str((E15/'feature_schema.json').relative_to(ROOT)),str((E18/'frozen_protocol.json').relative_to(ROOT)),str((E18/'experiment_summary.json').relative_to(ROOT)),str((OUT/'reference_verification.json').relative_to(ROOT))]
    for seed in [42,2026]:inputs +=[f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv',str((E18/f'oof_B3_seed{seed}.csv').relative_to(ROOT))]
    inputs.append(str((E15/'oof_xgboost_seed42.csv').relative_to(ROOT)))
    for row in [refs['X0_inner'],refs['B3_inner']]+[r for seed in [42,2026] for r in refs[f'B3_seed{seed}']['folds']]+outerproof:
        if row['passed']:inputs +=[str((ROOT/row['folder']/'complete.json').relative_to(ROOT)),*row['files']]
    sources=['scripts/run_xgboost_digit_te.py','src/xgboost_digit_te.py','src/xgboost_digit_reporting.py','tests/test_xgboost_digit_te.py','src/classical_ml_preprocessing.py','src/digit_key_target_encoder.py','src/per_value_hierarchical_te.py','src/glm_initialized_lightgbm.py','src/public_methods_math.py','src/catboost_digit_te.py','src/common.py','scripts/run_tabm_pilot.py','scripts/run_classical_ml_benchmark.py','scripts/catboost_process_tree_watchdog.py']
    p=dict(experiment=19,features=FEATURES,parameters=p15['model_configs']['xgboost'],patience=100,preprocessing='Train-only exact E15 raw prefix, densefloat32; append18TE generated float64 beforehand',encoder=dict(folds=5,seed=731,smoothing=20,source_sha256=sha256(ROOT/'src/digit_key_target_encoder.py'),scope='Fresh I→J and T→V, complement-only priors, saved row order'),
        screening=dict(seed=42,fold=1,partition='savedI/J',X0=refs['X0_inner'],B3=refs['B3_inner'],promotion='X1-X0>0 OR predefinedR19-A minus B3>0; valid convergence/correctness required'),
        full_cv=dict(seeds=[42,2026],folds=[1,2,3],order='seed42 then2026, fold1/2/3 inner beforeouter',screen_reuse='exact X1 seed42fold1 inner checkpoint'),fit_budget=dict(X1_logical_fits=12,X0_control_replay=int(not refs['X0_inner']['passed']),maximum_attempts_per_X1_logical_stage=2,X0_replay_maximum=1,automatic_retry=False),
        recipes=RECIPES,gate=dict(reference='B3',mean_delta_min_each_seed=.0005,positive_folds_min_each_seed=2,worst_delta_min=-.001,valid_convergence_required=True),weak_competition_gate='For fixed blends: mean_delta>0 in both seeds, >=2positivefolds/seed,worst>=-.001,valid convergence and methodology; exploratory only',selection_tie='Maximin seed mean_delta; within1e-4 prefer X1 thenR19-A thenR19-B',
        bootstrap=dict(replicates=1000,rng=190731,finalists=['X1','R19-A'],reference='B3',strata='fold,target within seed',selection_bias_corrected=False,R19_B='Metrics/gate diagnostic only, no post-hoc CI selection'),
        diversity=dict(pairs_per_fold=200000,pair_seed_rule='19731+seed*10+fold',chunk=50000,exact_auc='sklearn sorting, never pair-sample estimate'),
        resources=dict(threads=2,sequential=True,start_available_bytes=START,min_available_bytes=MIN,max_combined_rss_bytes=RSS,active_worker_seconds=BUDGET),versions=versions,
        public_scores='User-reported B3 .95047 current incumbent; no new Public inference in E19',no=['test inference','submissions','seed3407','HPO','E17 features','E20/E21 execution'],
        inputs={n:sha256(ROOT/n) for n in dict.fromkeys(inputs)},sources={n:sha256(ROOT/n) for n in sources})
    publish(PROTOCOL,p);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)));publish(OUT/'fit_ledger.json',[]);state('code_ready_training_pending',preflight_passed=True);print('FrozenE19',sha256(PROTOCOL),flush=True);return True


def cache_phase(job,check):
    seed,fold,phase=job['seed'],job['fold'],job['phase'];s=cv_splits(seed);ti,vi=[s[f'{phase}_{role}_{fold}'] for role in ['train','valid']];folder=OUT/'encoding'/f'seed{seed}_fold{fold}_{phase}';folder.mkdir(parents=True,exist_ok=True)
    key=dict(protocol_sha256=sha256(PROTOCOL),seed=seed,fold=fold,phase=phase,train_sha256=index_hash(ti),valid_sha256=index_hash(vi),features=FEATURES)
    if (folder/'complete.json').exists():
        c=read(folder/'complete.json');assert c['key']==key
        for n,h in c['files'].items():check();checked(folder/n,h)
        return (*joblib.load(folder/'data.joblib',mmap_mode='r'),folder)
    check();raw=pd.read_csv(ROOT/'data/raw/train.csv',usecols=ORIGINAL);a,b=raw.iloc[ti],raw.iloc[vi];del raw;parts=[];needed=np.union1d(ti,vi) if phase=='inner' else ti
    for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud'],chunksize=50000):check();parts.append(chunk.loc[chunk.index.isin(needed)])
    labels=pd.concat(parts);yt=labels.loc[ti,'is_fraud'].to_numpy(dtype=np.uint8);yv=labels.loc[vi,'is_fraud'].to_numpy(dtype=np.uint8) if phase=='inner' else None;del parts,labels,chunk
    tx,vx,encoder,diag,proof,assign=prepare(a,yt,b,ti,vi,'C0',check=check,reference_indices=ti)
    for c in CATEGORICAL:tx[c]=a[c].to_numpy();vx[c]=b[c].to_numpy()
    if (seed,fold,phase)==(42,1,'inner'):
        oldcache=E18/'encoding/seed42_fold1_inner';oa,ob,oy,ov=joblib.load(oldcache/'data.joblib',mmap_mode='r');np.testing.assert_array_equal(yt,oy);np.testing.assert_array_equal(yv,ov)
        for name in FEATURES:check();np.testing.assert_array_equal(tx[name].to_numpy(),oa[name].to_numpy());np.testing.assert_array_equal(vx[name].to_numpy(),ob[name].to_numpy())
        publish(folder/'a1_matrix_parity.json',dict(passed=True,rowsI=len(ti),rowsJ=len(vi),features=42,maximum_difference=0.));del oa,ob,oy,ov
    probe=b.iloc[:1000].copy();del a,b;gc.collect();check();atomic_model(folder/'data.joblib',(tx,vx,yt,yv));atomic_model(folder/'encoder.joblib',encoder);atomic_model(folder/'raw_probe.joblib',probe);np.save(folder/'encoder_folds.npy',assign);publish(folder/'integrity.json',dict(proof,key=key,outer_validation_labels_stored=False));atomic_csv(pd.DataFrame(diag),folder/'diagnostics.csv')
    names=['data.joblib','encoder.joblib','raw_probe.joblib','encoder_folds.npy','integrity.json','diagnostics.csv']+(['a1_matrix_parity.json'] if (folder/'a1_matrix_parity.json').exists() else []);publish(folder/'complete.json',dict(key=key,files={n:sha256(folder/n) for n in names}));return tx,vx,yt,yv,folder


def checkpoint(folder):
    p=verify();m=read(folder/'complete.json');j=read(folder/'job.json');assert m['protocol_sha256']==sha256(PROTOCOL) and m['job_sha256']==sha256(folder/'job.json')
    for k in ['fit_id','arm','seed','fold','phase']:assert m[k]==j[k]
    assert m['parameters']==p['parameters']
    required={'model.ubj','design.joblib','prediction.npy','preprocessing.json','matrix_probe.json','importance.json','model_config.json'}
    if j['phase']=='inner':required.add('curve.json')
    assert required.issubset(m['files'])
    for n,h in m['files'].items():checked(folder/n,h)
    cache=ROOT/m['cache'];checked(cache/'complete.json',m['cache_sha256']);c=read(cache/'complete.json');s=cv_splits(j['seed'])
    for role in ['train','valid']:assert m[f'{role}_sha256']==c['key'][f'{role}_sha256']==index_hash(s[f'{j["phase"]}_{role}_{j["fold"]}'])
    for n in ['integrity.json','encoder_folds.npy']:checked(cache/n,c['files'][n])
    proof=read(cache/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder']
    pred=np.load(folder/'prediction.npy',mmap_mode='r');assert pred.shape==(m['validation_rows'],) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
    if j['phase']=='outer':assert not m['validation_labels_available'] and not m['outer_eval_set_used'] and m['selected_rounds']==j['rounds']==m['stored_rounds']
    return m


def worker(path):
    p=verify();j=read(path);folder=Path(j['folder']);assert folder.parent==OUT/'fits' and j['seed'] in [42,2026] and j['fold'] in [1,2,3];assert j['protocol_sha256']==sha256(PROTOCOL);j['worker_started_unix']=time.time();stop=threading.Event()
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    monitor=threading.Thread(target=worker_watchdog,args=(j,folder,stop),daemon=True);monitor.start()
    def check():
        if not monitor.is_alive():raise RuntimeError('Watchdog died')
        error=memory_reason(sample())
        if error:raise MemoryError(error)
    try:
        with threadpool_limits(limits=2):
            if j['arm']=='analysis':analysis_worker(j,check);publish(folder/'complete.json',dict(analysis=True,model_fits=0));return
            tx,vx,yt,yv,cache=cache_phase(j,check);inner=j['phase']=='inner';assert (yv is not None)==inner;arm=j['arm'];columns=ORIGINAL if arm=='X0' else FEATURES
            design=XGBDesign(read(E15/'feature_schema.json'),arm).fit(tx[columns]);a=design.transform(tx[columns]);check();b=design.transform(vx[columns]);check()
            if (j['seed'],j['fold'],j['phase'])==(42,1,'inner') and read(OUT/'reference_verification.json')['X0_inner']['passed']:
                ref=joblib.load(E15/'fits/xgboost_fold1_inner/pipeline.joblib').named_steps['preprocess'];ra=ref.transform(tx[ORIGINAL]);rb=ref.transform(vx[ORIGINAL]);np.testing.assert_array_equal(a[:,:ra.shape[1]],ra);np.testing.assert_array_equal(b[:,:rb.shape[1]],rb)
                publish(folder/'e15_raw_prefix_parity.json',dict(passed=True,columns=ra.shape[1],training_rows=len(a),validation_rows=len(b),maximum_difference=0.));del ref,ra,rb;gc.collect();check()
            publish(folder/'preprocessing.json',design.metadata());publish(folder/'matrix_probe.json',dict(train_shape=list(a.shape),valid_shape=list(b.shape),dtype=str(a.dtype),train_bytes=a.nbytes,valid_bytes=b.nbytes,resources=sample()))
            class Guard(xgb.callback.TrainingCallback):
                def after_iteration(self,model,epoch,evals_log):
                    if epoch%10==0:check()
                    return False
            params=dict(p['parameters']);kwargs=dict(verbose=False)
            if inner:params['early_stopping_rounds']=100;kwargs['eval_set']=[(b,yv)]
            else:params['n_estimators']=j['rounds']
            params['callbacks']=[Guard()];model=xgb.XGBClassifier(**params);check();publish(folder/'estimator_fit_started.json',dict(time_unix=time.time()));start=time.perf_counter();model.fit(a,yt,**kwargs);seconds=time.perf_counter()-start;check()
            pred=model.predict_proba(b)[:,1];assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all();np.save(folder/'prediction.npy',pred);train_auc=metrics(yt,model.predict_proba(a)[:,1])['roc_auc'];model.save_model(folder/'model.ubj');atomic_model(folder/'design.joblib',design)
            loaded=xgb.XGBClassifier();loaded.load_model(folder/'model.ubj');d=joblib.load(folder/'design.joblib');encoder=joblib.load(cache/'encoder.joblib');raw=joblib.load(cache/'raw_probe.joblib');fresh=encoder.transform(raw)
            for c in CATEGORICAL:fresh[c]=raw[c].to_numpy()
            fresh_matrix=d.transform(fresh[columns]);np.testing.assert_array_equal(fresh_matrix,b[:len(fresh_matrix)]);q=loaded.predict_proba(fresh_matrix)[:,1];parity=float(np.max(np.abs(pred[:len(q)]-q)));assert parity<=1e-7
            stored=model.get_booster().num_boosted_rounds();info=dict(fit_id=j['fit_id'],arm=arm,seed=j['seed'],fold=j['fold'],phase=j['phase'],parameters=p['parameters'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(path),cache=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),train_sha256=read(cache/'complete.json')['key']['train_sha256'],valid_sha256=read(cache/'complete.json')['key']['valid_sha256'],training_rows=len(tx),validation_rows=len(vx),encoded_columns=a.shape[1],logical_features=len(columns),train_auc=train_auc,fit_seconds=seconds,reload_parity=parity,stored_rounds=stored,validation_labels_available=inner,outer_eval_set_used=False,cpu_pools=threadpool_info())
            if inner:
                selected=selection(model);info.update(selected,**metrics(yv,pred));publish(folder/'curve.json',model.evals_result()['validation_0']['auc']);np.testing.assert_allclose(model.predict_proba(b,iteration_range=(0,selected['selected_rounds']))[:,1],pred,atol=0,rtol=0)
            else:assert stored==j['rounds'];info.update(selected_rounds=j['rounds'],converged=True,cap_limited=False)
            publish(folder/'importance.json',dict(zip(design.names,model.feature_importances_.astype(float).tolist())));publish(folder/'model_config.json',json.loads(model.get_booster().save_config()));check()
            names=['model.ubj','design.joblib','prediction.npy','preprocessing.json','matrix_probe.json','importance.json','model_config.json']+(['curve.json'] if inner else [])+(['e15_raw_prefix_parity.json'] if (folder/'e15_raw_prefix_parity.json').exists() else []);info['files']={n:sha256(folder/n) for n in names};publish(folder/'complete.json',info);print('Completed',j['fit_id'],'converged',info['converged'],'rounds',info['selected_rounds'],flush=True)
    except BaseException as exc:publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();monitor.join(timeout=5)


def save_ledger(rows):
    publish(OUT/'fit_ledger.json',rows)
    atomic_csv(pd.DataFrame(rows),OUT/'fit_ledger.csv')


def ledger():
    rows=read(OUT/'fit_ledger.json') if (OUT/'fit_ledger.json').exists() else []
    for r in rows:
        folder=ROOT/r['folder']
        if r['status']=='complete':
            checked(folder/'complete.json',r['metadata_sha256']);checkpoint(folder)
        elif (folder/'complete.json').exists():
            checkpoint(folder);r.update(status='complete',metadata_sha256=sha256(folder/'complete.json'))
        else:r['status']='interrupted'
        r['estimator_started']=(folder/'estimator_fit_started.json').exists()
        if r.get('wall_seconds') is None:
            samples=telemetry_records(folder/'supervisor_resources.jsonl')
            r['wall_seconds']=read(folder/'supervisor_result.json')['wall_seconds'] if (folder/'supervisor_result.json').exists() else max([s['elapsed_seconds'] for s in samples],default=read(folder/'job.json')['remaining_seconds'])+7
    return rows


def consumed(rows):
    analyses=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else []
    for r in analyses:
        if r.get('wall_seconds') is None:
            f=ROOT/r['folder'];s=telemetry_records(f/'supervisor_resources.jsonl');r['wall_seconds']=read(f/'supervisor_result.json')['wall_seconds'] if (f/'supervisor_result.json').exists() else max([x['elapsed_seconds'] for x in s],default=read(f/'job.json')['remaining_seconds'])+7;r['status']='interrupted'
    if analyses:publish(OUT/'analysis_ledger.json',analyses)
    return sum(r.get('wall_seconds',0) for r in rows+analyses)


def blocked(reason):state('code_ready_training_pending',execution_status='resource_blocked',reason=reason,experiment_complete=False)


def execute(spec):
    verify();rows=ledger();done=[r for r in rows if r['fit_id']==spec['fit_id'] and r['status']=='complete']
    if done:
        folder=ROOT/done[0]['folder'];m=checkpoint(folder)
        if 'rounds' in spec:assert m['selected_rounds']==spec['rounds']
        return m,folder
    probe=sample();reason=memory_reason(probe,True);remaining=BUDGET-consumed(rows);publish(OUT/f'pre_fit_probe_{spec["fit_id"]}.json',dict(resources=probe,reason=reason))
    if reason or remaining<=0:blocked(reason or '10800s active worker budget exhausted');return None,None
    attempts=sum(r['fit_id']==spec['fit_id'] for r in rows);limit=1 if spec['arm']=='X0' else 2
    if attempts>=limit:state('runtime_blocked',reason='Registered attempt limit exhausted',fit_id=spec['fit_id']);return None,None
    folder=OUT/'fits'/f'{spec["fit_id"]}_attempt{attempts+1}';folder.mkdir(parents=True,exist_ok=False)
    job=dict(spec,folder=str(folder),protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining)
    publish(folder/'job.json',job);rows.append(dict(spec,folder=str(folder.relative_to(ROOT)),status='started',wall_seconds=None,estimator_started=False));save_ledger(rows)
    result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining)
    rows[-1].update(wall_seconds=result['wall_seconds'],estimator_started=(folder/'estimator_fit_started.json').exists())
    if result['reason'] or result['exit_code']:
        error=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else read(folder/'worker_error.json') if (folder/'worker_error.json').exists() else result
        rows[-1].update(status='interrupted',error=error);save_ledger(rows)
        if any(w in json.dumps(error) for w in ['RAM','RSS','MemoryError','allocate','resource_blocked']):blocked(str(error))
        else:state('runtime_blocked',reason=str(error))
        return None,None
    m=checkpoint(folder);rows[-1].update(status='complete',metadata_sha256=sha256(folder/'complete.json'));save_ledger(rows);state('running',last_fit=spec['fit_id']);return m,folder


def stage(arm,seed,fold,phase,rounds=None):
    spec=dict(arm=arm,seed=seed,fold=fold,phase=phase,fit_id=f'{arm}_seed{seed}_fold{fold}_{phase}')
    if rounds is not None:spec['rounds']=int(rounds)
    return execute(spec)


def screening():
    refs=read(OUT/'reference_verification.json');rows=[]
    if refs['X0_inner']['passed']:control=refs['X0_inner'];control_folder=ROOT/control['folder']
    else:
        control,control_folder=stage('X0',42,1,'inner')
        if control is None:return False
    rows.append(dict(arm='X0',roc_auc=control['roc_auc'],average_precision=control['average_precision'],selected_rounds=control['selected_rounds'],train_auc=control['train_auc'],converged=control.get('converged',True),source=str(control_folder.relative_to(ROOT)),reused=refs['X0_inner']['passed']))
    m,folder=stage('X1',42,1,'inner')
    if m is None:atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv');return False
    rows.append(dict(arm='X1',roc_auc=m['roc_auc'],average_precision=m['average_precision'],selected_rounds=m['selected_rounds'],train_auc=m['train_auc'],converged=m['converged'],fit_seconds=m['fit_seconds'],source=str(folder.relative_to(ROOT)),delta_auc_vs_X0=m['roc_auc']-control['roc_auc'],reload_parity=m['reload_parity']))
    gain=False
    if refs['B3_inner']['passed']:
        b=refs['B3_inner'];j=cv_splits(42)['inner_valid_1'];y=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud']).is_fraud.to_numpy()[j];blend=logit_blend(np.load(ROOT/b['folder']/'prediction.npy'),np.load(folder/'prediction.npy'),.25);metric=metrics(y,blend);gain=metric['roc_auc']>b['roc_auc']
        rows.extend([dict(arm='B3',roc_auc=b['roc_auc'],average_precision=b['average_precision'],source=b['folder'],converged=True),dict(arm='R19-A',**metric,delta_auc_vs_B3=metric['roc_auc']-b['roc_auc'],converged=m['converged'])])
    for r in rows:
        if 'train_auc' in r:r['train_validation_gap']=r['train_auc']-r['roc_auc']
    atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv');promote=bool(m['converged'] and control.get('converged',True) and (m['roc_auc']>control['roc_auc'] or gain))
    publish(OUT/'screening_decision.json',dict(promoted=promote,representation_delta_auc=m['roc_auc']-control['roc_auc'],R19_A_positive_contribution=gain,valid_convergence=m['converged'],B3_diagnostic_available=refs['B3_inner']['passed']))
    if not promote:state('screening_not_promising' if m['converged'] else 'convergence_inconclusive',experiment_complete=True)
    return promote


def reference_frames(seed,truth):
    paths={'A1':ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv','B3':E18/f'oof_B3_seed{seed}.csv'}
    if seed==42:paths['X0']=E15/'oof_xgboost_seed42.csv'
    return {a:align_oof(pd.read_csv(p),truth,cv_splits(seed),seed) for a,p in paths.items()}


def collect():
    rows=ledger() if PROTOCOL.exists() else [];truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);foldrows=[];summaries=[];deltas=[];gates=[];completed_seeds=[];details=[];diags=[];imps=[]
    for r in rows:
        f=ROOT/r['folder'];samples=telemetry_records(f/'supervisor_resources.jsonl');details.append(dict(fit_id=r['fit_id'],status=r['status'],wall_seconds=r.get('wall_seconds'),estimator_started=r.get('estimator_started',False),peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples],default=None)))
        if r['status']=='complete':
            m=checkpoint(f);details[-1].update({k:m[k] for k in ['fit_seconds','selected_rounds','stored_rounds','encoded_columns','train_auc','converged','reload_parity']})
            for name,v in read(f/'importance.json').items():imps.append(dict(fit_id=r['fit_id'],feature=name,gain_normalized=v))
    for c in (OUT/'encoding').glob('*/complete.json') if (OUT/'encoding').exists() else []:
        meta=read(c)
        if 'diagnostics.csv' in meta['files']:checked(c.parent/'diagnostics.csv',meta['files']['diagnostics.csv']);d=pd.read_csv(c.parent/'diagnostics.csv');d['scope']=c.parent.name;diags.append(d)
    if diags:atomic_csv(pd.concat(diags,ignore_index=True),OUT/'te_diagnostics.csv')
    if imps:atomic_csv(pd.DataFrame(imps),OUT/'feature_importance.csv')
    for seed in [42,2026]:
        outer=[r for r in rows if r['arm']=='X1' and r['seed']==seed and r['phase']=='outer' and r['status']=='complete']
        if {r['fold'] for r in outer}!={1,2,3}:continue
        pred=np.full(len(truth),np.nan,dtype=np.float64);fold=np.zeros(len(truth),dtype=int);provenance=np.empty(len(truth),dtype=object);valid=True
        for r in outer:
            f=ROOT/r['folder'];m=checkpoint(f);v=cv_splits(seed)[f'outer_valid_{r["fold"]}'];assert np.isnan(pred[v]).all();pred[v]=np.load(f/'prediction.npy');fold[v]=r['fold'];provenance[v]=sha256(f/'complete.json')
            inner=[x for x in rows if x['arm']=='X1' and x['seed']==seed and x['fold']==r['fold'] and x['phase']=='inner' and x['status']=='complete'];assert len(inner)==1;mi=checkpoint(ROOT/inner[0]['folder']);valid=valid and mi['converged'];assert m['selected_rounds']==mi['selected_rounds']
        assert np.isfinite(pred).all() and (fold>0).all();frame=pd.DataFrame(dict(row_index=np.arange(len(truth)),id=truth.id,y_true=truth.is_fraud,fold=fold,prediction=pred,split_seed=seed,checkpoint_sha256=provenance,protocol_sha256=sha256(PROTOCOL)));atomic_csv(frame,OUT/f'oof_X1_seed{seed}.csv')
        publish(OUT/f'oof_X1_seed{seed}_provenance.json',dict(protocol_sha256=sha256(PROTOCOL),data_sha256=sha256(ROOT/'data/raw/train.csv'),parameters_sha256=sha256(OUT/'xgboost_config.json'),schema_sha256=sha256(OUT/'feature_schema.json'),splits=read(P10)['split_hashes'][str(seed)],files={r['fit_id']:sha256(ROOT/r['folder']/'complete.json') for r in outer},OOF_sha256=sha256(OUT/f'oof_X1_seed{seed}.csv')))
        frames=reference_frames(seed,truth);frames['X1']=align_oof(frame,truth,cv_splits(seed),seed)
        for recipe,weight in RECIPES.items():
            frames[recipe]=frame.copy();frames[recipe]['prediction']=logit_blend(frames['B3'].prediction.to_numpy(),pred,weight);atomic_csv(frames[recipe],OUT/f'oof_{recipe}_seed{seed}.csv')
        seedrows=[]
        for arm,fr in frames.items():
            for f in [1,2,3]:
                mask=fold==f;met=metrics(truth.is_fraud.to_numpy()[mask],fr.prediction.to_numpy()[mask]);item=dict(arm=arm,seed=seed,fold=f,**met)
                if arm=='X1':
                    mr=next(r for r in outer if r['fold']==f);m=checkpoint(ROOT/mr['folder']);item.update(train_auc=m['train_auc'],train_validation_gap=m['train_auc']-met['roc_auc'],selected_rounds=m['selected_rounds'],encoded_columns=m['encoded_columns'])
                seedrows.append(item)
            a=[r for r in seedrows if r['arm']==arm];pooled=metrics(truth.is_fraud,fr.prediction);summaries.append(dict(arm=arm,seed=seed,mean_auc=float(np.mean([r['roc_auc'] for r in a])),std_auc=float(np.std([r['roc_auc'] for r in a],ddof=1)),mean_ap=float(np.mean([r['average_precision'] for r in a])),pooled_auc=pooled['roc_auc'],pooled_ap=pooled['average_precision']))
        foldrows.extend(seedrows)
        for candidate in ['X1','R19-A','R19-B']:
            for reference in ['A1','B3']+(['X0'] if seed==42 and candidate=='X1' else []):
                ds=[]
                for f in [1,2,3]:
                    a=next(r for r in seedrows if r['arm']==candidate and r['fold']==f);b=next(r for r in seedrows if r['arm']==reference and r['fold']==f);ds.append(a['roc_auc']-b['roc_auc']);deltas.append(dict(candidate=candidate,reference=reference,seed=seed,fold=f,delta_auc=ds[-1],delta_ap=a['average_precision']-b['average_precision']))
                if reference=='B3':gates.append(dict(candidate=candidate,seed=seed,mean_delta_auc=float(np.mean(ds)),worst_delta_auc=float(min(ds)),positive_folds=int(np.sum(np.array(ds)>0)),valid_convergence=bool(valid),strict_gate=gate(ds,valid),weak_gate=gate(ds,valid,False)))
        completed_seeds.append(seed)
    if foldrows:
        atomic_csv(pd.DataFrame(foldrows),OUT/'fold_results.csv');atomic_csv(pd.DataFrame(summaries),OUT/'cv_summary.csv');atomic_csv(pd.DataFrame(deltas),OUT/'paired_deltas.csv');atomic_csv(pd.DataFrame(gates),OUT/'selection_gate.csv');atomic_csv(pd.DataFrame(summaries).query("arm in ['R19-A','R19-B']"),OUT/'ensemble_results.csv')
    analysisrows=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else []
    for r in analysisrows:
        ss=telemetry_records(ROOT/r['folder']/'supervisor_resources.jsonl');details.append(dict(fit_id=f'analysis_seed{r["seed"]}',status=r['status'],wall_seconds=r.get('wall_seconds'),peak_combined_rss_bytes=max([s['rss_bytes'] for s in ss],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in ss],default=None)))
    resources=dict(stages=details,peak_combined_rss_bytes=max([r['peak_combined_rss_bytes'] for r in details if r['peak_combined_rss_bytes'] is not None],default=None),minimum_available_ram_bytes=min([r['minimum_available_ram_bytes'] for r in details if r['minimum_available_ram_bytes'] is not None],default=None),active_worker_seconds=consumed(rows),threads=2,sequential=True);publish(OUT/'resource_usage.json',resources)
    selection_result=decision(gates);s=read(OUT/'run_state.json') if (OUT/'run_state.json').exists() else dict(status='code_ready_training_pending')
    analysisdone=all((OUT/f'analysis_seed{seed}/complete.json').exists() for seed in [42,2026])
    if completed_seeds==[42,2026] and analysisdone:s=dict(status=selection_result['status'],code_complete=True,experiment_complete=True);publish(OUT/'run_state.json',s)
    result=dict(state=s,protocol_sha256=sha256(PROTOCOL) if PROTOCOL.exists() else None,completed_seeds=completed_seeds,full_cv_complete=completed_seeds==[42,2026],analyses_complete=analysisdone,cv_summary=summaries,selection_gate=gates,decision=selection_result,physical_estimator_attempts=sum(r.get('estimator_started',False) for r in rows),successful_estimator_fits=sum(r['status']=='complete' for r in rows),resources=resources,public_incumbent=dict(arm='B3',score=.95047,source='user-reported'),public_prediction=None)
    publish(OUT/'experiment_summary.json',result);return result


def analysis_worker(job,check):
    from src.catboost_digit_te import weighted_rank_auc
    seed=job['seed'];truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);frames=reference_frames(seed,truth);names=['B3','X1','R19-A'];dest=OUT/f'analysis_seed{seed}';dest.mkdir(exist_ok=True)
    for a in ['X1','R19-A','R19-B']:
        check();path=OUT/f'oof_{a}_seed{seed}.csv';checked(path,job['input_hashes'][a]);frames[a]=align_oof(pd.read_csv(path),truth,cv_splits(seed),seed)
    checked(E18/f'oof_B3_seed{seed}.csv',job['input_hashes']['B3']);scopes=[];y=truth.is_fraud.to_numpy();fold=frames['B3'].fold.to_numpy()
    for f in [1,2,3]:
        mask=fold==f;yy=y[mask];codes={}
        for arm in names:check();u,c=np.unique(frames[arm].prediction.to_numpy()[mask],return_inverse=True);codes[arm]=(c,len(u))
        scopes.append((np.flatnonzero(yy==1),np.flatnonzero(yy==0),codes))
    identity=dict(inputs=job['input_hashes'],protocol_sha256=sha256(PROTOCOL),seed=seed,replicates=1000,finalists=['X1','R19-A']);cp=dest/'bootstrap_checkpoint.joblib';rng=np.random.default_rng(190731);values={a:[] for a in ['X1','R19-A']}
    if cp.exists():saved=joblib.load(cp);assert saved['identity']==identity;values=saved['values'];rng.bit_generator.state=saved['rng']
    for rep in range(len(values['X1']),1000):
        check();aucs={a:[] for a in names}
        for pos,neg,codes in scopes:
            pw=np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos));nw=np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg))
            for a,(c,n) in codes.items():aucs[a].append(weighted_rank_auc(c,pos,neg,pw,nw,n))
        for a in values:values[a].append(float(np.mean(np.asarray(aucs[a])-aucs['B3'])))
        if (rep+1)%50==0:atomic_model(cp,dict(identity=identity,values=values,rng=rng.bit_generator.state));print('Bootstrap',seed,rep+1,flush=True)
    intervals=[dict(candidate=a,seed=seed,reference='B3',replicates=1000,bootstrap_mean=float(np.mean(v)),ci_lower=float(np.quantile(v,.025)),ci_upper=float(np.quantile(v,.975)),selection_bias_corrected=False) for a,v in values.items()];atomic_csv(pd.DataFrame(intervals),dest/'bootstrap_intervals.csv')
    diversity=[];pairs=[];scale=[];b=frames['B3'].prediction.to_numpy();x=frames['X1'].prediction.to_numpy()
    for f in [0,1,2,3]:
        scope=np.ones(len(y),bool) if not f else fold==f
        for label in ['all',0,1]:
            check();mask=scope if label=='all' else scope&(y==label);diversity.append(dict(seed=seed,fold='pooled' if not f else f,target=label,rows=int(mask.sum()),**correlation(b[mask],x[mask])))
            for a,frame in frames.items():scale.append(dict(arm=a,seed=seed,fold='pooled' if not f else f,target=label,**scores(frame.prediction.to_numpy()[mask],y[mask])))
        if f:pairs.append(dict(seed=seed,fold=f,**pair_disagreements(b,x,y,np.flatnonzero(scope),rng_seed=19731+seed*10+f)))
    for name,rows in [('model_diversity',diversity),('pair_disagreements',pairs),('score_diagnostics',scale)]:check();atomic_csv(pd.DataFrame(rows),dest/f'{name}.csv')
    names=['bootstrap_checkpoint.joblib','bootstrap_intervals.csv','model_diversity.csv','pair_disagreements.csv','score_diagnostics.csv'];publish(dest/'complete.json',dict(identity=identity,files={n:sha256(dest/n) for n in names}))


def analyses():
    for seed in [42,2026]:
        inputs={a:sha256(E18/f'oof_B3_seed{seed}.csv' if a=='B3' else OUT/f'oof_{a}_seed{seed}.csv') for a in ['B3','X1','R19-A','R19-B']};dest=OUT/f'analysis_seed{seed}'
        if (dest/'complete.json').exists():
            c=read(dest/'complete.json');assert c['identity']['inputs']==inputs and c['identity']['protocol_sha256']==sha256(PROTOCOL)
            for n,h in c['files'].items():checked(dest/n,h)
            continue
        reason=memory_reason(sample(),True);remaining=BUDGET-consumed(ledger())
        if reason or remaining<=0:blocked(reason or '10800s worker budget exhausted');return False
        rows=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else [];n=1+sum(r['seed']==seed for r in rows);folder=OUT/'fits'/f'analysis_seed{seed}_attempt{n}';folder.mkdir(parents=True)
        j=dict(folder=str(folder),arm='analysis',seed=seed,fold=1,phase='analysis',input_hashes=inputs,protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining);publish(folder/'job.json',j);rows.append(dict(seed=seed,folder=str(folder.relative_to(ROOT)),status='started',wall_seconds=None));publish(OUT/'analysis_ledger.json',rows)
        result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining);rows[-1].update(wall_seconds=result['wall_seconds'],status='complete' if not result['reason'] and not result['exit_code'] else 'interrupted');publish(OUT/'analysis_ledger.json',rows)
        if rows[-1]['status']!='complete':state('code_ready_training_pending' if result['reason'] else 'runtime_blocked',reason=str(result));return False
    for name in ['bootstrap_intervals','model_diversity','pair_disagreements','score_diagnostics']:atomic_csv(pd.concat([pd.read_csv(OUT/f'analysis_seed{s}/{name}.csv') for s in [42,2026]],ignore_index=True),OUT/f'{name}.csv')
    return True


def run():
    if not preflight():return
    if not screening():return
    for seed in [42,2026]:
        for fold in [1,2,3]:
            m,f=stage('X1',seed,fold,'inner')
            if m is None:return
            if not m['converged']:state('convergence_inconclusive',fit_id=m['fit_id'],experiment_complete=True);return
            m,f=stage('X1',seed,fold,'outer',m['selected_rounds'])
            if m is None:return
    result=collect();assert result['full_cv_complete'];gc.collect();analyses()


def report():
    if PROTOCOL.exists():verify()
    result=collect()
    from src.xgboost_digit_reporting import render
    render(result)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','run','report']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--worker',type=Path);args=parser.parse_args(argv)
    if args.worker:worker(args.worker);return
    with Lock():
        try:
            if args.preflight:preflight()
            elif args.run:run()
        except Exception as exc:
            state('runtime_blocked',reason=repr(exc),traceback=traceback.format_exc());raise
        finally:report()


if __name__=='__main__':main()
