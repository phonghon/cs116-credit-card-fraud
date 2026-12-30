"""Experiment18: fixed GLM24/GLM42 and GLM-initialized shallow LightGBM, guarded nested CV."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[name]='2'
import sys,json,argparse,time,threading,traceback,gc,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,psutil,joblib,lightgbm as lgb
from scipy.special import expit
from threadpoolctl import threadpool_limits,threadpool_info
from src.common import ROOT,sha256,load_config
from src.glm_initialized_lightgbm import FEATURES,GLM_CONFIGS,Design,fit_glm,probability,blend,reconstruct,matrix_info,distribution,correction_diagnostics,coefficient_diagnostics,te_logit
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL,prepare,native_frame
from src.digit_key_target_encoder import FEATURE_NAMES,index_hash
from src.shallow_training import convergence,inspect_model
from src.public_methods_math import verify_splits,metrics,align_oof
from scripts.run_tabm_pilot import cv_splits,cv_validate_a1,supervise_pilot
from scripts.run_classical_ml_benchmark import atomic_model,atomic_csv,worker_watchdog,telemetry_records
from scripts.run_per_value_hierarchical_te import verify_control
from scripts.catboost_process_tree_watchdog import safe_publish_json

OUT=ROOT/'results/evaluations/experiment18_glm_initialized_lightgbm';PROTOCOL=OUT/'frozen_protocol.json';P10=ROOT/'configs/experiment10_digit_te_protocol.json'
START_RAM=3*1024**3;MIN_RAM=2*1024**3;MAX_RSS=3*1024**3;BUDGET=10800;FIT_CAP=25


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def publish(p,v):safe_publish_json(p,v)
def sample():
    m=psutil.Process().memory_info();return dict(time_unix=time.time(),rss_bytes=m.rss,private_bytes=getattr(m,'private',0),available_ram_bytes=psutil.virtual_memory().available)
def memory_reason(s,start=False):
    if s['available_ram_bytes']<(START_RAM if start else MIN_RAM):return 'Available RAM below3GiB start target' if start else 'Available RAM below2GiB hard guard'
    if s['rss_bytes']>MAX_RSS:return 'RSS exceeds3GiB'
    return None


class Lock:
    def __enter__(self):
        import msvcrt
        OUT.mkdir(parents=True,exist_ok=True);self.f=(OUT/'runner.lock').open('a+b');self.f.seek(0,2)
        if self.f.tell()==0:self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:self.f.close();raise RuntimeError('Experiment18 runner/report already running')
        return self
    def __exit__(self,*args):
        import msvcrt
        self.f.seek(0);msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1);self.f.close()


def verify():
    load_config();p=read(PROTOCOL);assert sha256(PROTOCOL)==read(OUT/'protocol_manifest.json')['sha256']
    assert p['glm_configs']==GLM_CONFIGS and p['booster_parameters']==read(P10)['parameters']
    assert p['features']==FEATURES and p['glm_training_logits']=='in_sample' and p['raw_numeric_transform']=='StandardScaler only'
    assert p['resources']==dict(threads=2,sequential=True,start_available_bytes=START_RAM,min_available_bytes=MIN_RAM,max_combined_rss_bytes=MAX_RSS,active_worker_seconds=BUDGET)
    assert p['fit_budget']['main_estimator_attempts']==FIT_CAP
    sources=dict(p['sources']);amendment=OUT/'reporting_recovery_amendment.json'
    if amendment.exists():
        import ast
        a=read(amendment);assert sha256(amendment)==read(OUT/'reporting_recovery_amendment_manifest.json')['sha256'] and a['protocol_sha256']==sha256(PROTOCOL)
        assert a['reporting_only'] and a['model_fits_complete_before_amendment']==25
        for name,h in a['sources'].items():
            archived=ROOT/a['archived_sources'][name];assert sha256(archived)==sources[name]
            if name=='scripts/run_glm_initialized_lightgbm.py':
                def protected(path):return [ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body if not isinstance(n,ast.FunctionDef) or n.name!='verify']
                assert protected(archived)==protected(ROOT/name),'Training/guards/gates/CLI changed in reporting recovery'
            else:assert name=='src/glm_initialized_reporting.py'
            sources[name]=h
    for name,h in {**sources,**p['inputs']}.items():assert sha256(ROOT/name)==h,name
    for name,v in p['versions'].items():assert metadata.version(name)==v
    assert read(OUT/'test_results.json')['passed'] and read(OUT/'init_score_parity.json')['passed']
    return p


def run_tests():
    import unittest
    from tests.test_glm_initialized_lightgbm import init_score_probe
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf-8') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_glm_initialized_lightgbm']))
    publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],skipped=result.skipped,main_estimator_fits=0,synthetic_models='Small synthetic correctness fits only; excluded from main25fit budget'))
    assert result.wasSuccessful();publish(OUT/'init_score_parity.json',init_score_probe())


def preflight():
    if PROTOCOL.exists():verify();return True
    load_config();OUT.mkdir(parents=True,exist_ok=True)
    assert (OUT/'input_manifest.json').exists(),'Historical preservation snapshot required'
    old=read(P10);truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);assert len(truth)==699960 and truth.id.is_unique and set(truth.is_fraud)=={0,1}
    assert read(ROOT/'results/evaluations/experiment17_per_value_hierarchical_te/run_state.json')['status']=='screening_not_promising'
    assert old['original_features']+old['new_features']==FEATURES
    baseline={}
    for seed in [42,2026]:
        verify_splits(cv_splits(seed),old['split_hashes'][str(seed)],len(truth));baseline[str(seed)]=cv_validate_a1(seed,truth)[1]
    control=verify_control(truth);assert control['passed'];publish(OUT/'baseline_verification.json',control)
    publish(OUT/'split_verification.json',dict(passed=True,saved_split_hashes=old['split_hashes'],rows=len(truth),fraud_rows=int(truth.is_fraud.sum()),A1=baseline,inner_order='Preserve saved unsorted I order exactly; outerT saved order'))
    versions={name:metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','lightgbm','psutil','joblib','threadpoolctl']}
    publish(OUT/'environment.json',dict(python=sys.executable,versions=versions,resources=sample(),packages_installed=False))
    publish(OUT/'feature_schema.json',dict(raw=ORIGINAL,legacy_TE=FEATURE_NAMES,tree_features=FEATURES,tree_count=42,GLM_encoded_columns='Train-only categorical OHE expands24/42 logical variables; saved per fit'))
    publish(OUT/'glm_config.json',dict(configs=GLM_CONFIGS,penalty='L2 default',training_logits='in_sample on I/T; not OOF',numeric='training-only StandardScaler, no log1p',categorical='training-only OHE ignore unknown',flags='explicit0/1',TE='clip1e-6/logit/training-only StandardScaler',dtype='float64 CSR',validation_labels_in_preprocessing=False))
    publish(OUT/'booster_config.json',dict(parameters=old['parameters'],inner_patience=200,initial_score='B2 decision_function',validation_initial_score='J B2 decision_function',prediction='sigmoid(z_glm + raw_tree_correction)',boost_from_average='A1 default True retained; supplied init_score takes precedence; synthetic verified'))
    publish(OUT/'protocol_conflicts.json',dict(resolution='User explicitly selected E18 latest method',in_sample_GLM_logits=True,max_iter=1000,raw_numeric_scaling=True,E16_CF3000_log1p='Deferred separate ablation; not rescue in E18',no_adaptive_change_on_convergence_failure=True,B1='E15-compatible C1/max500/tol1e-4 fixed control; E15 has outer models only, no matched inner saved model'))
    if memory_reason(sample()):
        publish(OUT/'test_results.json',dict(passed=False,tests_run=0,status='not_run_resource_pending',main_estimator_fits=0));publish(OUT/'init_score_parity.json',dict(passed=False,status='not_run_resource_pending'))
        block('Available RAM below2GiB for preflight checks; code ready, defer synthetic fitting',execution_status='resource_blocked');return False
    run_tests()
    inputs=['data/raw/train.csv','configs/experiment10_digit_te_protocol.json','results/evaluations/experiment10_digit_te/experiment_config.json','results/evaluations/stage2/cv_splits.npz','results/evaluations/stage3a/cv_splits_seed2026.npz',
        'results/evaluations/experiment10_digit_te/oof_digit_te_seed42.csv','results/evaluations/experiment10_digit_te/oof_digit_te_seed2026.csv',
        'results/evaluations/experiment16_public_methods_audit/experiment18_specification.md','results/evaluations/experiment16_public_methods_audit/public_sources_manifest.json',
        'results/evaluations/experiment17_per_value_hierarchical_te/experiment18_handoff.md','results/evaluations/experiment17_per_value_hierarchical_te/decision_note.md']
    for q in ['complete.json','prediction.npy','model.txt','model_schema.json']:inputs.append(str((ROOT/control['folder']/q).relative_to(ROOT)))
    for q in ['complete.json','integrity.json','encoder_folds.npy','data.joblib']:inputs.append(str((ROOT/control['cache']/q).relative_to(ROOT)))
    inputs.append(str((OUT/'user_protocol_resolution.json').relative_to(ROOT)))
    sources=['scripts/run_glm_initialized_lightgbm.py','src/glm_initialized_lightgbm.py','src/glm_initialized_reporting.py','tests/test_glm_initialized_lightgbm.py',
        'src/digit_key_target_encoder.py','src/per_value_hierarchical_te.py','src/common.py','src/shallow_training.py','src/catboost_digit_te.py','src/public_methods_math.py','scripts/run_per_value_hierarchical_te.py','scripts/run_tabm_pilot.py','scripts/run_classical_ml_benchmark.py','scripts/catboost_process_tree_watchdog.py']
    p=dict(experiment=18,features=FEATURES,glm_configs=GLM_CONFIGS,glm_training_logits='in_sample',raw_numeric_transform='StandardScaler only',booster_parameters=old['parameters'],patience=200,
        saved_split_hashes=old['split_hashes'],encoder='Exact A1 legacy CF5 seed731 complement priors m20, preserve saved I/T order; fresh phase-local maps',
        screening=dict(seed=42,fold=1,partition='I/J',arms=['B1','B2','B3'],reference=control,promotion='B3delta>0 OR predefinedR18delta>0, valid GLM/booster convergence/correctness required',B2_nonconvergence='convergence_inconclusive; do not fit B3 or change config'),
        full_cv=dict(seeds=[42,2026],folds=[1,2,3],order='seed42 then2026, fold1/2/3, B2inner→B3inner→B2outer→B3outer',screen_reuse='seed42fold1 B2/B3 checkpoints exact inner scope'),
        fit_budget=dict(main_estimator_attempts=FIT_CAP,GLM_B1_screen=1,GLM_B2_total=12,offset_booster_total=12,successful_screen_inner_reused=True,automatic_retries=False,interrupted_estimator_attempts_count=True),
        ensemble=dict(name='R18',equation='sigmoid(.5logit(clip(A1,1e-6,1-1e-6))+.5B3_final_raw_margin)',weights=[.5,.5],weight_search=False),
        gate=dict(mean_delta_each_seed=.0005,positive_folds_each_seed=2,worst_fold=-.001,convergence_required=True),primary='mean-fold ROC-AUC',secondary=['AP','pooledOOFAUC'],
        selection='B3 and R18 separate predefined candidates; report each gate; if both pass prefer greater minimum seed mean_delta, tie1e-4 prefer standalone B3',
        bootstrap=dict(replicates=1000,rng=110731,strata='fold,target within seed',comparisons=['B3-B0','R18-B0'],paired=True,selection_bias_corrected=False),
        resources=dict(threads=2,sequential=True,start_available_bytes=START_RAM,min_available_bytes=MIN_RAM,max_combined_rss_bytes=MAX_RSS,active_worker_seconds=BUDGET),
        no=['seed3407','test inference','full data fit','submission','HPO','CF GLM rescue','log1p rescue','E19'],versions=versions,
        inputs={q:sha256(ROOT/q) for q in inputs},sources={q:sha256(ROOT/q) for q in sources})
    publish(PROTOCOL,p);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)));publish(OUT/'fit_ledger.json',[])
    publish(OUT/'run_state.json',dict(status='code_ready_training_pending',preflight_passed=True,experiment_complete=False,code_complete=True))
    print('FrozenE18',sha256(PROTOCOL),flush=True);return True


def phase_cache(job,check):
    phase=job['phase'];split=cv_splits(job['seed']);ti,vi=[split[f'{phase}_{role}_{job["fold"]}'] for role in ['train','valid']]
    key=dict(protocol_sha256=sha256(PROTOCOL),phase=phase,seed=job['seed'],fold=job['fold'],training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi),features=FEATURES)
    folder=OUT/'encoding'/f'seed{job["seed"]}_fold{job["fold"]}_{phase}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        c=read(folder/'complete.json');assert c['key']==key
        for name,h in c['files'].items():check();assert sha256(folder/name)==h
        return (*joblib.load(folder/'data.joblib',mmap_mode='r'),folder)
    check();raw=pd.read_csv(ROOT/'data/raw/train.csv',usecols=ORIGINAL);a,b=raw.iloc[ti],raw.iloc[vi];del raw
    needed=np.union1d(ti,vi) if phase=='inner' else ti;parts=[]
    for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud'],chunksize=50000):check();parts.append(chunk.loc[chunk.index.isin(needed)])
    labels=pd.concat(parts);yt=labels.loc[ti,'is_fraud'].to_numpy(dtype=np.uint8);yv=labels.loc[vi,'is_fraud'].to_numpy(dtype=np.uint8) if phase=='inner' else None;del parts,labels,chunk
    tx,vx,encoder,diag,proof,assigned=prepare(a,yt,b,ti,vi,'C0',check=check,reference_indices=ti)
    if (job['seed'],job['fold'],phase)==(42,1,'inner'):
        control=read(OUT/'baseline_verification.json');oldA,oldB,oldY,oldV=joblib.load(ROOT/control['cache']/'data.joblib',mmap_mode='r')
        np.testing.assert_array_equal(yt,oldY);np.testing.assert_array_equal(yv,oldV)
        for c in FEATURES:check();np.testing.assert_array_equal(tx[c].to_numpy(),oldA[c].to_numpy());np.testing.assert_array_equal(vx[c].to_numpy(),oldB[c].to_numpy())
        np.testing.assert_array_equal(assigned,np.load(ROOT/control['cache']/'encoder_folds.npy'));publish(folder/'a1_matrix_parity.json',dict(passed=True,features=42,rowsI=len(ti),rowsJ=len(vi),maximum_difference=0.,assignment_equal=True));del oldA,oldB,oldY,oldV
    # Preserve original unseen category strings for GLM OHE; booster native categories are reconstructed per schema.
    for c in CATEGORICAL:tx[c]=a[c].to_numpy();vx[c]=b[c].to_numpy()
    probe=b.iloc[:1000].copy();del a,b;gc.collect();check()
    atomic_model(folder/'data.joblib',(tx,vx,yt,yv));atomic_model(folder/'encoder.joblib',encoder);atomic_model(folder/'raw_probe.joblib',probe)
    publish(folder/'schema.json',encoder.schema);publish(folder/'integrity.json',dict(proof,key=key,validation_labels_stored=phase=='inner'));np.save(folder/'encoder_folds.npy',assigned);atomic_csv(pd.DataFrame(diag),folder/'diagnostics.csv')
    names=['data.joblib','encoder.joblib','raw_probe.joblib','schema.json','integrity.json','encoder_folds.npy','diagnostics.csv']+(['a1_matrix_parity.json'] if (folder/'a1_matrix_parity.json').exists() else [])
    publish(folder/'complete.json',dict(key=key,bytes=sum((folder/n).stat().st_size for n in names),files={n:sha256(folder/n) for n in names}))
    return tx,vx,yt,yv,folder


def check_checkpoint(folder):
    p=verify();m=read(folder/'complete.json');job=read(folder/'job.json');assert m['protocol_sha256']==sha256(PROTOCOL) and m['job_sha256']==sha256(folder/'job.json')
    for k in ['fit_id','arm','phase','seed','fold']:assert m[k]==job[k]
    assert m['parameters']==(GLM_CONFIGS[job['arm']] if job['arm'] in GLM_CONFIGS else p['booster_parameters'])
    for name,h in m['files'].items():assert sha256(folder/name)==h
    cache=ROOT/m['cache'];assert sha256(cache/'complete.json')==m['cache_sha256']
    c=read(cache/'complete.json');s=cv_splits(job['seed'])
    for role in ['training','validation']:
        pop=s[f'{job["phase"]}_{"train" if role=="training" else "valid"}_{job["fold"]}'];assert m[f'{role}_index_sha256']==c['key'][f'{role}_index_sha256']==index_hash(pop)
    for name in ['integrity.json','schema.json','encoder_folds.npy']:assert sha256(cache/name)==c['files'][name]
    proof=read(cache/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder']
    if job['phase']=='outer':assert not proof['validation_labels_stored'] and not m['validation_labels_available'] and not m.get('outer_eval_set_used',False)
    a=np.load(folder/'prediction.npy',mmap_mode='r');z=np.load(folder/'valid_margin.npy',mmap_mode='r');assert a.shape==z.shape==(m['validation_rows'],) and np.isfinite(z).all();np.testing.assert_allclose(a,probability(z),rtol=0,atol=1e-15)
    if job['arm']=='B3':
        assert m['glm_checkpoint_sha256']==sha256(ROOT/job['glm_folder']/'complete.json')
        if job['phase']=='outer':assert m['rounds']==job['rounds'] and m['complexity']['tree_count']==job['rounds']
    return m


def worker(path):
    p=verify();job=read(path);folder=Path(job['folder']);assert folder.parent==OUT/'fits' and job['seed'] in [42,2026] and job['fold'] in [1,2,3]
    assert job['protocol_sha256']==sha256(PROTOCOL);job['worker_started_unix']=time.time();stop=threading.Event()
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    thread=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);thread.start()
    def check():
        if not thread.is_alive():raise RuntimeError('Watchdog died')
        reason=memory_reason(sample())
        if reason:raise MemoryError(reason)
    try:
        with threadpool_limits(limits=2):
            if job['arm']=='bootstrap':bootstrap_worker(job,check);publish(folder/'complete.json',dict(bootstrap=True,estimator_fits=0));return
            tx,vx,yt,yv,cache=phase_cache(job,check);inner=job['phase']=='inner';assert (yv is not None)==inner
            base=dict(fit_id=job['fit_id'],arm=job['arm'],phase=job['phase'],seed=job['seed'],fold=job['fold'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(path),
                cache=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),training_rows=len(tx),validation_rows=len(vx),validation_labels_available=inner,
                training_index_sha256=read(cache/'complete.json')['key']['training_index_sha256'],validation_index_sha256=read(cache/'complete.json')['key']['validation_index_sha256'],outer_eval_set_used=False)
            if job['arm'] in ['B1','B2']:
                arm=job['arm'];columns=ORIGINAL if arm=='B1' else FEATURES;design=Design(arm).fit(tx[columns]);a=design.transform(tx[columns]);check();b=design.transform(vx[columns]);check()
                publish(folder/'matrix_probe.json',dict(training=matrix_info(a),validation=matrix_info(b),resources=sample()));publish(folder/'preprocessing.json',design.metadata())
                publish(folder/'estimator_fit_started.json',dict(time_unix=time.time(),arm=arm));model,fit=fit_glm(a,yt,GLM_CONFIGS[arm]);check()
                za=model.decision_function(a);zv=model.decision_function(b);pred=probability(zv);np.testing.assert_allclose(pred,model.predict_proba(b)[:,1],atol=1e-15,rtol=0)
                np.save(folder/'train_margin.npy',za);np.save(folder/'valid_margin.npy',zv);np.save(folder/'prediction.npy',pred)
                atomic_model(folder/'glm.joblib',(design,model));loaded_design,loaded=joblib.load(folder/'glm.joblib');probe=loaded.decision_function(loaded_design.transform(vx[columns].iloc[:1000]));parity=float(np.max(np.abs(probe-zv[:len(probe)])));assert parity<=1e-12
                coefficients=coefficient_diagnostics(model,design,a);publish(folder/'coefficients.json',coefficients)
                if arm=='B2':np.save(folder/'te_logit_correlation.npy',np.corrcoef(te_logit(tx[FEATURE_NAMES]).T))
                diagnostic=dict(train_logits_kind='in_sample, not OOF',training=distribution(za,yt),validation=distribution(zv,yv),train_auc=metrics(yt,probability(za))['roc_auc'],
                    mean_logit_shift=float(zv.mean()-za.mean()),std_ratio=float(zv.std()/za.std()) if za.std()>0 else None,**fit)
                if inner:diagnostic.update(**metrics(yv,pred),train_validation_gap=diagnostic['train_auc']-metrics(yv,pred)['roc_auc'])
                publish(folder/'glm_diagnostics.json',diagnostic);base.update(fit);base.update(parameters=GLM_CONFIGS[arm],train_auc=diagnostic['train_auc'],reload_margin_max_error=parity)
                if inner:base.update(**metrics(yv,pred))
            else:
                glmfolder=ROOT/job['glm_folder'];gm=check_checkpoint(glmfolder);assert gm['arm']=='B2' and gm['converged']
                for k in ['phase','seed','fold','cache_sha256','training_index_sha256','validation_index_sha256']:assert gm[k]==base[k]
                za=np.load(glmfolder/'train_margin.npy');zv=np.load(glmfolder/'valid_margin.npy');assert len(za)==len(tx) and len(zv)==len(vx)
                schema=read(cache/'schema.json');a,b=native_frame(tx,schema),native_frame(vx,schema);params=dict(p['booster_parameters']);history={};state={'stop_at':None}
                def guard(env):
                    if env.iteration%25==0:check()
                guard.order=5;guard.before_iteration=True;callbacks=[guard]
                if inner:
                    early=lgb.early_stopping(200,first_metric_only=True,verbose=False)
                    def tracked(env):
                        try:early(env)
                        except lgb.callback.EarlyStopException:state['stop_at']=env.iteration+1;raise
                    tracked.order=early.order;tracked.before_iteration=early.before_iteration;callbacks +=[lgb.record_evaluation(history),tracked]
                else:params['n_estimators']=job['rounds']
                model=lgb.LGBMClassifier(**params);check();publish(folder/'estimator_fit_started.json',dict(time_unix=time.time(),arm='B3'));tick=time.perf_counter()
                kwargs=dict(init_score=za,categorical_feature=list(schema['categories']),callbacks=callbacks)
                if inner:kwargs.update(eval_X=b,eval_y=yv,eval_init_score=[zv],eval_metric='auc')
                model.fit(a,yt,**kwargs);seconds=time.perf_counter()-tick;check();rounds=int(model.best_iteration_) if inner else job['rounds']
                correction=model.booster_.predict(b,num_threads=2);raw=model.booster_.predict(b,raw_score=True,num_threads=2);np.testing.assert_allclose(correction,probability(raw),atol=1e-15,rtol=0)
                final,pred=reconstruct(zv,raw);np.save(folder/'valid_margin.npy',final);np.save(folder/'prediction.npy',pred);np.save(folder/'correction_margin.npy',raw)
                train_raw=model.booster_.predict(a,raw_score=True,num_threads=2);train_margin,train_pred=reconstruct(za,train_raw);diagnostic=dict(training=correction_diagnostics(za,train_raw,yt),validation=correction_diagnostics(zv,raw,yv),native_eval_matches_explicit=None)
                info=inspect_model(model);assert info['actual_depth_max']<=2 and info['actual_leaves_max']<=4
                base.update(parameters=p['booster_parameters'],rounds=rounds,fit_seconds=seconds,train_auc=metrics(yt,train_pred)['roc_auc'],complexity=info,glm_checkpoint_sha256=sha256(glmfolder/'complete.json'))
                if inner:
                    curve=next(iter(history.values()))['auc'];native=float(next(iter(model.best_score_.values()))['auc']);scores=metrics(yv,pred);assert abs(native-scores['roc_auc'])<=1e-12
                    publish(folder/'curve.json',curve);conv=convergence(rounds,len(curve),6000,state['stop_at']);base.update(**conv,converged=conv['early_stopping_triggered'] and not conv['cap_limited'],**scores);diagnostic['native_eval_matches_explicit']=True;diagnostic['native_auc_error']=abs(native-scores['roc_auc'])
                else:assert info['tree_count']==rounds;base['converged']=True
                model.booster_.save_model(str(folder/'booster.txt'));loaded=lgb.Booster(model_file=str(folder/'booster.txt'));design,glm=joblib.load(glmfolder/'glm.joblib')
                rawprobe=joblib.load(cache/'raw_probe.joblib');encoder=joblib.load(cache/'encoder.joblib');fresh=encoder.transform(rawprobe)
                for c in CATEGORICAL:fresh[c]=rawprobe[c].to_numpy()
                zfresh=glm.decision_function(design.transform(fresh));q=zfresh+loaded.predict(native_frame(fresh,schema),raw_score=True,num_threads=2)
                error=float(np.max(np.abs(q-final[:len(q)])));assert error<=1e-12;base['reload_margin_max_error']=error
                publish(folder/'correction_diagnostics.json',diagnostic);publish(folder/'feature_importance.json',dict(zip(loaded.feature_name(),loaded.feature_importance(importance_type='gain').tolist())))
            check();base['cpu_pools']=threadpool_info();names=['prediction.npy','valid_margin.npy']+(['train_margin.npy','glm.joblib','preprocessing.json','coefficients.json','glm_diagnostics.json','matrix_probe.json'] if job['arm'] in ['B1','B2'] else ['booster.txt','correction_margin.npy','correction_diagnostics.json','feature_importance.json']+(['curve.json'] if inner else []))
            if (folder/'te_logit_correlation.npy').exists():names.append('te_logit_correlation.npy')
            base['files']={name:sha256(folder/name) for name in names};publish(folder/'complete.json',base);print('Completed',job['fit_id'],flush=True)
    except BaseException as exc:publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();thread.join(timeout=5)


def save_ledger(rows):
    publish(OUT/'fit_ledger.json',rows);atomic_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=['fit_id','arm','phase','status']),OUT/'fit_ledger.csv')


def ledger():
    rows=read(OUT/'fit_ledger.json');changed=False
    for r in rows:
        folder=ROOT/r['folder']
        if (folder/'complete.json').exists():
            check_checkpoint(folder)
            if r['status']=='complete':assert r['metadata_sha256']==sha256(folder/'complete.json')
            else:r.update(status='complete',metadata_sha256=sha256(folder/'complete.json'));changed=True
        elif r['status']=='started':r['status']='interrupted';changed=True
        actual=(folder/'estimator_fit_started.json').exists()
        if r.get('estimator_started')!=actual:r['estimator_started']=actual;changed=True
        if r.get('wall_seconds') is None:
            if (folder/'supervisor_result.json').exists():r['wall_seconds']=read(folder/'supervisor_result.json')['wall_seconds']
            else:
                samples=telemetry_records(folder/'supervisor_resources.jsonl');r['budget_charge_seconds']=max([s['elapsed_seconds'] for s in samples],default=read(folder/'job.json')['remaining_seconds'])+7
            changed=True
    assert len({r['fit_id'] for r in rows if r['status']=='complete'})==sum(r['status']=='complete' for r in rows)
    if changed:save_ledger(rows)
    return rows


def consumed(rows):
    analyses=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else [];changed=False
    for r in analyses:
        if r.get('wall_seconds') is None:
            folder=ROOT/r['folder'];samples=telemetry_records(folder/'supervisor_resources.jsonl')
            r['budget_charge_seconds']=read(folder/'supervisor_result.json')['wall_seconds'] if (folder/'supervisor_result.json').exists() else max([s['elapsed_seconds'] for s in samples],default=read(folder/'job.json')['remaining_seconds'])+7;r['status']='interrupted';changed=True
    if changed:publish(OUT/'analysis_ledger.json',analyses)
    return sum(r.get('budget_charge_seconds',r.get('wall_seconds') or 0) for r in rows+analyses)


def block(reason,status='code_ready_training_pending',**extra):
    publish(OUT/'run_state.json',dict(status=status,reason=reason,code_complete=True,experiment_complete=False,**extra))


def execute(spec):
    verify();rows=ledger();completed=[r for r in rows if r['fit_id']==spec['fit_id'] and r['status']=='complete']
    if completed:return check_checkpoint(ROOT/completed[0]['folder']),ROOT/completed[0]['folder']
    reason=memory_reason(sample(),True);remaining=BUDGET-consumed(rows);publish(OUT/f'pre_fit_probe_{spec["fit_id"]}.json',dict(resources=sample(),reason=reason))
    if reason or remaining<=0:block(reason or '3h active worker budget exhausted',execution_status='resource_blocked' if reason else 'budget_blocked');return None,None
    if sum(r.get('estimator_started',False) for r in rows)>=FIT_CAP:block('Registered25 estimator attempts exhausted',execution_status='fit_budget_exhausted');return None,None
    n=1+sum(r['fit_id']==spec['fit_id'] for r in rows);folder=OUT/'fits'/f'{spec["fit_id"]}_attempt{n}';folder.mkdir(parents=True,exist_ok=False)
    job=dict(spec,folder=str(folder),protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining)
    publish(folder/'job.json',job);rows.append(dict(spec,folder=str(folder.relative_to(ROOT)),status='started',estimator_started=False));save_ledger(rows)
    result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining)
    rows[-1].update(wall_seconds=result['wall_seconds'],estimator_started=(folder/'estimator_fit_started.json').exists())
    if result['reason'] or result['exit_code']:
        error=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else read(folder/'worker_error.json') if (folder/'worker_error.json').exists() else result
        rows[-1].update(status='interrupted',error=error);save_ledger(rows)
        resource=any(word in json.dumps(error) for word in ['RAM','RSS','resource_blocked','MemoryError','allocate'])
        block(str(error),status='code_ready_training_pending' if resource else 'runtime_blocked',execution_status='resource_blocked' if resource else 'runtime_blocked');return None,None
    meta=check_checkpoint(folder);rows[-1].update(status='complete',metadata_sha256=sha256(folder/'complete.json'));save_ledger(rows)
    publish(OUT/'run_state.json',dict(status='running',last_fit=spec['fit_id'],code_complete=True,experiment_complete=False));print('Completed',spec['fit_id'],'converged',meta['converged'],flush=True);return meta,folder


def stage_id(arm,seed,fold,phase):return f'{arm}_seed{seed}_fold{fold}_{phase}'


def glm_stage(arm,seed,fold,phase):
    return execute(dict(fit_id=stage_id(arm,seed,fold,phase),arm=arm,seed=seed,fold=fold,phase=phase))


def booster_stage(seed,fold,phase,glmfolder,rounds=None):
    spec=dict(fit_id=stage_id('B3',seed,fold,phase),arm='B3',seed=seed,fold=fold,phase=phase,glm_folder=str(glmfolder.relative_to(ROOT)))
    if rounds is not None:spec['rounds']=rounds
    return execute(spec)


def screening():
    control=read(OUT/'baseline_verification.json');rows=[dict(arm='B0',roc_auc=control['roc_auc'],average_precision=control['average_precision'],rounds=control['best_iteration'],converged=True,train_auc=control['training_auc'],evidence='Matched saved A1 control')]
    for arm in ['B1','B2']:
        m,folder=glm_stage(arm,42,1,'inner')
        if m is None:atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv');return False
        rows.append(dict(arm=arm,roc_auc=m['roc_auc'],average_precision=m['average_precision'],rounds=None,converged=m['converged'],train_auc=m['train_auc'],fit_seconds=m['fit_seconds'],evidence=str(folder.relative_to(ROOT))))
        for r in rows:r['delta_auc_vs_A1']=r['roc_auc']-control['roc_auc']
        atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv')
        if arm=='B2':
            glmfolder=folder
            if not m['converged']:block('B2 GLM did not converge at frozen max_iter1000; no B3 fit or configuration rescue',status='convergence_inconclusive',training_status='GLM_convergence_inconclusive');return False
    m,folder=booster_stage(42,1,'inner',glmfolder)
    if m is None:return False
    rows.append(dict(arm='B3',roc_auc=m['roc_auc'],average_precision=m['average_precision'],rounds=m['rounds'],converged=m['converged'],train_auc=m['train_auc'],fit_seconds=m['fit_seconds'],evidence=str(folder.relative_to(ROOT))))
    reference=np.load(ROOT/control['folder']/'prediction.npy');final=np.load(folder/'valid_margin.npy');r18=blend(reference,final);yv=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud']).is_fraud.to_numpy()[cv_splits(42)['inner_valid_1']]
    np.save(OUT/'screening_R18_prediction.npy',r18);rows.append(dict(arm='R18',**metrics(yv,r18),rounds=None,converged=m['converged'],train_auc=None,evidence='Predefined logit50/50; zero additional fits'))
    for r in rows:r['delta_auc_vs_A1']=r['roc_auc']-control['roc_auc']
    atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv');promoted=m['converged'] and any(r['delta_auc_vs_A1']>0 for r in rows if r['arm'] in ['B3','R18'])
    publish(OUT/'screening_decision.json',dict(promoted=bool(promoted),B3_delta=rows[-2]['delta_auc_vs_A1'],R18_delta=rows[-1]['delta_auc_vs_A1'],converged=m['converged'],protocol_sha256=sha256(PROTOCOL),table_sha256=sha256(OUT/'screening_results.csv')))
    status='screening_passed' if promoted else 'screening_not_promising' if m['converged'] else 'cap_hit_inconclusive'
    publish(OUT/'run_state.json',dict(status=status,full_cv_executed=False,experiment_complete=status=='screening_not_promising',code_complete=True));return bool(promoted)


def full_cv():
    for seed in [42,2026]:
        for fold in [1,2,3]:
            gm,gfolder=glm_stage('B2',seed,fold,'inner')
            if gm is None:return False
            if not gm['converged']:block(f'B2 inner seed{seed}/fold{fold} nonconverged',status='convergence_inconclusive');return False
            im,ifolder=booster_stage(seed,fold,'inner',gfolder)
            if im is None:return False
            if not im['converged']:block(f'B3 inner seed{seed}/fold{fold} cap-limited',status='cap_hit_inconclusive');return False
            gm,gfolder=glm_stage('B2',seed,fold,'outer')
            if gm is None:return False
            if not gm['converged']:block(f'B2 outer seed{seed}/fold{fold} nonconverged',status='convergence_inconclusive');return False
            om,ofolder=booster_stage(seed,fold,'outer',gfolder,im['rounds'])
            if om is None:return False
    return True


def gate(delta,valid=True):
    a=np.asarray(delta);return bool(valid and len(a)==3 and a.mean()>=.0005 and (a>0).sum()>=2 and a.min()>=-.001)


def collect():
    verify();rows=ledger();truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);folds=[];summaries=[];paired=[];gates=[];vectors={};glmrows=[];correctionrows=[];importance=[]
    for seed in [42,2026]:
        frame,_=cv_validate_a1(seed,truth);vectors[('B0',seed)]=frame
        for f in [1,2,3]:
            a=frame[frame.fold==f];folds.append(dict(arm='B0',seed=seed,fold=f,**metrics(a.y_true,a.prediction),evidence='Saved A1E10'))
    for r in rows:
        if r['status']!='complete':continue
        folder=ROOT/r['folder'];m=check_checkpoint(folder);v=cv_splits(r['seed'])[f'{r["phase"]}_valid_{r["fold"]}'];y=truth.is_fraud.to_numpy()[v];pred=np.load(folder/'prediction.npy');scores=metrics(y,pred)
        if r['arm'] in ['B1','B2']:
            d=read(folder/'glm_diagnostics.json');glmrows.append(dict(fit_id=r['fit_id'],arm=r['arm'],seed=r['seed'],fold=r['fold'],phase=r['phase'],converged=m['converged'],n_iter=m['n_iter'],train_auc=m['train_auc'],**scores,train_validation_gap=m['train_auc']-scores['roc_auc'],train_logit_mean=d['training']['mean'],valid_logit_mean=d['validation']['mean'],train_logit_std=d['training']['std'],valid_logit_std=d['validation']['std'],mean_logit_shift=d['mean_logit_shift'],fit_seconds=m['fit_seconds'],details=str((folder/'glm_diagnostics.json').relative_to(ROOT))))
        else:
            d=read(folder/'correction_diagnostics.json');z=np.load(ROOT/r['glm_folder']/'valid_margin.npy');raw=np.load(folder/'correction_margin.npy');cd=correction_diagnostics(z,raw,y)
            correctionrows.append(dict(fit_id=r['fit_id'],seed=r['seed'],fold=r['fold'],phase=r['phase'],correction_only_auc=cd['correction_only_auc'],glm_auc=cd['glm_auc'],final_margin_auc=cd['final_margin_auc'],correction_mean=cd['correction']['mean'],correction_std=cd['correction']['std'],pearson_glm_correction=cd['pearson_glm_correction'],spearman_glm_correction=cd['spearman_glm_correction'],rounds=m['rounds'],converged=m['converged'],train_auc=m['train_auc'],roc_auc=scores['roc_auc'],train_validation_gap=m['train_auc']-scores['roc_auc']))
            for feature,gain in read(folder/'feature_importance.json').items():importance.append(dict(fit_id=r['fit_id'],seed=r['seed'],fold=r['fold'],phase=r['phase'],feature=feature,gain=gain))
        if r['phase']=='outer':folds.append(dict(arm=r['arm'],seed=r['seed'],fold=r['fold'],**scores,train_auc=m['train_auc'],train_validation_gap=m['train_auc']-scores['roc_auc'],converged=m['converged'],evidence=str(folder.relative_to(ROOT))))
    for seed in [42,2026]:
        for arm in ['B2','B3']:
            part=[r for r in folds if r['arm']==arm and r['seed']==seed]
            if len(part)!=3:continue
            frame=pd.DataFrame(dict(row_index=np.arange(len(truth)),id=truth.id,y_true=truth.is_fraud,fold=np.zeros(len(truth),int),prediction=np.full(len(truth),np.nan),split_seed=seed,arm=arm));seen=np.zeros(len(truth),np.uint8)
            for r in part:
                v=cv_splits(seed)[f'outer_valid_{r["fold"]}'];frame.loc[v,'prediction']=np.load(ROOT/r['evidence']/'prediction.npy');frame.loc[v,'fold']=r['fold'];seen[v]+=1
            assert (seen==1).all();frame=align_oof(frame,truth,cv_splits(seed),seed);dest=OUT/f'oof_{arm}_seed{seed}.csv'
            if dest.exists():np.testing.assert_allclose(align_oof(pd.read_csv(dest),truth,cv_splits(seed),seed).prediction,frame.prediction,atol=2e-16,rtol=0)
            else:atomic_csv(frame,dest)
            vectors[(arm,seed)]=frame
        if ('B3',seed) in vectors:
            frame=vectors[('B3',seed)].copy();z=np.empty(len(truth))
            for f in [1,2,3]:
                row=next(r for r in rows if r['arm']=='B3' and r['phase']=='outer' and r['seed']==seed and r['fold']==f and r['status']=='complete');v=cv_splits(seed)[f'outer_valid_{f}'];z[v]=np.load(ROOT/row['folder']/'valid_margin.npy')
            frame['prediction']=blend(vectors[('B0',seed)].prediction.to_numpy(),z);frame['arm']='R18';align_oof(frame,truth,cv_splits(seed),seed);dest=OUT/f'oof_R18_seed{seed}.csv'
            if dest.exists():np.testing.assert_allclose(pd.read_csv(dest).prediction,frame.prediction,atol=2e-16,rtol=0)
            else:atomic_csv(frame,dest)
            vectors[('R18',seed)]=frame
            for f in [1,2,3]:
                a=frame[frame.fold==f];folds.append(dict(arm='R18',seed=seed,fold=f,**metrics(a.y_true,a.prediction),converged=True,evidence='Fixed logit50/50'))
    for (arm,seed),frame in vectors.items():
        parts=[r for r in folds if r['arm']==arm and r['seed']==seed];summaries.append(dict(arm=arm,seed=seed,mean_fold_auc=float(np.mean([r['roc_auc'] for r in parts])),mean_ap=float(np.mean([r['average_precision'] for r in parts])),pooled_oof_auc=metrics(frame.y_true,frame.prediction)['roc_auc'],rows=len(frame)))
        if arm=='B0':continue
        deltas=[]
        for r in parts:
            base=next(a for a in folds if a['arm']=='B0' and a['seed']==seed and a['fold']==r['fold']);d=r['roc_auc']-base['roc_auc'];deltas.append(d);paired.append(dict(arm=arm,seed=seed,fold=r['fold'],delta_auc=d,delta_ap=r['average_precision']-base['average_precision']))
        valid=all(m['converged'] for m in [check_checkpoint(ROOT/r['folder']) for r in rows if r['status']=='complete' and r['arm'] in ['B2','B3'] and r['seed']==seed])
        gates.append(dict(arm=arm,seed=seed,mean_delta_auc=float(np.mean(deltas)),positive_folds=int((np.asarray(deltas)>0).sum()),worst_delta_auc=float(min(deltas)),gate_passed=gate(deltas,valid)))
    for name,data,columns in [('glm_diagnostics',glmrows,['arm','phase','roc_auc','converged']),('correction_diagnostics',correctionrows,['phase','final_margin_auc','converged']),('feature_importance',importance,['feature','gain'])]:atomic_csv(pd.DataFrame(data) if data else pd.DataFrame(columns=columns),OUT/f'{name}.csv')
    has_cv=any(r['arm']!='B0' for r in folds)
    if has_cv:
        for name,data in [('fold_results',folds),('cv_summary',summaries),('paired_deltas',paired),('selection_gate',gates)]:
            atomic_csv(pd.DataFrame(data) if data else pd.DataFrame(columns=['arm','seed','delta_auc']),OUT/f'{name}.csv')
    state=read(OUT/'run_state.json');screen=read(OUT/'screening_decision.json') if (OUT/'screening_decision.json').exists() else None;full_done=bool(screen and screen['promoted']) and all((a,s) in vectors for a in ['B2','B3','R18'] for s in [42,2026])
    selected=[];winner=None
    if full_done:
        selected=[a for a in ['B3','R18'] if len([g for g in gates if g['arm']==a and g['gate_passed']])==2]
        if selected:
            minima={a:min(g['mean_delta_auc'] for g in gates if g['arm']==a) for a in selected};best=max(minima.values());winner=next(a for a in ['B3','R18'] if a in minima and best-minima[a]<=1e-4)
        uncertainty=all((OUT/f'bootstrap_seed{s}/complete.json').exists() for s in [42,2026]);decision='glm_boost_candidate_found' if winner=='B3' else 'ensemble_candidate_found' if winner=='R18' else 'full_cv_no_material_gain'
        state.update(status=decision if uncertainty else 'code_ready_training_pending',scientific_decision=decision,experiment_complete=uncertainty,full_cv_executed=True,training_complete=True)
    details=[];wall=consumed(rows);analyses=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else []
    for r in rows+analyses:
        samples=telemetry_records(ROOT/r['folder']/'supervisor_resources.jsonl');details.append(dict(fit_id=r.get('fit_id','bootstrap'),arm=r.get('arm','bootstrap'),phase=r.get('phase'),status=r['status'],wall_seconds=r.get('wall_seconds'),peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples],default=None)))
    resources=dict(stages=details,active_worker_seconds=wall,peak_combined_rss_bytes=max([r['peak_combined_rss_bytes'] for r in details if r['peak_combined_rss_bytes'] is not None],default=None),minimum_available_ram_bytes=min([r['minimum_available_ram_bytes'] for r in details if r['minimum_available_ram_bytes'] is not None],default=None),threads=2,sequential=True)
    result=dict(state=state,protocol_sha256=sha256(PROTOCOL),screening=screen,full_cv_complete=full_done,cv_summary=summaries,selection_gate=gates,eligible_candidates=selected,selected_candidate=winner,physical_estimator_attempts=sum(r['estimator_started'] for r in rows),successful_estimator_fits=sum(r['status']=='complete' for r in rows),resource_usage=resources,
        incumbent='A1 unchanged',public_auc=None,limitations='GLM fit logits in-sample on permitted I/T; validation J/V held-out. Development screening/CV reuse, correlated repeated seeds. Bootstrap conditional on fixed selected predictions; not selection-bias correction.')
    publish(OUT/'run_state.json',state);publish(OUT/'resource_usage.json',resources);publish(OUT/'experiment_summary.json',result);return result


def bootstrap_worker(job,check):
    from src.catboost_digit_te import weighted_rank_auc
    seed=job['seed'];truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);frames={}
    for arm in ['B0','B3','R18']:
        path=ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv' if arm=='B0' else OUT/f'oof_{arm}_seed{seed}.csv';assert sha256(path)==job['input_hashes'][arm];frames[arm]=align_oof(pd.read_csv(path),truth,cv_splits(seed),seed)
    scopes=[]
    for f in [1,2,3]:
        check();mask=frames['B0'].fold.to_numpy()==f;y=truth.is_fraud.to_numpy()[mask];codes={}
        for arm,frame in frames.items():unique,code=np.unique(frame.prediction.to_numpy()[mask],return_inverse=True);codes[arm]=(code,len(unique))
        scopes.append((np.flatnonzero(y==1),np.flatnonzero(y==0),codes))
    dest=OUT/f'bootstrap_seed{seed}';dest.mkdir(exist_ok=True);cp=dest/'checkpoint.joblib';identity=dict(inputs=job['input_hashes'],protocol_sha256=sha256(PROTOCOL),seed=seed,replicates=1000);rng=np.random.default_rng(110731);values={a:[] for a in ['B3','R18']}
    if cp.exists():saved=joblib.load(cp);assert saved['identity']==identity;values=saved['values'];rng.bit_generator.state=saved['rng']
    for rep in range(len(values['B3']),1000):
        check();scores={a:[] for a in frames}
        for pos,neg,codes in scopes:
            pw=np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos));nw=np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg))
            for a,(code,n) in codes.items():scores[a].append(weighted_rank_auc(code,pos,neg,pw,nw,n))
        for arm in values:values[arm].append(float(np.mean(np.asarray(scores[arm])-scores['B0'])))
        if (rep+1)%50==0:atomic_model(cp,dict(identity=identity,values=values,rng=rng.bit_generator.state));print('Bootstrap',seed,rep+1,flush=True)
    rows=[dict(arm=a,seed=seed,comparison=f'{a}-B0',replicates=1000,bootstrap_mean=float(np.mean(v)),ci_lower=float(np.quantile(v,.025)),ci_upper=float(np.quantile(v,.975)),selection_bias_corrected=False) for a,v in values.items()]
    atomic_csv(pd.DataFrame(rows),dest/'intervals.csv');publish(dest/'complete.json',dict(identity=identity,files={n:sha256(dest/n) for n in ['checkpoint.joblib','intervals.csv']}))


def bootstrap():
    for seed in [42,2026]:
        if not all((OUT/f'oof_{a}_seed{seed}.csv').exists() for a in ['B3','R18']):continue
        inputs={a:sha256(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv' if a=='B0' else OUT/f'oof_{a}_seed{seed}.csv') for a in ['B0','B3','R18']};dest=OUT/f'bootstrap_seed{seed}'
        if (dest/'complete.json').exists():
            c=read(dest/'complete.json');assert c['identity']['inputs']==inputs
            for n,h in c['files'].items():assert sha256(dest/n)==h
            continue
        reason=memory_reason(sample(),True);remaining=BUDGET-consumed(ledger())
        if reason or remaining<=0:block(reason or 'Active runtime exhausted',execution_status='bootstrap_pending');return False
        analyses=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else [];folder=OUT/'fits'/f'bootstrap_seed{seed}_attempt{1+sum(r["seed"]==seed for r in analyses)}';folder.mkdir(parents=True)
        job=dict(folder=str(folder),arm='bootstrap',seed=seed,fold=1,phase='analysis',input_hashes=inputs,protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining);publish(folder/'job.json',job)
        analyses.append(dict(seed=seed,folder=str(folder.relative_to(ROOT)),status='started',wall_seconds=None));publish(OUT/'analysis_ledger.json',analyses)
        result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining)
        analyses[-1].update(status='complete' if not result['reason'] and result['exit_code']==0 else 'interrupted',wall_seconds=result['wall_seconds']);publish(OUT/'analysis_ledger.json',analyses)
        if result['reason'] or result['exit_code']:block(str(result),execution_status='bootstrap_pending');return False
    rows=[]
    for seed in [42,2026]:
        path=OUT/f'bootstrap_seed{seed}/intervals.csv'
        if path.exists():rows+=pd.read_csv(path).to_dict('records')
    if rows:atomic_csv(pd.DataFrame(rows),OUT/'bootstrap_intervals.csv')
    return True


def report():
    from src.glm_initialized_reporting import generate
    result=collect();generate(OUT,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','run','report']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--worker',type=Path,help=argparse.SUPPRESS);args=parser.parse_args()
    if args.worker:worker(args.worker);return
    with Lock():
        if args.report:verify();report();return
        if not preflight():
            from src.glm_initialized_reporting import generate
            generate(OUT,dict(state=read(OUT/'run_state.json'),protocol_sha256=None,full_cv_complete=False,eligible_candidates=[],successful_estimator_fits=0,physical_estimator_attempts=0,resource_usage=dict(probe=sample()),limitations='Preflight synthetic tests pending resource recovery; no model metrics or pass claims.'));return
        if args.preflight:report();return
        try:
            if screening():full_cv()
            collect();bootstrap()
        except BaseException as exc:block(repr(exc),status='runtime_blocked',traceback=traceback.format_exc());raise
        finally:report()


if __name__=='__main__':main()
