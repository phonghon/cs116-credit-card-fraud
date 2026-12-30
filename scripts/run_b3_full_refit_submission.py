"""M18.5 training-only round calibration, complete local B3 bundle and self-generated submissions."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[n]='2'
import sys,json,argparse,time,threading,traceback,gc,shutil,tempfile,importlib.metadata as metadata
from pathlib import Path
from datetime import datetime,timezone
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,psutil,joblib,lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits,threadpool_info
from src.common import ROOT,sha256,load_config
from src.glm_initialized_lightgbm import FEATURES,GLM_CONFIGS,Design,fit_glm,probability,distribution,matrix_info
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL,prepare,native_frame
from src.digit_key_target_encoder import FEATURE_NAMES,index_hash
from src.shallow_training import convergence,inspect_model
from src.public_methods_math import metrics
from src.b3_full_inference import B3Bundle,select_rounds,fixed_r18,validate_submission,prediction_stats
from scripts.run_tabm_pilot import supervise_pilot
from scripts.run_classical_ml_benchmark import atomic_model,atomic_csv,worker_watchdog,telemetry_records
from scripts.catboost_process_tree_watchdog import safe_publish_json

OUT=ROOT/'results/evaluations/milestone18_5_b3_full_refit';PROTOCOL=OUT/'frozen_protocol.json';E18=ROOT/'results/evaluations/experiment18_glm_initialized_lightgbm';SUB=ROOT/'results/submissions'
START=3*1024**3;MIN=2*1024**3;RSS=3*1024**3;BUDGET=10800;_VERIFIED={}


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def publish(p,v):safe_publish_json(p,v)
def now():return datetime.now(timezone.utc).isoformat()
def sample():
    m=psutil.Process().memory_info();return dict(time_unix=time.time(),rss_bytes=m.rss,private_bytes=getattr(m,'private',0),available_ram_bytes=psutil.virtual_memory().available)
def reason(s,start=False):
    if s['available_ram_bytes']<(START if start else MIN):return 'Available RAM <3GiB start target' if start else 'Available RAM <2GiB hard guard'
    if s['rss_bytes']>RSS:return 'RSS >3GiB hard guard'
    return None


class Lock:
    def __enter__(self):
        import msvcrt
        OUT.mkdir(parents=True,exist_ok=True);self.f=(OUT/'runner.lock').open('a+b');self.f.seek(0,2)
        if not self.f.tell():self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:self.f.close();raise RuntimeError('M18.5 runner/report already running')
        return self
    def __exit__(self,*args):
        import msvcrt
        self.f.seek(0);msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1);self.f.close()


def verified_hash(path,expected):
    """Hash once per invocation, rehash if size/mtime changes; no historical files are written."""
    path=Path(path);s=path.stat();signature=(s.st_size,s.st_mtime_ns,expected)
    if _VERIFIED.get(str(path))!=signature:
        assert sha256(path)==expected,str(path);after=path.stat();assert (after.st_size,after.st_mtime_ns)==signature[:2]
        _VERIFIED[str(path)]=signature


def verify():
    load_config();p=read(PROTOCOL);verified_hash(PROTOCOL,read(OUT/'protocol_manifest.json')['sha256'])
    assert p['glm']==GLM_CONFIGS['B2'] and p['features']==FEATURES and p['booster']==read(E18/'frozen_protocol.json')['booster_parameters']
    assert p['calibration']==dict(folds=5,shuffle=True,seed=731,cap=6000,patience=200,selection='Integer median of all five; no scaling',independent_evaluation=False)
    assert p['resources']==dict(threads=2,sequential=True,start_available_bytes=START,minimum_available_bytes=MIN,maximum_combined_rss_bytes=RSS,active_worker_seconds=BUDGET)
    assert p['R18']['A1_provenance']==read(OUT/'a1_provenance.json')
    for name,h in {**p['sources'],**p['inputs']}.items():verified_hash(ROOT/name,h)
    for name,v in p['versions'].items():assert metadata.version(name)==v
    assert read(OUT/'test_results.json')['passed'];return p


def audit_a1():
    """Verify only locally trained E11 artifacts; absence never blocks B3."""
    folder=ROOT/'results/models/s2_digit_te_final';e11=ROOT/'results/evaluations/experiment11';paths=[]
    try:
        config=read(ROOT/'configs/experiment11_final_digit_te.json');manifest=read(e11/'artifact_manifest.json');trained=read(e11/'final_training_config.json');metric=read(e11/'final_training_metrics.json');meta=read(folder/'encoder_metadata.json');validation=read(e11/'submission_validation.json')
        assert config['features']==FEATURES and trained['training_rows']==699960 and trained['features']==FEATURES and meta['feature_order']==FEATURES
        assert metric['model_sha256']==sha256(folder/'model.joblib') and metric['schema_sha256']==sha256(folder/'schema.json') and meta['encoder_sha256']==sha256(folder/'encoder.joblib')
        assert trained['protocol_sha256']==metric['protocol_sha256']==meta['protocol_sha256']==sha256(ROOT/'configs/experiment11_final_digit_te.json')
        assert meta['encoder_source_sha256']==sha256(ROOT/'src/digit_key_target_encoder.py') and meta['n_labelled_rows']==699960 and meta['smoothing']==20
        assert read(folder/'schema.json')['features']==FEATURES and validation['valid'] and validation['rows']==299984
        assert sha256(ROOT/'results/submissions/submission_s2_digit_te.csv')==validation['sha256']
        used=read(e11/'experiment_config.json');assert used['protocol_sha256']==sha256(ROOT/'configs/experiment11_final_digit_te.json')
        for name,h in used['raw_sha256'].items():assert sha256(ROOT/f'data/raw/{name}.csv')==h
        # Historical manifest binds saved local model, encoder, config and original submission.
        for path in [folder/'model.joblib',folder/'encoder.joblib',folder/'schema.json',folder/'encoder_metadata.json',e11/'experiment_config.json',ROOT/'configs/experiment11_final_digit_te.json',ROOT/'results/submissions/submission_s2_digit_te.csv']:
            expected=next(h for n,h in manifest.items() if (ROOT/n).resolve()==path.resolve());assert sha256(path)==expected;paths.append(str(path.relative_to(ROOT)))
        # Dataset bytes were independently verified by E18 and remain the same competition files.
        base=read(E18/'frozen_protocol.json');assert sha256(ROOT/'data/raw/train.csv')==base['inputs']['data/raw/train.csv']
        return dict(eligible=True,self_generated=True,model_dir=str(folder.relative_to(ROOT)),original_submission='results/submissions/submission_s2_digit_te.csv',
            original_submission_sha256=validation['sha256'],model_rounds=trained['parameters']['n_estimators'],method='Regenerate from saved local E11 model+encoder; compare complete vector to original self-generated CSV',files={n:sha256(ROOT/n) for n in paths})
    except Exception as exc:return dict(eligible=False,status='r18_pending_a1_provenance',reason=repr(exc),required='Verified local E11 A1 model+encoder/schema/config and original self-generated test predictions')


def preflight():
    if PROTOCOL.exists():verify();return True
    OUT.mkdir(parents=True,exist_ok=True);load_config();old=read(E18/'frozen_protocol.json');summary=read(E18/'experiment_summary.json')
    assert summary['selected_candidate']=='B3' and summary['full_cv_complete'] and summary['state']['status']=='glm_boost_candidate_found'
    assert read(E18/'test_results.json')['passed'] and read(E18/'completed_experiment_tests.json')['passed'] and read(E18/'artifact_integrity.json')['passed']
    for name,h in read(E18/'artifact_manifest.json').items():verified_hash(ROOT/name,h)
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);test=pd.read_csv(ROOT/'data/raw/test.csv',nrows=2000);ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']);template=pd.read_csv(ROOT/'data/raw/sample_submission.csv')
    assert len(truth)==699960 and truth.id.is_unique and set(truth.is_fraud)=={0,1};assert len(ids)==299984 and ids.id.is_unique and test.columns.tolist()==['id']+ORIGINAL
    assert template.columns.tolist()==['id','is_fraud'];np.testing.assert_array_equal(ids.id,template.id);assert not np.intersect1d(truth.id,ids.id).size
    assert sha256(ROOT/'data/raw/train.csv')==old['inputs']['data/raw/train.csv']
    full=pd.read_csv(ROOT/'data/raw/train.csv',usecols=ORIGINAL,nrows=1000);from src.per_value_hierarchical_te import validate_frame
    validate_frame(full);validate_frame(test[ORIGINAL]);a1=audit_a1();publish(OUT/'a1_provenance.json',a1)
    version={n:metadata.version(n) for n in ['lightgbm','numpy','pandas','scipy','scikit-learn','joblib','psutil','threadpoolctl']};assert all(version[k]==v for k,v in old['versions'].items())
    publish(OUT/'environment.json',dict(python=sys.executable,versions=version,resource=sample(),packages_installed=False))
    publish(OUT/'feature_schema.json',dict(original=ORIGINAL,TE=FEATURE_NAMES,features=FEATURES,raw_dtypes={c:str(full[c].dtype) for c in ORIGINAL},logical_features=42,train_rows=len(truth),test_rows=len(ids),test_id_sha256=index_hash(ids.id)))
    publish(OUT/'model_config.json',dict(glm=old['glm_configs']['B2'],booster=old['booster_parameters'],training_logits='in_sample on permitted training only',preprocessing='E18 raw StandardScaler/OHE/flags/logitTE/float64 CSR',early_stop=200))
    # Separate calibration namespace; equal RNG seed with TE has disjoint scopes, no validation-label reuse.
    splits={};records=[];y=truth.is_fraud.to_numpy()
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=731).split(np.zeros(len(y)),y),1):
        splits[f'train_{f}']=a;splits[f'valid_{f}']=b;records.append(dict(fold=f,train_rows=len(a),validation_rows=len(b),train_positives=int(y[a].sum()),validation_positives=int(y[b].sum()),train_sha256=index_hash(a),validation_sha256=index_hash(b),split_seed=731,TE_seed=731,namespaces='calibration outer population versus TE complement population'))
    np.savez(OUT/'calibration_splits.npz',**splits);atomic_csv(pd.DataFrame(records),OUT/'calibration_folds.csv')
    publish(OUT/'protocol_clarifications.json',dict(E18_calibration='No complete E18 round calibration protocol: use user fallback5fold731 median',TE_seed_scope='731 inside each A; B never participates; full-training CF731 separate stage',
        R18='M18.5 explicitly clips both A1/B3 probabilities1e-6 before logit; E18 used unclipped B3 final margin. Preserve/measure this documented numerical-tail difference; no weight tuning',
        round_rounding='Odd5 integral best iterations: sorted()[2], no scaling',retry='12 logical estimator fits; at most2 estimator attempts per stage on explicit resume, no same-session auto-retry/HPO; encoding-only attempts consume time'))
    if reason(sample()):
        publish(OUT/'test_results.json',dict(passed=False,tests_run=0,status='resource_pending'));state('code_ready_training_pending',reason='RAM below2GiB for synthetic preflight');return False
    import unittest
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf8') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_b3_full_refit_submission','tests.test_glm_initialized_lightgbm']))
    publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],main_model_fits=0));assert result.wasSuccessful()
    inputs=['data/raw/train.csv','data/raw/test.csv','data/raw/sample_submission.csv','results/evaluations/experiment18_glm_initialized_lightgbm/frozen_protocol.json','results/evaluations/experiment18_glm_initialized_lightgbm/experiment_summary.json','results/evaluations/experiment18_glm_initialized_lightgbm/artifact_manifest.json',str((OUT/'calibration_splits.npz').relative_to(ROOT))]
    if a1['eligible']:inputs+=list(a1['files'])
    sources=['scripts/run_b3_full_refit_submission.py','src/b3_full_inference.py','src/b3_full_reporting.py','tests/test_b3_full_refit_submission.py','src/glm_initialized_lightgbm.py','src/per_value_hierarchical_te.py','src/digit_key_target_encoder.py','src/shallow_training.py','src/common.py','src/final_digit_te_inference.py','scripts/run_tabm_pilot.py','scripts/run_classical_ml_benchmark.py','scripts/catboost_process_tree_watchdog.py']
    p=dict(milestone='18.5',created_utc=now(),E18_sha256=sha256(E18/'frozen_protocol.json'),features=FEATURES,glm=GLM_CONFIGS['B2'],booster=old['booster_parameters'],
        calibration=dict(folds=5,shuffle=True,seed=731,cap=6000,patience=200,selection='Integer median of all five; no scaling',independent_evaluation=False),
        encoder=dict(folds=5,seed=731,smoothing=20,key_rules=read(ROOT/'configs/experiment10_digit_te_protocol.json')['key_rules'],legacy_source_sha256=sha256(ROOT/'src/digit_key_target_encoder.py'),training='Complement-only CF TE',validation_and_test='Full permitted-training maps only'),
        fit_budget=dict(logical_glm=6,logical_booster=6,max_estimator_attempts_per_logical_stage=2,automatic_retry=False),
        resources=dict(threads=2,sequential=True,start_available_bytes=START,minimum_available_bytes=MIN,maximum_combined_rss_bytes=RSS,active_worker_seconds=BUDGET),
        full_training='699960rows, same in-sample GLM offsets as E18, fixed median selected rounds, no eval_set',inference=dict(chunksize=50000,rows=299984,formula='expit(glm_margin+raw_tree_correction)',parity_margin_atol=1e-12,parity_probability_atol=1e-12,in_memory_scope='first1000test rows',reloaded_pass_scope='entire299984test vector'),
        R18=dict(optional=True,formula='expit(.5logit(clip(p_A1,1e-6,1-1e-6))+.5logit(clip(p_B3,1e-6,1-1e-6)))',A1_provenance=a1,weights=[.5,.5],no_tuning=True),
        submission=dict(B3='submission_b3_glm_boost.csv',R18='submission_r18_a1_b3_logit.csv',status='generated_not_submitted',automatic_upload=False),
        versions=version,inputs={n:sha256(ROOT/n) for n in inputs},sources={n:sha256(ROOT/n) for n in sources})
    publish(PROTOCOL,p);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)));publish(OUT/'fit_ledger.json',[]);state('code_ready_training_pending',preflight_passed=True);print('Frozen M18.5',sha256(PROTOCOL),flush=True);return True


def state(status,**extra):publish(OUT/'run_state.json',dict(status=status,code_complete=True,**extra))


def population(scope):
    if scope=='full':return np.arange(699960),None
    f=int(scope[3:]);s=np.load(OUT/'calibration_splits.npz');return s[f'train_{f}'],s[f'valid_{f}']


def phase_cache(job,check):
    scope=job['scope'];ti,vi=population(scope);key=dict(protocol_sha256=sha256(PROTOCOL),scope=scope,train_sha256=index_hash(ti),valid_sha256=index_hash(vi) if vi is not None else None,features=FEATURES)
    folder=OUT/'encoding'/scope;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        c=read(folder/'complete.json');assert c['key']==key
        for n,h in c['files'].items():check();verified_hash(folder/n,h)
        return (*joblib.load(folder/'data.joblib',mmap_mode='r'),folder)
    check();raw=pd.read_csv(ROOT/'data/raw/train.csv');a=raw.iloc[ti][ORIGINAL];yt=raw.is_fraud.to_numpy(dtype=np.uint8)[ti]
    if vi is None:
        b=pd.read_csv(ROOT/'data/raw/test.csv',nrows=1000)[ORIGINAL];encode_vi=np.arange(699960,700960);yv=None
    else:b=raw.iloc[vi][ORIGINAL];encode_vi=vi;yv=raw.is_fraud.to_numpy(dtype=np.uint8)[vi]
    del raw;check();tx,vx,encoder,diag,proof,assigned=prepare(a,yt,b,ti,encode_vi,'C0',check=check,reference_indices=ti)
    for c in CATEGORICAL:tx[c]=a[c].to_numpy();vx[c]=b[c].to_numpy()
    probe=b.iloc[:1000].copy();del a,b;gc.collect();check()
    atomic_model(folder/'data.joblib',(tx,vx,yt,yv));atomic_model(folder/'encoder.joblib',encoder);atomic_model(folder/'raw_probe.joblib',probe);publish(folder/'schema.json',encoder.schema);publish(folder/'integrity.json',dict(proof,key=key,validation_labels_available_to_model=vi is not None));np.save(folder/'encoder_folds.npy',assigned);atomic_csv(pd.DataFrame(diag),folder/'diagnostics.csv')
    if scope=='full':
        # Full-training encoder assignment must exactly match original A1 full CF731 definition.
        np.testing.assert_array_equal(assigned,np.load(ROOT/'results/evaluations/experiment11/full_training_encoding_folds.npy'))
    names=['data.joblib','encoder.joblib','raw_probe.joblib','schema.json','integrity.json','encoder_folds.npy','diagnostics.csv'];publish(folder/'complete.json',dict(key=key,files={n:sha256(folder/n) for n in names}));return tx,vx,yt,yv,folder


def checkpoint(folder):
    p=verify();m=read(folder/'complete.json');j=read(folder/'job.json');assert m['protocol_sha256']==sha256(PROTOCOL) and m['job_sha256']==sha256(folder/'job.json')
    for k in ['stage_id','kind','scope']:assert m[k]==j[k]
    for n,h in m['files'].items():verified_hash(folder/n,h)
    if j['kind'] in ['glm','booster']:
        ti,vi=population(j['scope']);assert m['train_sha256']==index_hash(ti);assert m['train_rows']==len(ti)
        assert m['parameters']==(p['glm'] if j['kind']=='glm' else p['booster']);cache=ROOT/m['cache'];verified_hash(cache/'complete.json',m['cache_sha256']);c=read(cache/'complete.json')
        for n in ['integrity.json','encoder_folds.npy','schema.json']:verified_hash(cache/n,c['files'][n])
        proof=read(cache/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder']
        if j['kind']=='booster':
            verified_hash(ROOT/j['glm_folder']/'complete.json',m['glm_sha256'])
            if vi is None:assert m['selected_rounds']==j['rounds']==m['model_info']['tree_count'] and not m['eval_set_used']
        if vi is not None:
            assert m['valid_sha256']==index_hash(vi);pred=np.load(folder/'prediction.npy',mmap_mode='r');assert pred.shape==(len(vi),) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
    if j['kind']=='infer':assert m['bundle_sha256']==sha256(OUT/'model_bundle/model_bundle_manifest.json')
    if j['kind']=='a1':assert m['a1_provenance_sha256']==sha256(OUT/'a1_provenance.json')
    return m


def worker(path):
    p=verify();job=read(path);folder=Path(job['folder']);assert folder.parent==OUT/'stages';assert job['protocol_sha256']==sha256(PROTOCOL);job['worker_started_unix']=time.time();stop=threading.Event()
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    monitor=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);monitor.start()
    def check():
        if not monitor.is_alive():raise RuntimeError('Watchdog died')
        error=reason(sample())
        if error:raise MemoryError(error)
    try:
        with threadpool_limits(limits=2):
            if job['kind'] in ['infer','a1']:
                inference_worker(job,check);return
            tx,vx,yt,yv,cache=phase_cache(job,check);cal=job['scope']!='full';assert (yv is not None)==cal;meta=dict(stage_id=job['stage_id'],kind=job['kind'],scope=job['scope'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(path),cache=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),
                train_sha256=read(cache/'complete.json')['key']['train_sha256'],valid_sha256=read(cache/'complete.json')['key']['valid_sha256'],train_rows=len(tx),validation_rows=len(vx),eval_set_used=False)
            if job['kind']=='glm':
                design=Design('B2').fit(tx);a=design.transform(tx);check();b=design.transform(vx);check();publish(folder/'matrix_probe.json',dict(train=matrix_info(a),validation=matrix_info(b),resources=sample()));publish(folder/'preprocessing.json',design.metadata())
                publish(folder/'estimator_fit_started.json',dict(time_unix=time.time()));model,fit=fit_glm(a,yt,p['glm']);check();za=model.decision_function(a);zv=model.decision_function(b);np.testing.assert_allclose(probability(zv),model.predict_proba(b)[:,1],atol=1e-15,rtol=0)
                np.save(folder/'train_margin.npy',za);np.save(folder/'valid_margin.npy',zv);np.save(folder/'prediction.npy',probability(zv));atomic_model(folder/'glm.joblib',(design,model));d,m=joblib.load(folder/'glm.joblib');q=m.decision_function(d.transform(vx.iloc[:1000]));error=float(np.max(np.abs(q-zv[:len(q)])));assert error<=1e-12
                meta.update(fit);meta.update(parameters=p['glm'],reload_margin_max_error=error,train_auc=metrics(yt,probability(za))['roc_auc'])
                publish(folder/'glm_diagnostics.json',dict(training_logits='in_sample, not OOF',training=distribution(za,yt),validation=distribution(zv,yv),**fit));names=['train_margin.npy','valid_margin.npy','prediction.npy','glm.joblib','matrix_probe.json','preprocessing.json','glm_diagnostics.json']
            else:
                gmfolder=ROOT/job['glm_folder'];gm=checkpoint(gmfolder);assert gm['kind']=='glm' and gm['scope']==job['scope'] and gm['converged'] and gm['cache_sha256']==meta['cache_sha256']
                za=np.load(gmfolder/'train_margin.npy');zv=np.load(gmfolder/'valid_margin.npy');schema=read(cache/'schema.json');a,b=native_frame(tx,schema),native_frame(vx,schema);params=dict(p['booster']);history={};st={'at':None}
                def guard(env):
                    if env.iteration%25==0:check()
                guard.order=5;guard.before_iteration=True;callbacks=[guard]
                if cal:
                    early=lgb.early_stopping(200,first_metric_only=True,verbose=False)
                    def tracked(env):
                        try:early(env)
                        except lgb.callback.EarlyStopException:st['at']=env.iteration+1;raise
                    tracked.order=early.order;tracked.before_iteration=early.before_iteration;callbacks +=[tracked,lgb.record_evaluation(history)]
                else:params['n_estimators']=job['rounds']
                model=lgb.LGBMClassifier(**params);check();publish(folder/'estimator_fit_started.json',dict(time_unix=time.time()));started=time.perf_counter();kwargs=dict(init_score=za,categorical_feature=list(schema['categories']),callbacks=callbacks)
                if cal:kwargs.update(eval_X=b,eval_y=yv,eval_init_score=[zv],eval_metric='auc')
                model.fit(a,yt,**kwargs);seconds=time.perf_counter()-started;check();n=int(model.best_iteration_) if cal else job['rounds'];raw=model.booster_.predict(b,raw_score=True,num_iteration=n,num_threads=2);z=zv+raw;pred=probability(z)
                np.save(folder/'valid_margin.npy',z);np.save(folder/'prediction.npy',pred);np.save(folder/'correction.npy',raw);model.booster_.save_model(str(folder/'booster.txt'));reloaded=lgb.Booster(model_file=str(folder/'booster.txt'));q=zv+reloaded.predict(b,raw_score=True,num_iteration=n,num_threads=2);error=float(np.max(np.abs(q-z)));assert error<=1e-12
                info=inspect_model(model);assert info['actual_depth_max']<=2 and info['actual_leaves_max']<=4
                meta.update(parameters=p['booster'],fit_seconds=seconds,selected_rounds=n,model_info=info,glm_sha256=sha256(gmfolder/'complete.json'),reload_margin_max_error=error)
                if cal:
                    curve=next(iter(history.values()))['auc'];conv=convergence(n,len(curve),6000,st['at']);scores=metrics(yv,pred);native=float(next(iter(model.best_score_.values()))['auc']);assert abs(native-scores['roc_auc'])<=1e-12
                    meta.update(**conv,**scores,converged=conv['early_stopping_triggered'] and not conv['cap_limited'],native_auc_error=abs(native-scores['roc_auc']));publish(folder/'curve.json',curve)
                else:assert info['tree_count']==n;meta['converged']=True
                names=['booster.txt','valid_margin.npy','prediction.npy','correction.npy']+(['curve.json'] if cal else [])
            check();meta['cpu_pools']=threadpool_info();meta['files']={n:sha256(folder/n) for n in names};publish(folder/'complete.json',meta);print('Completed',job['stage_id'],'converged',meta['converged'],flush=True)
    except BaseException as exc:publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();monitor.join(timeout=5)


def save_ledger(rows):
    publish(OUT/'fit_ledger.json',rows);atomic_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=['stage_id','scope','kind','status']),OUT/'fit_ledger.csv')


def ledger():
    rows=read(OUT/'fit_ledger.json');changed=False
    for r in rows:
        folder=ROOT/r['folder']
        if (folder/'complete.json').exists():
            checkpoint(folder)
            if r['status']=='complete':assert r['checkpoint_sha256']==sha256(folder/'complete.json')
            else:r.update(status='complete',checkpoint_sha256=sha256(folder/'complete.json'));changed=True
        elif r['status']=='started':r['status']='interrupted';changed=True
        started=(folder/'estimator_fit_started.json').exists()
        if r.get('estimator_started')!=started:r['estimator_started']=started;changed=True
        if r.get('wall_seconds') is None:
            if (folder/'supervisor_result.json').exists():r['wall_seconds']=read(folder/'supervisor_result.json')['wall_seconds']
            else:
                samples=telemetry_records(folder/'supervisor_resources.jsonl');r['budget_charge_seconds']=max([s['elapsed_seconds'] for s in samples],default=read(folder/'job.json')['remaining_seconds'])+7
            changed=True
    assert len({r['stage_id'] for r in rows if r['status']=='complete'})==sum(r['status']=='complete' for r in rows)
    if changed:save_ledger(rows)
    return rows


def consumed(rows):return sum(r.get('budget_charge_seconds',r.get('wall_seconds') or 0) for r in rows)


def pending(message):
    status='full_fit_complete_inference_pending' if (OUT/'model_bundle/model_bundle_manifest.json').exists() else 'calibration_complete_refit_pending' if (OUT/'round_selection.json').exists() else 'code_ready_training_pending'
    state(status,reason=message,execution_status='resource_or_budget_blocked')


def execute(spec):
    verify();rows=ledger();done=[r for r in rows if r['stage_id']==spec['stage_id'] and r['status']=='complete']
    if done:return checkpoint(ROOT/done[0]['folder']),ROOT/done[0]['folder']
    remaining=BUDGET-consumed(rows);problem=reason(sample(),True);publish(OUT/f'pre_stage_probe_{spec["stage_id"]}.json',dict(resources=sample(),reason=problem,remaining_seconds=remaining))
    if problem or remaining<=0:pending(problem or 'Active3h worker budget exhausted');return None,None
    previous=[r for r in rows if r['stage_id']==spec['stage_id']]
    if spec['kind'] in ['glm','booster'] and sum(r.get('estimator_started',False) for r in previous)>=2:pending('Two registered estimator attempts exhausted for '+spec['stage_id']);return None,None
    folder=OUT/'stages'/f'{spec["stage_id"]}_attempt{len(previous)+1}';folder.mkdir(parents=True,exist_ok=False)
    job=dict(spec,folder=str(folder),protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining);publish(folder/'job.json',job)
    rows.append(dict(spec,folder=str(folder.relative_to(ROOT)),status='started',estimator_started=False));save_ledger(rows)
    result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining)
    rows[-1].update(wall_seconds=result['wall_seconds'],estimator_started=(folder/'estimator_fit_started.json').exists())
    if result['reason'] or result['exit_code']:
        error=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else read(folder/'worker_error.json') if (folder/'worker_error.json').exists() else result
        rows[-1].update(status='interrupted',error=error);save_ledger(rows)
        if any(s in json.dumps(error) for s in ['RAM','RSS','MemoryError','resource_blocked','allocate']):pending(str(error))
        else:state('error_correctness',reason=error)
        return None,None
    meta=checkpoint(folder);rows[-1].update(status='complete',checkpoint_sha256=sha256(folder/'complete.json'));save_ledger(rows);print('Sealed',spec['stage_id'],flush=True);return meta,folder


def train_stage(scope,kind,glmfolder=None,rounds=None):
    spec=dict(stage_id=f'{scope}_{kind}',scope=scope,kind=kind)
    if glmfolder is not None:spec['glm_folder']=str(glmfolder.relative_to(ROOT))
    if rounds is not None:spec['rounds']=rounds
    return execute(spec)


def calibration():
    results=[]
    for f in [1,2,3,4,5]:
        gm,gfolder=train_stage(f'cal{f}','glm')
        if gm is None:return False
        if not gm['converged']:state('error_correctness',reason=f'calibration GLM fold{f} convergence_inconclusive; no rescue');return False
        bm,bfolder=train_stage(f'cal{f}','booster',gfolder)
        if bm is None:return False
        r=dict(fold=f,best_iteration=bm['best_iteration'],evaluated_rounds=bm['evaluated_rounds'],roc_auc=bm['roc_auc'],average_precision=bm['average_precision'],converged=bm['converged'],glm_converged=gm['converged'],glm_n_iter=gm['n_iter'],cap_limited=bm['cap_limited'],glm_fit_seconds=gm['fit_seconds'],booster_fit_seconds=bm['fit_seconds'],native_auc_error=bm['native_auc_error'],reload_margin_max_error=bm['reload_margin_max_error'],checkpoint=str(bfolder.relative_to(ROOT)))
        results.append(r);atomic_csv(pd.DataFrame(results),OUT/'calibration_results.csv')
        if not bm['converged']:state('error_correctness',reason=f'calibration fold{f} cap_hit_inconclusive; no final rounds');return False
    selection=select_rounds(results);selection.update(protocol_sha256=sha256(PROTOCOL),calibration_results_sha256=sha256(OUT/'calibration_results.csv'))
    if (OUT/'round_selection.json').exists():assert read(OUT/'round_selection.json')==selection
    else:publish(OUT/'round_selection.json',selection)
    publish(OUT/'calibration_diagnostics.json',dict(passed=True,folds=results,selection=selection,interpretation='Training-only round calibration, not independent performance evidence'))
    state('calibration_complete_refit_pending',selected_rounds=selection['selected_rounds']);return True


def copy_component(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha256(source)==sha256(target);return
    fd,name=tempfile.mkstemp(dir=target.parent,prefix=target.name+'.',suffix='.tmp');os.close(fd)
    try:shutil.copyfile(source,name);os.replace(name,target)
    finally:
        if Path(name).exists():Path(name).unlink()


def bundle():
    selected=read(OUT/'round_selection.json')['selected_rounds'];gm,gfolder=train_stage('full','glm')
    if gm is None:return False
    if not gm['converged']:state('error_correctness',reason='Full GLM convergence_inconclusive; no booster/submission');return False
    bm,bfolder=train_stage('full','booster',gfolder,selected)
    if bm is None:return False
    cache=ROOT/bm['cache'];dest=OUT/'model_bundle';dest.mkdir(exist_ok=True)
    inputs={'encoder.joblib':cache/'encoder.joblib','schema.json':cache/'schema.json','glm.joblib':gfolder/'glm.joblib','booster.txt':bfolder/'booster.txt','frozen_protocol.json':PROTOCOL,'feature_schema.json':OUT/'feature_schema.json','model_config.json':OUT/'model_config.json','inference_entrypoint.py':ROOT/'src/b3_full_inference.py'}
    for name,path in inputs.items():copy_component(path,dest/name)
    manifest=dict(complete=True,self_trained=True,train_rows=699960,features=FEATURES,selected_rounds=selected,formula='expit(GLM margin + raw correction)',protocol_sha256=sha256(PROTOCOL),
        glm_checkpoint=str(gfolder.relative_to(ROOT)),glm_checkpoint_sha256=sha256(gfolder/'complete.json'),booster_checkpoint=str(bfolder.relative_to(ROOT)),booster_checkpoint_sha256=sha256(bfolder/'complete.json'),encoder_cache_sha256=sha256(cache/'complete.json'),
        inputs=read(PROTOCOL)['inputs'],versions=read(PROTOCOL)['versions'],inference_entrypoint='src.b3_full_inference.B3Bundle(bundle_directory).predict(raw24_frame)',files={name:sha256(dest/name) for name in inputs})
    if (dest/'model_bundle_manifest.json').exists():assert read(dest/'model_bundle_manifest.json')==manifest
    else:publish(dest/'model_bundle_manifest.json',manifest)
    publish(OUT/'model_bundle_manifest.json',dict(path=str(dest.relative_to(ROOT)),sha256=sha256(dest/'model_bundle_manifest.json'),**manifest))
    publish(OUT/'full_fit_manifest.json',dict(complete=True,train_rows=699960,selected_rounds=selected,glm=gfolder.name,booster=bfolder.name,bundle_sha256=sha256(dest/'model_bundle_manifest.json'),parameters=read(PROTOCOL)['booster'],source_data_sha256=sha256(ROOT/'data/raw/train.csv')))
    publish(OUT/'glm_convergence.json',dict(converged=gm['converged'],n_iter=gm['n_iter'],warnings=gm['warnings'],max_iter=1000));state('full_fit_complete_inference_pending',bundle_sha256=sha256(dest/'model_bundle_manifest.json'));return True


def inference_worker(job,check):
    folder=Path(job['folder']);p=verify();test=ROOT/'data/raw/test.csv';ids=[];parts={k:[] for k in ['glm_margin','correction_margin','final_margin','prediction']}
    if job['kind']=='infer':
        model=B3Bundle(OUT/'model_bundle');full=next(r for r in read(OUT/'fit_ledger.json') if r['stage_id']=='full_booster' and r['status']=='complete');reference=ROOT/full['folder'];probe=pd.read_csv(test,nrows=1000)[ORIGINAL]
        computed=model.predict(probe);oldp=np.load(reference/'prediction.npy');oldz=np.load(reference/'valid_margin.npy');prob_error=float(np.max(np.abs(computed['prediction']-oldp)));margin_error=float(np.max(np.abs(computed['final_margin']-oldz)))
        assert prob_error<=1e-12 and margin_error<=1e-12
        for chunk in pd.read_csv(test,chunksize=50000):
            check();assert chunk.columns.tolist()==['id']+ORIGINAL;out=model.predict(chunk[ORIGINAL]);ids.append(chunk.id.to_numpy())
            for k in parts:parts[k].append(out[k])
        values={k:np.concatenate(v) for k,v in parts.items()};allids=np.concatenate(ids);check();del model;gc.collect();model=B3Bundle(OUT/'model_bundle');worst=0.;start=0
        for chunk in pd.read_csv(test,chunksize=50000):
            check();again=model.predict(chunk[ORIGINAL]);end=start+len(chunk);worst=max(worst,float(np.max(np.abs(again['prediction']-values['prediction'][start:end]))));np.testing.assert_allclose(again['final_margin'],values['final_margin'][start:end],atol=1e-12,rtol=0);start=end
        assert worst<=1e-12 and start==299984;validate_submission(pd.DataFrame(dict(id=allids,is_fraud=values['prediction'])),pd.read_csv(test,usecols=['id']).id)
        names=[]
        for k,v in values.items():np.save(folder/f'{k}.npy',v);names.append(f'{k}.npy')
        np.save(folder/'ids.npy',allids);names.append('ids.npy');publish(folder/'inference_parity.json',dict(passed=True,in_memory_probe_rows=1000,in_memory_probability_error=prob_error,in_memory_margin_error=margin_error,reloaded_full_vector_rows=299984,reloaded_probability_error=worst,formula_verified=True));names.append('inference_parity.json')
        publish(folder/'prediction_diagnostics.json',dict(probability=prediction_stats(values['prediction']),glm_margin=distribution(values['glm_margin']),correction=distribution(values['correction_margin']),final_margin=distribution(values['final_margin']),test_statistics_used_for_tuning=False));names.append('prediction_diagnostics.json')
    else:
        evidence=read(OUT/'a1_provenance.json');assert evidence['eligible'];from src.final_digit_te_inference import encode_inference
        base=ROOT/evidence['model_dir'];schema=read(base/'schema.json');mapping=joblib.load(base/'encoder.joblib');model=joblib.load(base/'model.joblib');assert model.booster_.num_trees()==evidence['model_rounds']
        predictions=[]
        for chunk in pd.read_csv(test,chunksize=50000):
            check();matrix,_=encode_inference(chunk[ORIGINAL],mapping,schema);predictions.append(model.predict_proba(matrix,num_threads=2)[:,1]);ids.append(chunk.id.to_numpy())
        values=np.concatenate(predictions);allids=np.concatenate(ids);original=pd.read_csv(ROOT/evidence['original_submission'],float_precision='round_trip');np.testing.assert_array_equal(allids,original.id)
        error=float(np.max(np.abs(values-original.is_fraud.to_numpy())));assert error<=1e-12;validate_submission(pd.DataFrame(dict(id=allids,is_fraud=values)),allids);np.save(folder/'prediction.npy',values);np.save(folder/'ids.npy',allids)
        publish(folder/'a1_inference_parity.json',dict(passed=True,rows=299984,maximum_difference_vs_original_local_submission=error,model_refitted=False,self_generated=True));names=['prediction.npy','ids.npy','a1_inference_parity.json']
    check();meta=dict(stage_id=job['stage_id'],kind=job['kind'],scope=job['scope'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(folder/'job.json'),rows=299984,model_fits=0,files={n:sha256(folder/n) for n in names})
    if job['kind']=='infer':meta['bundle_sha256']=sha256(OUT/'model_bundle/model_bundle_manifest.json')
    else:meta['a1_provenance_sha256']=sha256(OUT/'a1_provenance.json')
    publish(folder/'complete.json',meta)


def publish_prediction_csv(path,ids,pred):
    expected=pd.DataFrame(dict(id=ids,is_fraud=pred));validate_submission(expected,ids)
    if path.exists():
        frame=pd.read_csv(path,float_precision='round_trip');validate_submission(frame,ids);np.testing.assert_array_equal(frame.is_fraud.to_numpy(),pred)
    else:atomic_csv(expected,path)
    return validate_submission(pd.read_csv(path,float_precision='round_trip'),ids)


def create_submission(name,prediction_path,ids,pred,sources,formula):
    SUB.mkdir(exist_ok=True);path=SUB/name;proof=publish_prediction_csv(path,ids,pred);manifest_path=SUB/(Path(name).stem+'_manifest.json')
    manifest=dict(submission_filename=str(path.relative_to(ROOT)),source_models=sources,model_bundle_sha256=sha256(OUT/'model_bundle/model_bundle_manifest.json'),input_test_sha256=sha256(ROOT/'data/raw/test.csv'),training_data_sha256=sha256(ROOT/'data/raw/train.csv'),prediction_file=str(prediction_path.relative_to(ROOT)),prediction_sha256=sha256(prediction_path),submission_sha256=sha256(path),rows=299984,formula=formula,self_generated=True,status='generated_not_submitted',uploaded_to_kaggle=False,protocol_sha256=sha256(PROTOCOL))
    if manifest_path.exists():
        before=read(manifest_path);assert {k:v for k,v in before.items() if k!='generated_utc'}==manifest
    else:publish(manifest_path,dict(manifest,generated_utc=now()))
    return dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),manifest=str(manifest_path.relative_to(ROOT)),validation=proof,status='generated_not_submitted')


def predictions():
    m,folder=execute(dict(stage_id='b3_test_inference',kind='infer',scope='test'))
    if m is None:return False
    ids=np.load(folder/'ids.npy');pred=np.load(folder/'prediction.npy');dest=OUT/'b3_test_predictions.csv';publish_prediction_csv(dest,ids,pred)
    publish(OUT/'prediction_diagnostics.json',read(folder/'prediction_diagnostics.json'));publish(OUT/'inference_parity.json',read(folder/'inference_parity.json'))
    primary=create_submission('submission_b3_glm_boost.csv',dest,ids,pred,['Self-trained M18.5 B3 full bundle'],'expit(GLM_margin+raw_tree_correction)');validation=dict(B3=primary)
    publish(OUT/'submission_validation.json',validation);state('b3_submission_ready',B3=primary,r18_status='pending_a1_inference')
    evidence=read(OUT/'a1_provenance.json')
    if not evidence['eligible']:state('b3_submission_ready',B3=primary,r18_status='r18_pending_a1_provenance',reason=evidence['reason']);return True
    a,afolder=execute(dict(stage_id='a1_test_inference',kind='a1',scope='test'))
    if a is None:
        # B3 is already valid; optional A1 inference must never invalidate it.
        pending_state=read(OUT/'run_state.json');state('b3_submission_ready',B3=primary,r18_status='r18_pending_a1_inference',reason=pending_state.get('reason'));return False
    np.testing.assert_array_equal(ids,np.load(afolder/'ids.npy'));pa=np.load(afolder/'prediction.npy');r18=fixed_r18(pa,pred);dest=OUT/'r18_test_predictions.csv';publish_prediction_csv(dest,ids,r18)
    secondary=create_submission('submission_r18_a1_b3_logit.csv',dest,ids,r18,['Self-trained E11 A1 full model','Self-trained M18.5 B3 full bundle'],'expit(.5logit(clip(p_A1,1e-6,1-1e-6))+.5logit(clip(p_B3,1e-6,1-1e-6)))');validation['R18']=secondary
    publish(OUT/'submission_validation.json',validation);publish(OUT/'r18_diagnostics.json',dict(probability=prediction_stats(r18),A1_inference=read(afolder/'a1_inference_parity.json'),clipped_A1_rows=int(((pa<1e-6)|(pa>1-1e-6)).sum()),clipped_B3_rows=int(((pred<1e-6)|(pred>1-1e-6)).sum()),weights_fixed=True));state('b3_and_r18_submission_ready',B3=primary,R18=secondary);return True


def validate_existing_submissions():
    proof=read(OUT/'submission_validation.json');ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id.to_numpy()
    for arm,r in proof.items():
        p=ROOT/r['path'];manifest=read(ROOT/r['manifest']);assert manifest['self_generated'] and not manifest['uploaded_to_kaggle'] and manifest['status']=='generated_not_submitted';verified_hash(p,r['sha256']);assert manifest['submission_sha256']==sha256(p)
        validate_submission(pd.read_csv(p,float_precision='round_trip'),ids)
    return dict(passed=True,validated=list(proof),model_fits=0)


def resource_summary(rows):
    details=[]
    for r in rows:
        samples=telemetry_records(ROOT/r['folder']/'supervisor_resources.jsonl');details.append(dict(stage_id=r['stage_id'],kind=r['kind'],scope=r['scope'],status=r['status'],wall_seconds=r.get('wall_seconds'),peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples],default=None)))
    return dict(stages=details,active_worker_seconds=consumed(rows),peak_combined_rss_bytes=max([r['peak_combined_rss_bytes'] for r in details if r['peak_combined_rss_bytes'] is not None],default=None),minimum_available_ram_bytes=min([r['minimum_available_ram_bytes'] for r in details if r['minimum_available_ram_bytes'] is not None],default=None),threads=2,sequential=True)


def report():
    from src.b3_full_reporting import generate
    if PROTOCOL.exists():
        verify();rows=ledger();resources=resource_summary(rows);publish(OUT/'training_resource_usage.json',resources);result=dict(state=read(OUT/'run_state.json'),protocol_sha256=sha256(PROTOCOL),completed_estimator_fits=sum(r['status']=='complete' and r['kind'] in ['glm','booster'] for r in rows),physical_estimator_attempts=sum(r.get('estimator_started',False) for r in rows),resources=resources)
    else:result=dict(state=read(OUT/'run_state.json'),protocol_sha256=None,completed_estimator_fits=0,physical_estimator_attempts=0,resources=dict(probe=sample()))
    publish(OUT/'milestone_summary.json',result);generate(OUT,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','run','report','validate-submissions']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--worker',type=Path,help=argparse.SUPPRESS);a=parser.parse_args()
    if a.worker:worker(a.worker);return
    with Lock():
        if a.report:report();return
        if a.validate_submissions:verify();publish(OUT/'submission_revalidation.json',validate_existing_submissions());return
        if not preflight():report();return
        if a.preflight:report();return
        try:
            if calibration() and bundle():predictions()
        except BaseException as exc:state('error_correctness',reason=repr(exc),traceback=traceback.format_exc());raise
        finally:report()


if __name__=='__main__':main()
