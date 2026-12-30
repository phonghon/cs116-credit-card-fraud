"""Experiment15: fixed classical ML benchmark, CPU2, guarded sequential fits."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name]='2'
import argparse,json,sys,time,threading,traceback,tempfile,warnings,subprocess,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import psutil,joblib
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits,threadpool_info
from src.common import ROOT,load_config,save_json,sha256
from src.classical_ml_preprocessing import preprocessor,preprocessing_metadata
from scripts.catboost_process_tree_watchdog import JsonlWriter,last_jsonl,safe_publish_json
from scripts.run_tabm_pilot import supervise_pilot,cv_splits,cv_validate_a1

OUT=ROOT/'results/evaluations/experiment15_classical_ml'
PROTOCOL=OUT/'benchmark_protocol.json'
CONFIGS=dict(dummy=dict(strategy='prior'),logreg=dict(C=1.,solver='lbfgs',max_iter=500,class_weight=None,random_state=42),
    decision_tree=dict(max_depth=8,min_samples_leaf=100,criterion='gini',class_weight=None,random_state=42),
    random_forest=dict(n_estimators=250,max_depth=14,min_samples_leaf=20,max_features='sqrt',bootstrap=True,class_weight=None,n_jobs=2,random_state=42),
    xgboost=dict(objective='binary:logistic',tree_method='hist',device='cpu',max_depth=4,learning_rate=.05,n_estimators=1500,
        min_child_weight=10,subsample=.8,colsample_bytree=.8,reg_lambda=5.,max_bin=128,eval_metric='auc',n_jobs=2,random_state=42))
ORDER=['dummy','logreg','decision_tree','random_forest','xgboost']
START_RAM=3*1024**3
MIN_RAM=2*1024**3
MAX_RSS=3*1024**3
BUDGET=10800


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def publish(p,v):safe_publish_json(p,v)
def metric(y,p):return dict(roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)))
def index_hash(a):
    import hashlib
    return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()


def sample():
    process=psutil.Process();rss=private=0
    for p in [process]+process.children(recursive=True):
        try:
            m=p.memory_info();rss+=m.rss;private+=getattr(m,'private',0)
        except psutil.NoSuchProcess:pass
    return dict(time_unix=time.time(),rss_bytes=rss,private_bytes=private,available_ram_bytes=psutil.virtual_memory().available)


def memory_reason(state,start=False):
    if state['available_ram_bytes']<(START_RAM if start else MIN_RAM):return 'Available RAM < preferred3GiB start target' if start else 'Available RAM < hard2GiB training guard'
    if state['rss_bytes']>MAX_RSS:return 'Process tree RSS >3GiB'
    return None


def factory(name,rounds=None,inner=False):
    params=dict(CONFIGS[name])
    if name=='dummy':return DummyClassifier(**params)
    if name=='logreg':return LogisticRegression(**params)
    if name=='decision_tree':return DecisionTreeClassifier(**params)
    if name=='random_forest':return RandomForestClassifier(**params)
    from xgboost import XGBClassifier
    if rounds is not None:params['n_estimators']=int(rounds)
    if inner:params['early_stopping_rounds']=100
    return XGBClassifier(**params)


def atomic_model(path,value):
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent);os.close(fd)
    try:
        with open(name,'wb') as stream:
            joblib.dump(value,stream,compress=0);stream.flush();os.fsync(stream.fileno())
        for attempt in range(5):
            try:os.replace(name,path);break
            except PermissionError:
                if attempt==4:raise
                time.sleep(.05)
    finally:
        if Path(name).exists():Path(name).unlink()


def verify():
    p=read(PROTOCOL)
    assert sha256(PROTOCOL)==read(OUT/'protocol_manifest.json')['sha256']
    for file,h in {**p['sources'],**p['inputs']}.items():
        if sha256(ROOT/file)!=h:
            assert file=='scripts/run_classical_ml_benchmark.py',file
            verify_operational_amendment(p,file,h)
    for package,v in p['versions'].items():assert metadata.version(package)==v
    assert p['model_configs']==CONFIGS and p['order']==ORDER
    assert [START_RAM,MIN_RAM,MAX_RSS,BUDGET]==[p['resources'][k] for k in
        ['start_available_target_bytes','training_available_min_bytes','maximum_combined_rss_bytes','active_worker_wall_budget_seconds']]
    assert p['main_fit_cap']==18 and p['split_seed']==42 and p['outer_folds']==3
    return p


def verify_operational_amendment(protocol,file,before_hash):
    """Accept only a documented operational edit; original scientific file stays immutable."""
    import ast
    amendment=read(OUT/'operational_amendment_01.json')
    assert amendment['protocol_sha256']==sha256(PROTOCOL)
    assert amendment['before_sha256']==before_hash and amendment['after_sha256']==sha256(ROOT/file)
    archived=ROOT/amendment['archived_runner']
    assert sha256(archived)==before_hash
    def functions(path):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
    old,new=functions(archived),functions(ROOT/file)
    for name in ['factory','preflight','worker','xgb_selection','complexity','memory_reason','sample','index_hash','atomic_model','worker_watchdog']:
        assert old[name]==new[name],f'Scientific/training/guard function changed: {name}'
    for path,h in amendment['extra_sources'].items():assert sha256(ROOT/path)==h,path


class SessionLock:
    """OS releases the lock on process death; the persistent filename is not a stale lock."""
    def __enter__(self):
        OUT.mkdir(parents=True,exist_ok=True)
        self.stream=(OUT/'runner.lock').open('a+b')
        self.stream.seek(0,2)
        if not self.stream.tell():self.stream.write(b'0');self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.stream.close();raise RuntimeError('Experiment15 runner/report đang chạy; không khởi tạo phiên thứ hai.')
        return self
    def __exit__(self,*args):
        self.stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(self.stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(),fcntl.LOCK_UN)
        self.stream.close()


def telemetry_records(path):
    """A killed writer can leave one unterminated tail; never discard malformed full records."""
    if not path.exists():return []
    data=path.read_bytes();lines=data.splitlines(keepends=True);rows=[]
    for i,line in enumerate(lines):
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i==len(lines)-1 and not line.endswith(b'\n'):break
            raise
    return rows


def atomic_csv(frame,path):
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent);os.close(fd)
    try:
        with open(name,'w',encoding='utf-8',newline='') as stream:
            frame.to_csv(stream,index=False);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if Path(name).exists():Path(name).unlink()


def optional_max(values):
    return max([v for v in values if v is not None],default=None)


def optional_min(values):
    return min([v for v in values if v is not None],default=None)


def xgb_smoke():
    """API/small CPU fit only, không competition test data hoặc main benchmark fit."""
    try:
        import xgboost as xgb,inspect
        rng=np.random.default_rng(15);x=rng.normal(size=(400,5)).astype(np.float32);y=(x[:,0]+x[:,1]>.8).astype(np.uint8)
        params=dict(CONFIGS['xgboost'],n_estimators=10,early_stopping_rounds=2)
        model=xgb.XGBClassifier(**params)
        with threadpool_limits(limits=2):model.fit(x[:300],y[:300],eval_set=[(x[300:],y[300:])],verbose=False)
        p=model.predict_proba(x[300:])[:,1];assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        file=OUT/'xgboost_smoke.ubj';model.save_model(file)
        loaded=xgb.XGBClassifier();loaded.load_model(file);q=loaded.predict_proba(x[300:])[:,1]
        np.testing.assert_allclose(p,q,rtol=0,atol=1e-7)
        result=dict(status='available',version=xgb.__version__,fit_signature=str(inspect.signature(xgb.XGBClassifier.fit)),
            early_stopping_location='constructor',small_cpu_fit=True,reload_parity=float(np.max(np.abs(p-q))),main_fits=0)
    except Exception as exc:result=dict(status='xgboost_dependency_blocked',error=f'{type(exc).__name__}: {exc}',main_fits=0)
    save_json(OUT/'xgboost_dependency.json',result);return result


def xgb_selection(model):
    curve=model.evals_result()['validation_0']['auc'];best=int(model.best_iteration)+1
    return dict(best_iteration_index=best-1,selected_rounds=best,evaluated_rounds=len(curve),
        status='early_stopped' if len(curve)-best>=100 else 'cap_hit_inconclusive')


def preflight():
    import unittest
    from scripts.run_cv import validate_splits,validate_oof
    load_config()
    if PROTOCOL.exists():raise RuntimeError('Protocol đã freeze; không ghi đè preflight.')
    versions={p:metadata.version(p) for p in ['scikit-learn','numpy','pandas','scipy','psutil','joblib','threadpoolctl','lightgbm']}
    try:versions['xgboost']=metadata.version('xgboost')
    except metadata.PackageNotFoundError:pass
    save_json(OUT/'environment.json',dict(python=sys.executable,versions=versions,resources=sample(),packages_installed=False))
    old=read(ROOT/'configs/experiment10_digit_te_protocol.json');features=old['original_features']
    peek=pd.read_csv(ROOT/'data/raw/train.csv',nrows=1000);assert [c for c in peek if c not in ['id','is_fraud']]==features
    categorical=[c for c in features if str(peek[c].dtype) in ['str','object','category','string']]
    boolean=[c for c in features if peek[c].dtype==bool]
    numerical=[c for c in features if c not in categorical+boolean]
    assert len(numerical)==13 and len(categorical)==5 and len(boolean)==6
    missing={c:0 for c in features};rows=0;positive=0
    for chunk in pd.read_csv(ROOT/'data/raw/train.csv',chunksize=50000):
        rows+=len(chunk);positive+=int(chunk.is_fraud.sum())
        for c in features:missing[c]+=int(chunk[c].isna().sum())
    assert rows==699960
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);assert truth.id.is_unique and set(truth.is_fraud.unique())=={0,1}
    schema=dict(features=features,numeric=numerical,categorical=categorical,boolean=boolean,
        original_variables=24,dtypes={c:str(peek[c].dtype) for c in features},missing_counts=missing,
        numeric_missing=any(missing[c] for c in numerical),categorical_missing=any(missing[c] for c in categorical),
        boolean_missing=any(missing[c] for c in boolean),rows=rows,positives=positive,positive_rate=positive/rows,test_set_used=False)
    save_json(OUT/'feature_schema.json',schema)
    split=cv_splits(42);validate_splits(split,truth.is_fraud.to_numpy())
    assert {k:index_hash(v) for k,v in split.items()}==old['split_hashes']['42']
    a1,a1_summary=cv_validate_a1(42,truth)
    s2=pd.read_csv(ROOT/'results/evaluations/stage4a/oof_shallow_4_seed42.csv')
    s2_rows=read(ROOT/'results/evaluations/stage4a/fold_results_shallow_4_seed42.json')
    from scripts.run_stage4a import parameters
    assert parameters(read(ROOT/'configs/stage4_protocol.json'),'S2')==old['parameters']
    validate_oof(s2,truth.is_fraud.to_numpy(),split,s2_rows);np.testing.assert_array_equal(s2.id,truth.id)
    assert all(r['inner_schema']['features']==features and r['outer_schema']['features']==features for r in s2_rows)
    assert all(r['num_leaves']==4 and r['max_depth']==2 for r in s2_rows)
    refs=dict(passed=True,split_seed=42,split_hashes={k:index_hash(v) for k,v in split.items()},
        A1=a1_summary,S2=dict(mean_fold_auc=float(np.mean([r['roc_auc'] for r in s2_rows])),mean_ap=float(np.mean([r['average_precision'] for r in s2_rows])),
            pooled=metric(truth.is_fraud,s2.prediction),mean_gap=float(np.mean([r['outer_training_auc']-r['roc_auc'] for r in s2_rows])),
            training_seconds=sum(r['training_seconds'] for r in s2_rows),
            historical_peak_rss_mib=max(r['approx_peak_rss_mib'] for r in s2_rows),rounds=[r['best_iteration'] for r in s2_rows],
            feature_handling='native training-only categoricals; historical timing/RSS scope differs from new fits'),
        previous_xgboost_blocker=read(ROOT/'results/evaluations/stage2/run_state.json'))
    save_json(OUT/'split_verification.json',refs)
    del a1,s2,peek,truth,chunk
    import gc;gc.collect()
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf-8') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_classical_ml_benchmark'))
    save_json(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],skipped=result.skipped,main_fits=0))
    assert result.wasSuccessful()
    try:
        import xgboost,inspect
        dependency=dict(status='imported_smoke_pending_resources',version=xgboost.__version__,fit_signature=str(inspect.signature(xgboost.XGBClassifier.fit)),reason='Small fit deferred until protocol freeze and3GiB headroom',main_fits=0)
    except Exception as exc:dependency=dict(status='xgboost_dependency_blocked',error=str(exc),main_fits=0)
    save_json(OUT/'xgboost_dependency.json',dependency)
    save_json(OUT/'model_configs.json',CONFIGS)
    prep=dict(logreg='train-only numeric standardization + OHE ignore + boolean0/1,CSRfloat64',
        decision_tree_random_forest='original numeric scales + OHE ignore + boolean0/1,CSRfloat64; estimator native float32 conversion',
        xgboost='train-only OHE; dense float32 to retain explicit zero semantics; CPUhist',
        dummy='raw24 variables supplied; model only estimates training class prior',
        imputation='Only enabled for feature families with missing values observed by schema audit; statistics fit permitted training partition only',
        supervised_encoding=False,scaler_vocab_scope='T only; XGB I/J independently then refit T/V')
    save_json(OUT/'preprocessing_protocol.json',prep)
    source_paths=['scripts/run_classical_ml_benchmark.py','src/classical_ml_preprocessing.py','tests/test_classical_ml_benchmark.py',
        'scripts/run_tabm_pilot.py','scripts/catboost_process_tree_watchdog.py','src/common.py']
    input_paths=['data/raw/train.csv','results/evaluations/stage2/cv_splits.npz','configs/experiment10_digit_te_protocol.json',
        'results/evaluations/stage4a/oof_shallow_4_seed42.csv','results/evaluations/stage4a/fold_results_shallow_4_seed42.json',
        'results/evaluations/experiment10_digit_te/oof_digit_te_seed42.csv']
    protocol=dict(experiment='15 classical24-feature descriptive benchmark',split_seed=42,outer_folds=3,model_configs=CONFIGS,
        features=features,preprocessing=prep,versions=versions,order=ORDER,main_fit_cap=18,
        XGBoost=dict(inner_partition='saved I/J',patience=100,rounds='best_iteration zero-based+1',cap=1500,
            outer='fresh preprocessing/model onT; fixed rounds; no V eval_set',cap_status='cap_hit_inconclusive if patience not exhausted by cap'),
        resources=dict(threads=2,sequential=True,start_available_target_bytes=START_RAM,training_available_min_bytes=MIN_RAM,
            maximum_combined_rss_bytes=MAX_RSS,active_worker_wall_budget_seconds=BUDGET,
            blocked='Stop before new fit below3GiB preferred headroom target; immediate2GiB in-fit guard; preserve completed fits',
            scheduling='Worker BELOW_NORMAL priority on Windows when available; never modify unrelated processes'),
        recovery='Skip verified completed logical fits; no silent retry of interrupted fits or extra physical attempts',
        diagnostics=dict(threshold_metrics=False,paired_fold_deltas_vs=['logreg','S2'],bootstrap=False),
        incumbent='A1 unchanged regardless benchmark outcome',test_set_used=False,HPO=False,
        sources={p:sha256(ROOT/p) for p in source_paths},inputs={p:sha256(ROOT/p) for p in input_paths})
    save_json(PROTOCOL,protocol);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)))
    publish(OUT/'fit_ledger.json',[]);pd.DataFrame(columns=['fit_id','model','fold','mode','status']).to_csv(OUT/'fit_ledger.csv',index=False)
    publish(OUT/'run_state.json',dict(status='preflight_ready',completed_fits=0,xgboost_status=dependency['status']))
    print('Frozen benchmark',sha256(PROTOCOL),'resource start target3GiB,hard guard2GiB',flush=True)


def worker_watchdog(job,folder,stop):
    """Thread có thể self-exit worker khi sklearn fit không có Python callbacks."""
    writer=None
    try:
        writer=JsonlWriter(folder/'worker_resources.jsonl');process=psutil.Process();process.cpu_percent()
        while not stop.is_set():
            state=sample();state['cpu_percent']=process.cpu_percent()
            parent=psutil.Process(job['parent_pid'])
            if parent.create_time()!=job['parent_create_time']:raise RuntimeError('Supervisor PID reused')
            heartbeat=last_jsonl(folder/'supervisor_resources.jsonl')
            reason=memory_reason(state)
            if time.time()-heartbeat['time_unix']>5:reason='Supervisor heartbeat stale'
            if time.time()-job['worker_started_unix']>=job['remaining_seconds']:reason='3h active worker budget exhausted'
            state['violation']=reason;writer.write(state)
            if reason:
                publish(folder/'worker_failure.json',dict(status='resource_blocked',reason=reason,sample=state))
                writer.close();os._exit(70)
            stop.wait(.5)
    except BaseException as exc:
        try:publish(folder/'worker_failure.json',dict(status='runtime_blocked',reason='Watchdog failure: '+repr(exc)))
        finally:
            if writer is not None:writer.close()
            os._exit(71)
    finally:
        if writer is not None:writer.close()


def complexity(model,name,feature_names):
    if name=='dummy':return dict(class_prior=model.class_prior_.tolist(),constant_probability=float(model.class_prior_[list(model.classes_).index(1)]))
    if name=='logreg':return dict(n_iter=model.n_iter_.tolist(),coefficient_count=int(model.coef_.size),
        intercept=model.intercept_.tolist(),coefficients=dict(zip(feature_names,model.coef_[0].tolist())))
    if name=='decision_tree':return dict(depth=model.get_depth(),leaves=model.get_n_leaves(),
        feature_importance=dict(zip(feature_names,model.feature_importances_.tolist())))
    if name=='random_forest':return dict(n_estimators=len(model.estimators_),max_depth_limit=14,
        actual_depth_max=max(t.get_depth() for t in model.estimators_),actual_leaves_sum=sum(t.get_n_leaves() for t in model.estimators_),
        feature_importance=dict(zip(feature_names,model.feature_importances_.tolist())))
    return dict(boosted_rounds=model.get_booster().num_boosted_rounds(),max_depth=4,
        feature_importance=dict(zip(feature_names,model.feature_importances_.tolist())))


def worker(job_path):
    p=verify();job=read(job_path);folder=Path(job['folder']);assert folder.parent==OUT/'fits'
    assert job['model'] in ORDER and job['fold'] in [1,2,3] and job['protocol_sha256']==sha256(PROTOCOL)
    name=job['model'];inner=job['mode']=='inner';assert not inner or name=='xgboost'
    job['worker_started_unix']=time.time();stop=threading.Event()
    try:
        if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    thread=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);thread.start()
    def check():
        if not thread.is_alive():raise RuntimeError('Worker watchdog died')
        reason=memory_reason(sample())
        if reason:raise MemoryError(reason)
    try:
        check();split=cv_splits(42);prefix='inner' if inner else 'outer'
        ti,vi=[split[f'{prefix}_{role}_{job["fold"]}'] for role in ['train','valid']]
        frame=pd.read_csv(ROOT/'data/raw/train.csv',usecols=p['features']);tx,vx=frame.iloc[ti],frame.iloc[vi];del frame
        assert tx.columns.tolist()==p['features'] and not any(c in tx for c in ['id','is_fraud'])
        needed=np.union1d(ti,vi) if inner else ti;parts=[]
        for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud'],chunksize=50000):
            check();parts.append(chunk.loc[chunk.index.isin(needed)].copy())
        labels=pd.concat(parts);yt=labels.loc[ti,'is_fraud'].to_numpy(dtype=np.uint8)
        yv=labels.loc[vi,'is_fraud'].to_numpy(dtype=np.uint8) if inner else None
        del parts,chunk,labels
        schema=read(OUT/'feature_schema.json');model=factory(name,job.get('rounds'),inner)
        prep=None;fit_started=time.perf_counter()
        with threadpool_limits(limits=2):
            if name=='dummy':
                xt,xv=tx,vx;prep_seconds=0.;meta=dict(encoded_columns=24,training_rows=len(tx),matrix_sparse=False,
                    training_matrix_bytes=int(tx.memory_usage(index=True,deep=True).sum()),encoded_feature_names=p['features'],note='Raw24 supplied; Dummy ignores predictors')
                pipeline=model
            else:
                prep=preprocessor(name,schema);tick=time.perf_counter();xt=prep.fit_transform(tx)
                prep_seconds=time.perf_counter()-tick;meta=preprocessing_metadata(prep)
                xv=prep.transform(vx) if inner else None
                pipeline=Pipeline([('preprocess',prep),('model',model)])
            probe=sample();save_json(folder/'matrix_resource_probe.json',dict(probe,model=name,mode=job['mode'],matrix=meta,
                preferred_start_bytes=START_RAM,hard_infit_bytes=MIN_RAM))
            check();publish(folder/'estimator_fit_started.json',dict(model=name,time_unix=time.time(),protocol_sha256=sha256(PROTOCOL)))
            tick=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                if inner:model.fit(xt,yt,eval_set=[(xv,yv)],verbose=False)
                else:model.fit(xt,yt)
            estimator_seconds=time.perf_counter()-tick;fit_seconds=prep_seconds+estimator_seconds
            check();tick=time.perf_counter()
            positive=int(np.flatnonzero(model.classes_==1)[0])
            if xv is None:xv=prep.transform(vx) if prep is not None else vx
            prediction=model.predict_proba(xv)[:,positive]
            assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
            np.save(folder/'prediction.npy',prediction)  # Before parent sees/scorers outer labels.
            train_prediction=model.predict_proba(xt)[:,positive]
            train_auc=float(roc_auc_score(yt,train_prediction));prediction_seconds=time.perf_counter()-tick
            check();atomic_model(folder/'pipeline.joblib',pipeline)
            loaded=joblib.load(folder/'pipeline.joblib');reloaded=loaded.predict_proba(vx.iloc[:1000])[:,positive]
            parity=float(np.max(np.abs(prediction[:1000]-reloaded)));assert parity<=1e-7
            warnings_saved=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
            convergence='convergence_warning' if any(issubclass(w.category,ConvergenceWarning) for w in caught) else 'completed'
            details=complexity(model,name,meta['encoded_feature_names'])
            if inner:
                curve=model.evals_result()['validation_0']['auc'];selection=xgb_selection(model)
                convergence=selection.pop('status');details.update(selection,inner_auc=float(roc_auc_score(yv,prediction)))
                save_json(folder/'inner_curve.json',curve)
            if name=='xgboost' and not inner:assert model.get_booster().num_boosted_rounds()==job['rounds']
            save_json(folder/'preprocessing.json',dict(meta,original_features=p['features'],training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi),
                validation_labels_available=inner,supervised_encoding=False))
            save_json(folder/'complexity.json',details)
            result=dict(fit_id=job['fit_id'],model=name,fold=job['fold'],mode=job['mode'],training_rows=len(ti),validation_rows=len(vi),
                training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi),original_variables=24,encoded_columns=meta['encoded_columns'],
                training_matrix_bytes=meta['training_matrix_bytes'],preprocessing_seconds=prep_seconds,estimator_fit_seconds=estimator_seconds,
                fit_seconds=fit_seconds,prediction_seconds=prediction_seconds,train_auc=train_auc,reload_parity=parity,
                convergence_status=convergence,warnings=warnings_saved,validation_labels_in_fit=inner,outer_eval_set_used=False,
                selected_rounds=details.get('selected_rounds',job.get('rounds')),cpu_thread_pools=threadpool_info(),
                process_priority=psutil.Process().nice(),protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(job_path),
                files={q.name:sha256(q) for q in folder.iterdir() if q.name in ['pipeline.joblib','prediction.npy','preprocessing.json','complexity.json','inner_curve.json']})
            check();publish(folder/'complete.json',result)
            print('Completed worker',job['fit_id'],'fit_seconds',fit_seconds,flush=True)
    except BaseException as exc:
        publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();thread.join(timeout=5)


def verified_fit(folder):
    r=read(folder/'complete.json');job=read(folder/'job.json')
    assert r['protocol_sha256']==sha256(PROTOCOL) and r['job_sha256']==sha256(folder/'job.json')
    assert r['model'] in ORDER and r['fold'] in [1,2,3] and r['mode'] in ['inner','outer']
    assert r['mode']=='outer' or r['model']=='xgboost'
    assert r['fit_id']==folder.name==f"{r['model']}_fold{r['fold']}_{r['mode']}"
    assert all(r[k]==job[k] for k in ['fit_id','model','fold','mode','protocol_sha256'])
    required={'pipeline.joblib','prediction.npy','preprocessing.json','complexity.json'}
    if r['mode']=='inner':required.add('inner_curve.json')
    assert set(r['files'])==required,'Incomplete checkpoint artifact set'
    for name,h in r['files'].items():assert sha256(folder/name)==h
    assert r['reload_parity']<=1e-7 and r['original_variables']==24 and not r['outer_eval_set_used']
    split=cv_splits(42);prefix='inner' if r['mode']=='inner' else 'outer'
    assert r['training_index_sha256']==index_hash(split[f'{prefix}_train_{r["fold"]}'])
    assert r['validation_index_sha256']==index_hash(split[f'{prefix}_valid_{r["fold"]}'])
    assert r['training_rows']==len(split[f'{prefix}_train_{r["fold"]}'])
    assert r['validation_rows']==len(split[f'{prefix}_valid_{r["fold"]}'])
    pred=np.load(folder/'prediction.npy',allow_pickle=False,mmap_mode='r')
    assert pred.shape==(r['validation_rows'],) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
    if r['mode']=='outer':assert not r['validation_labels_in_fit']
    if r['model']=='xgboost' and r['mode']=='outer':assert read(folder/'complexity.json')['boosted_rounds']==job['rounds']
    return r


def save_ledger(rows):
    publish(OUT/'fit_ledger.json',rows)
    atomic_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=['fit_id','model','fold','mode','status']),OUT/'fit_ledger.csv')


def reconcile_ledger(ledger):
    """Recover only fully sealed worker results; never silently repeat an estimator fit."""
    ids=[r['fit_id'] for r in ledger];assert len(ids)==len(set(ids)) and len(ids)<=18
    changed=False
    for row in ledger:
        folder=OUT/'fits'/row['fit_id']
        if row['status']=='complete':
            verified_fit(folder)
            assert row['metadata_sha256']==sha256(folder/'complete.json')
        elif (folder/'complete.json').exists():
            verified_fit(folder)
            measured=read(folder/'supervisor_result.json') if (folder/'supervisor_result.json').exists() else None
            if measured is not None:
                row['wall_seconds']=measured['wall_seconds']
            else:
                # No fabricated end time. Charge the entire remaining budget conservatively.
                row['wall_seconds']=None
                row['budget_charge_seconds']=read(folder/'job.json')['remaining_seconds']
                row['timing_note']='Supervisor result missing; wall time NR, remaining budget fully charged.'
            row.update(status='complete',metadata_sha256=sha256(folder/'complete.json'),recovered_sealed_checkpoint=True)
            changed=True
    if changed:save_ledger(ledger)
    interrupted=[r['fit_id'] for r in ledger if r['status']!='complete']
    orphans=[p.name for p in (OUT/'fits').iterdir() if p.is_dir() and p.name not in ids]
    if interrupted or orphans:
        publish(OUT/'run_state.json',dict(status='recovery_required',reason='Incomplete physical attempt is preserved; frozen protocol forbids silent retries.',
            interrupted_fits=interrupted,orphan_folders=orphans,completed_fits=sum(r['status']=='complete' for r in ledger),completed_fits_preserved=True))
        return False
    return True


def smoke_worker(job_path):
    verify();job=read(job_path);folder=Path(job['folder'])
    assert folder.parent==OUT/'smoke_tests' and job['protocol_sha256']==sha256(PROTOCOL)
    job['worker_started_unix']=time.time();stop=threading.Event()
    thread=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);thread.start()
    try:
        reason=memory_reason(sample())
        if reason:raise MemoryError(reason)
        xgb_smoke()
    finally:stop.set();thread.join(timeout=5)


def guarded_xgb_smoke(remaining):
    import uuid
    folder=OUT/'smoke_tests'/uuid.uuid4().hex;folder.mkdir(parents=True)
    job=dict(folder=str(folder),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),
        remaining_seconds=remaining,protocol_sha256=sha256(PROTOCOL))
    publish(folder/'job.json',job)
    result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--smoke-worker',str(folder/'job.json')],total_seconds=remaining)
    smoke_rows=read(OUT/'smoke_ledger.json') if (OUT/'smoke_ledger.json').exists() else []
    smoke_rows.append(dict(folder=str(folder.relative_to(ROOT)),**result,main_fits=0));publish(OUT/'smoke_ledger.json',smoke_rows)
    if result['reason'] or result['exit_code']:
        # Resource/monitor failure is not an XGBoost dependency/API failure.
        failure=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else None
        previous=read(OUT/'xgboost_dependency.json')
        previous.update(status='imported_smoke_pending_resources',last_smoke_interruption=result,worker_failure=failure)
        publish(OUT/'xgboost_dependency.json',previous)
        memory_failure=any(t in str([result,failure]) for t in ['RAM','RSS','resource_blocked'])
        publish(OUT/'run_state.json',dict(status='resource_blocked' if memory_failure else 'runtime_blocked',
            reason='Guarded XGBoost smoke interrupted',diagnostic=result,worker_failure=failure,completed_fits=sum(r['status']=='complete' for r in read(OUT/'fit_ledger.json'))))
        return False
    return read(OUT/'xgboost_dependency.json')['status']=='available'


def consumed_seconds(ledger):
    smoke=read(OUT/'smoke_ledger.json') if (OUT/'smoke_ledger.json').exists() else []
    return sum(r.get('budget_charge_seconds',r.get('wall_seconds') or 0) for r in ledger)+sum(r['wall_seconds'] for r in smoke)


def run():
    p=verify();ledger=read(OUT/'fit_ledger.json');(OUT/'fits').mkdir(exist_ok=True)
    if not reconcile_ledger(ledger):return
    for name in ORDER:
        if name=='xgboost':
            dep=read(OUT/'xgboost_dependency.json')
            if dep['status']=='xgboost_dependency_blocked':continue
            if dep['status']!='available':
                probe=sample();reason=memory_reason(probe,start=True)
                if reason:
                    publish(OUT/'run_state.json',dict(status='resource_blocked',next_model=name,reason=reason,sample=probe,completed_fits=len(ledger)));return
                remaining=BUDGET-consumed_seconds(ledger)
                if remaining<=0:
                    publish(OUT/'run_state.json',dict(status='budget_blocked',completed_fits=len(ledger),next_model=name));return
                if not guarded_xgb_smoke(remaining):
                    if read(OUT/'xgboost_dependency.json')['status']=='xgboost_dependency_blocked':continue
                    return
        for fold in [1,2,3]:
            for mode in (['inner','outer'] if name=='xgboost' else ['outer']):
                fit_id=f'{name}_fold{fold}_{mode}';matches=[r for r in ledger if r['fit_id']==fit_id]
                if matches:
                    assert len(matches)==1 and matches[0]['status']=='complete'
                    verified_fit(OUT/'fits'/fit_id);continue
                probe=sample();reason=memory_reason(probe,start=True)
                save_json(OUT/f'pre_fit_probe_{fit_id}.json',dict(probe,reason=reason,preferred_start_bytes=START_RAM,hard_minimum_bytes=MIN_RAM))
                if reason:
                    publish(OUT/'run_state.json',dict(status='resource_blocked',next_fit=fit_id,next_model=name,reason=reason,sample=probe,
                        completed_fits=len(ledger),completed_fits_preserved=True));print('resource_blocked before',fit_id,flush=True);return
                assert len(ledger)<18
                remaining=BUDGET-consumed_seconds(ledger)
                if remaining<=0:
                    publish(OUT/'run_state.json',dict(status='budget_blocked',completed_fits=len(ledger),next_fit=fit_id));return
                folder=OUT/'fits'/fit_id;folder.mkdir(exist_ok=False)
                job=dict(fit_id=fit_id,model=name,fold=fold,mode=mode,folder=str(folder),protocol_sha256=sha256(PROTOCOL),
                    parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining)
                if name=='xgboost' and mode=='outer':job['rounds']=verified_fit(OUT/'fits'/f'{name}_fold{fold}_inner')['selected_rounds']
                save_json(folder/'job.json',job);ledger.append(dict(fit_id=fit_id,model=name,fold=fold,mode=mode,status='started'));save_ledger(ledger)
                try:
                    supervised=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining)
                    ledger[-1]['wall_seconds']=supervised['wall_seconds']
                    if supervised['reason'] or supervised['exit_code']:
                        failure=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else read(folder/'worker_error.json') if (folder/'worker_error.json').exists() else supervised
                        raise RuntimeError(json.dumps(failure))
                    result=verified_fit(folder);ledger[-1].update(status='complete',metadata_sha256=sha256(folder/'complete.json'));save_ledger(ledger)
                    publish(OUT/'run_state.json',dict(status='running',completed_fits=len(ledger),last_completed=fit_id));print('Completed',len(ledger),fit_id,flush=True)
                except BaseException as exc:
                    ledger[-1].update(status='interrupted',error=str(exc));save_ledger(ledger)
                    text=str(exc);status='resource_blocked' if any(token in text for token in ['RAM','RSS','resource_blocked']) else 'runtime_blocked'
                    publish(OUT/'run_state.json',dict(status=status,blocked_model=name,reason=text,completed_fits=sum(r['status']=='complete' for r in ledger),
                        completed_fits_preserved=True));print(status,fit_id,text,flush=True);return
    expected=18 if read(OUT/'xgboost_dependency.json')['status']=='available' else 12
    publish(OUT/'run_state.json',dict(status='complete' if len(ledger)==expected and expected==18 else 'complete_with_xgboost_dependency_blocked',completed_fits=len(ledger),incumbent='A1_unchanged'))


def collect_results():
    verify();state=read(OUT/'run_state.json');ledger=read(OUT/'fit_ledger.json')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);split=cv_splits(42)
    fold_rows=[];resource_rows=[];complexities=[];convergences=[];complete_models=[];summaries=[]
    for row in ledger:
        folder=OUT/'fits'/row['fit_id'];samples=[]
        samples=telemetry_records(folder/'supervisor_resources.jsonl')
        resources=dict(fit_id=row['fit_id'],model=row['model'],fold=row['fold'],mode=row['mode'],status=row['status'],
            wall_seconds=row.get('wall_seconds'),peak_combined_rss_bytes=max([r['rss_bytes'] for r in samples]) if samples else None,
            peak_combined_private_bytes=max([r['private_bytes'] for r in samples]) if samples else None,
            minimum_available_ram_bytes=min([r['available_ram_bytes'] for r in samples]) if samples else None)
        resource_rows.append(resources)
        if row['status']!='complete':continue
        meta=verified_fit(folder);assert sha256(folder/'complete.json')==row['metadata_sha256']
        convergences.append(dict(model=row['model'],fold=row['fold'],mode=row['mode'],convergence=meta['convergence_status'],warnings=json.dumps(meta['warnings']),selected_rounds=meta['selected_rounds']))
        details=read(folder/'complexity.json');complexities.append(dict(model=row['model'],fold=row['fold'],mode=row['mode'],
            encoded_columns=meta['encoded_columns'],details=details))
        if row['mode']=='inner':continue
        vi=split[f'outer_valid_{row["fold"]}'];prediction=np.load(folder/'prediction.npy')
        assert len(prediction)==len(vi) and np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
        scores=metric(truth.is_fraud.to_numpy()[vi],prediction)
        fold_rows.append(dict(model=row['model'],fold=row['fold'],seed=42,**scores,train_auc=meta['train_auc'],
            train_validation_gap=meta['train_auc']-scores['roc_auc'],fit_seconds=meta['fit_seconds'],preprocessing_seconds=meta['preprocessing_seconds'],
            estimator_fit_seconds=meta['estimator_fit_seconds'],prediction_seconds=meta['prediction_seconds'],
            original_variables=24,encoded_columns=meta['encoded_columns'],training_matrix_bytes=meta['training_matrix_bytes'],
            convergence=meta['convergence_status'],**{k:resources[k] for k in ['peak_combined_rss_bytes','minimum_available_ram_bytes','wall_seconds']}))
    values=pd.DataFrame(fold_rows)
    for name in ORDER:
        rows=values.loc[values.model==name] if len(values) else pd.DataFrame()
        r=[x for x in resource_rows if x['model']==name]
        if len(rows)==3:
            assert set(rows.fold)=={1,2,3}
            pred=np.full(len(truth),np.nan);fold=np.zeros(len(truth),dtype=np.uint8);seen=fold.copy()
            for k in [1,2,3]:
                vi=split[f'outer_valid_{k}'];pred[vi]=np.load(OUT/f'fits/{name}_fold{k}_outer/prediction.npy');fold[vi]=k;seen[vi]+=1
            assert np.all(seen==1) and np.isfinite(pred).all()
            output=pd.DataFrame(dict(row_index=np.arange(len(truth)),id=truth.id,fold=fold,y_true=truth.is_fraud,prediction=pred))
            output['model']=name;output['seed']=42;output['protocol_sha256']=sha256(PROTOCOL)
            atomic_csv(output,OUT/f'oof_{name}_seed42.csv')
            statuses=rows.convergence.tolist()
            inner=[verified_fit(OUT/'fits'/x['fit_id']) for x in ledger if x['model']==name and x['mode']=='inner' and x['status']=='complete']
            status='complete_with_cap_hit_inconclusive' if any(x['convergence_status']=='cap_hit_inconclusive' for x in inner) else 'complete_with_convergence_warning' if 'convergence_warning' in statuses else 'complete'
            summaries.append(dict(model=name,status=status,completed_outer_folds=3,original_variables=24,encoded_columns=int(rows.encoded_columns.max()),
                mean_cv_auc=float(rows.roc_auc.mean()),std_cv_auc=float(rows.roc_auc.std()),mean_ap=float(rows.average_precision.mean()),
                pooled_oof_auc=metric(truth.is_fraud,pred)['roc_auc'],pooled_oof_ap=metric(truth.is_fraud,pred)['average_precision'],
                mean_train_auc=float(rows.train_auc.mean()),mean_train_val_gap=None if name=='dummy' else float(rows.train_validation_gap.mean()),
                total_fit_seconds=float(rows.fit_seconds.sum())+sum(x['fit_seconds'] for x in inner),
                total_worker_wall_seconds=sum(x['wall_seconds'] for x in r if x['wall_seconds'] is not None),
                peak_ram_bytes=optional_max(x['peak_combined_rss_bytes'] for x in r),
                minimum_available_ram_bytes=optional_min(x['minimum_available_ram_bytes'] for x in r),
                evidence='New seed42 same outer IDs; fit_seconds includes preprocessing; booster inner fits included'))
            complete_models.append(name)
        else:
            dependency=read(OUT/'xgboost_dependency.json')['status'] if name=='xgboost' else None
            status='xgboost_dependency_blocked' if dependency=='xgboost_dependency_blocked' else ('partial_' if len(rows) else 'not_started_')+state['status']
            summaries.append(dict(model=name,status=status,completed_outer_folds=len(rows),original_variables=24,evidence='No complete OOF/mean CV metrics; unavailable fields are NR'))
    refs=read(OUT/'split_verification.json')['S2']
    summaries.append(dict(model='lightgbm_s2_saved',status='historical_verified_reference',completed_outer_folds=3,original_variables=24,encoded_columns=24,
        mean_cv_auc=refs['mean_fold_auc'],mean_ap=refs['mean_ap'],pooled_oof_auc=refs['pooled']['roc_auc'],pooled_oof_ap=refs['pooled']['average_precision'],
        mean_train_val_gap=refs['mean_gap'],total_fit_seconds=refs['training_seconds'],peak_ram_bytes=refs['historical_peak_rss_mib']*1024**2,
        evidence='Saved native-category S2; historical approximate process RSS and timing, not freshly measured combined-tree resource profile'))
    summary=pd.DataFrame(summaries);atomic_csv(summary,OUT/'benchmark_summary.csv')
    if len(values):values.to_csv(OUT/'fold_results.csv',index=False)
    if resource_rows:pd.DataFrame(resource_rows).to_csv(OUT/'resource_usage_by_fit.csv',index=False)
    if convergences:pd.DataFrame(convergences).to_csv(OUT/'convergence_diagnostics.csv',index=False)
    if complexities:save_json(OUT/'model_complexity.json',complexities);pd.DataFrame([dict(model=r['model'],fold=r['fold'],mode=r['mode'],encoded_columns=r['encoded_columns'],details=json.dumps(r['details'])) for r in complexities]).to_csv(OUT/'model_complexity.csv',index=False)
    paired=[]
    if len(values):
        s2_rows=read(ROOT/'results/evaluations/stage4a/fold_results_shallow_4_seed42.json')
        for row in values.to_dict('records'):
            f=row['fold'];s2=next(r for r in s2_rows if r['fold']==f)
            pair=dict(model=row['model'],fold=f,delta_auc_vs_S2=row['roc_auc']-s2['roc_auc'],delta_ap_vs_S2=row['average_precision']-s2['average_precision'])
            lr=values[(values.model=='logreg')&(values.fold==f)]
            if len(lr):pair.update(delta_auc_vs_logreg=row['roc_auc']-float(lr.iloc[0].roc_auc),delta_ap_vs_logreg=row['average_precision']-float(lr.iloc[0].average_precision))
            paired.append(pair)
        pd.DataFrame(paired).to_csv(OUT/'paired_comparison.csv',index=False)
    per_algorithm=[]
    for name in ORDER:
        r=[x for x in resource_rows if x['model']==name]
        if r:
            peaks=[x['peak_combined_rss_bytes'] for x in r if x['peak_combined_rss_bytes'] is not None]
            minima=[x['minimum_available_ram_bytes'] for x in r if x['minimum_available_ram_bytes'] is not None]
            per_algorithm.append(dict(model=name,attempts=len(r),completed_fits=sum(x['status']=='complete' for x in r),
                wall_seconds=sum(x['wall_seconds'] or 0 for x in r),peak_ram_bytes=max(peaks) if peaks else None,
                minimum_available_ram_bytes=min(minima) if minima else None))
    save_json(OUT/'resource_usage.json',dict(algorithms=per_algorithm,main_attempts=len(ledger),completed_fits=sum(r['status']=='complete' for r in ledger),
        current_state=state,guards=dict(start_target_bytes=START_RAM,hard_minimum_bytes=MIN_RAM,combined_rss_max_bytes=MAX_RSS,threads=2),
        note='PeakRAM combined supervisor+worker RSS sampled0.25s; unavailable historical reference fields NR. No algorithm that did not run has invented memory/runtime.'))
    systems=[]
    s2=read(OUT/'split_verification.json');systems.append(dict(system='LightGBM S2',representation='24 original/native categories',split_seed=42,mean_cv_auc=s2['S2']['mean_fold_auc'],scope='3-fold outer CV saved'))
    systems.append(dict(system='LightGBM A1',representation='24+18 Digit-Key TE',split_seed=42,mean_cv_auc=s2['A1']['mean_fold_auc'],scope='3-fold outer CV saved'))
    cb=read(ROOT/'results/evaluations/experiment12_catboost/resumed_20261115/experiment_summary.json')['seeds']['42']['models']['catboost']
    tabm=read(ROOT/'results/evaluations/experiment13_tabm/full_cv/experiment_summary.json')['seeds']['42']['models']['D2']
    systems.append(dict(system='CatBoost+TE',representation='42 logical',split_seed=42,mean_cv_auc=cb['mean_fold_auc'],scope='Standalone saved, not A1 blend'))
    systems.append(dict(system='TabM-mini+PLE',representation='42 logical +PLE, learner average42/2909',split_seed=42,mean_cv_auc=tabm['mean_fold_auc'],scope='Standalone saved, not A1 blend'))
    e14=pd.read_csv(ROOT/'results/evaluations/experiment14_generator_te/screening_results.csv')
    for row in e14[e14.variant!='A1'].to_dict('records'):
        systems.append(dict(system='Experiment14 '+row['variant'],representation=f"{row['feature_count']} features",split_seed=42,screening_inner_J_auc=row['roc_auc'],scope='Screening only; not comparable full CV',status='screening_not_promising'))
    pd.DataFrame(systems).to_csv(OUT/'system_level_comparison.csv',index=False)
    save_json(OUT/'experiment_summary.json',dict(status=state['status'],complete_new_models=complete_models,main_attempts=len(ledger),
        main_completed_fits=sum(r['status']=='complete' for r in ledger),benchmark_records=summaries,incumbent='A1_unchanged',
        descriptive_not_model_selection=True,new_models_split_seed=42,independent_external_test=False,protocol_sha256=sha256(PROTOCOL)))
    if (OUT/'code_readiness.json').exists():
        ready=read(OUT/'code_readiness.json')
        ready.update(training_status=state['status'],main_completed_fits=sum(r['status']=='complete' for r in ledger),
            status='code_ready_training_complete' if state['status']=='complete' else 'code_ready_training_pending')
        if state['status']=='complete':ready['pending_empirical_verification']=[]
        publish(OUT/'code_readiness.json',ready)
    return summary


def plot_benchmark(summary):
    """Plot measured records only. Missing diagnostics stay absent, never filled with zero."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chart=summary[summary.mean_cv_auc.notna()].copy().reset_index(drop=True)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    specs=[('mean_cv_auc','Mean-fold ROC-AUC',1),('mean_ap','Mean-fold Average Precision',1),
        ('mean_train_val_gap','Train-validation gap (Dummy N/A)',1),('total_fit_seconds','Fit seconds (S2 historical)',1),
        (None,'Train AUC (o) vs Validation AUC (x)',1),('peak_ram_bytes','Peak RSS GiB (S2 historical scope)',1024**3)]
    for ax,(column,title,scale) in zip(axes.flat,specs):
        if column is not None:
            selected=chart[chart[column].notna()]
            ax.bar(selected.index,selected[column]/scale)
        else:
            if 'mean_train_auc' in chart:
                selected=chart[chart.mean_train_auc.notna()]
                ax.scatter(selected.index,selected.mean_train_auc,marker='o',color='tab:blue')
            ax.scatter(chart.index,chart.mean_cv_auc,marker='x',color='tab:orange')
        ax.set_title(title);ax.set_xticks(chart.index,chart.model,rotation=30,ha='right');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'benchmark_comparison.png',dpi=140);plt.close(fig)


def report():
    import nbformat
    from jupyter_client import KernelManager
    summary=collect_results();state=read(OUT/'run_state.json');resource=read(OUT/'resource_usage.json')
    complete=summary[summary.status.str.startswith('complete') & (summary.model!='lightgbm_s2_saved')]
    folds=pd.read_csv(OUT/'fold_results.csv') if (OUT/'fold_results.csv').exists() else None
    def value(v,digits=6):return 'NR' if pd.isna(v) else f'{float(v):.{digits}f}'
    text=f'''# Experiment15 — Classical Machine Learning benchmark

## A. Preflight

Đúng Python `{sys.executable}`; installed versions/imports trong environment.json, không cài packages.
Train699.960rows,24original variables:13numeric/5categorical/6boolean. Competition test không dùng.
Saved outer seed42/3folds và inner I/J giữ nguyên. S2/A1 OOF đã verify IDs/targets/folds và recompute metrics.
Previous XGBoost stage2 bị RAM guard trước fit, không phải kết quả AUC yếu.
Status hiện tại: `{state['status']}`. Protocol SHA256 `{sha256(PROTOCOL)}`.
Main fits hoàn tất: {sum(r['status']=='complete' for r in read(OUT/'fit_ledger.json'))}/18. Code readiness không đồng nghĩa với training pass.

## B. Benchmark Protocol

Dummy prior; LR C1/lbfgs/max_iter500; DT depth8/leaf100; RF250trees/depth14/leaf20/sqrt/bootstrap/n_jobs2;
XGBoost CPUhist/depth4/LR.05/cap1500/min_child_weight10/subsample.8/colsample.8/lambda5/max_bin128, learner seed42.
Không class weights/resampling/HPO. XGB inner I/J patience100, rounds=best zero-based index+1, fresh T refit no V eval_set.
LR:train-only numeric standardization+OHE ignore+boolean. Trees/RF giữ numeric scales+OHE. XGB dense float32 để giữ explicit zero semantics.
Pipeline và ColumnTransformer được serialized; preprocessing fit tách khỏi estimator để đo matrix memory/resource probe và hỗ trợ XGB inner eval_set.
Dummy được cung cấp24raw variables nhưng chỉ học training class prior. Cùng source information, không phải architecture-only comparison vì preprocessing khác nhau.

## C. Dummy và Logistic Regression

Actual results dưới đây chỉ xuất hiện khi có đủ3 valid outer folds. Dummy AUC/AP không được điền bằng expected values.
LR coefficients/n_iter/warnings lưu trong model_complexity/convergence files khi model thực thi; không đổi solver/max_iter nếu warning.

## D. Decision Tree và Random Forest

DT depth/leaves và RF tree counts/depths ghi từ fitted estimators, không suy performance từ model names.
Nếu RF bị resources chặn, giữ completed Dummy/LR/DT; không giảm sốtrees/depth để chạy bằng mọi giá.

## E. XGBoost

Dependency/API/smoke status: {json.dumps(read(OUT/'xgboost_dependency.json'),ensure_ascii=False)}.
Không GPU, không outer-V early stopping, không nâng cap1500. Dependency/resource blocker không phải AUC failure.

## F. Main Comparison

Mean-fold AUC/AP là main descriptive metrics. Pooled metrics được lưu riêng. NR nghĩa chưa có completed evaluation.
Timing mới bao gồm preprocessing và estimator fitting (XGB gồm cả inner selection+refit); S2 historical timing/RSS scope khác, không dùng để so tốc độ tuyệt đối.

|Model|Status|Original variables|Encoded columns|Mean CV AUC|Mean AP|Mean train–val gap|Fit seconds|Peak RAM GiB|Min available GiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
    for r in summary.to_dict('records'):
        text+=f"|{r['model']}|{r['status']}|24|{value(r.get('encoded_columns'),0)}|{value(r.get('mean_cv_auc'))}|{value(r.get('mean_ap'))}|{value(r.get('mean_train_val_gap'))}|{value(r.get('total_fit_seconds'),3)}|{value(r.get('peak_ram_bytes',np.nan)/1024**3 if pd.notna(r.get('peak_ram_bytes')) else np.nan,3)}|{value(r.get('minimum_available_ram_bytes',np.nan)/1024**3 if pd.notna(r.get('minimum_available_ram_bytes')) else np.nan,3)}|\n"
    if folds is not None:
        text+='\n### Fold-wise actual metrics\n\n|Model|Fold|Train AUC|Validation AUC|AP|Gap|Convergence|\n|---|---:|---:|---:|---:|---:|---|\n'
        for r in folds.to_dict('records'):text+=f"|{r['model']}|{r['fold']}|{r['train_auc']:.8f}|{r['roc_auc']:.8f}|{r['average_precision']:.8f}|{r['train_validation_gap']:.8f}|{r['convergence']}|\n"
    text+='\n## G. Overfitting\n\nTrain–validation gaps chỉ từ cùng fitted outer model. Gap có thể gồm finite-sample variation, không chứng minh causal explanation hoặc generalization ngoài synthetic dataset.\n'
    if len(complete):
        for r in complete.to_dict('records'):text+=f"\n- {r['model']}: mean train AUC {value(r.get('mean_train_auc'))}, mean validation AUC {value(r.get('mean_cv_auc'))}, gap {value(r.get('mean_train_val_gap'))}.\n"
    else:text+='\nChưa có complete new baseline; không kết luận LR underfit hoặc RF giảm variance từ tên thuật toán.\n'
    text+=f'''\n## H. Computational Efficiency

CPU2 và một fit tại một thời điểm. Start target3GiB, hard Available RAM2GiB, combined RSS3GiB, development budget3h.
Trước mỗi fit có pre_fit_probe; RF/XGB có actual full training matrix probe trước estimator fit khi được phép chạy.
Per-algorithm peak RAM/min available/wall time: {json.dumps(resource['algorithms'],ensure_ascii=False)}.
Nếu chặn trước fit, không có runtime/peak cho algorithm đó. Không tự đóng hoặc thay priority ứng dụng khác.
Worker BELOW_NORMAL priority giúp responsiveness; BLAS/OpenMP threadpool limit2. Hard failures self-exit worker và scoped cleanup.
Checkpoint/OOF hợp lệ giữ lại; resume skip verified completed folds. Không tự rerun interrupted fit hoặc tăng attempt cap.

## I. System-Level Comparison

Saved S2→A1→CatBoost/TabM trên cùng split42. A1 có42features, nên không quy toàn bộ gain cho learner family.
E14 chỉ screening I/J, không đặt J AUC vào cột full-CV AUC. Không cộng gains hoặc forecast Public AUC.
Chi tiết tại system_level_comparison.csv.

## J. Scientific Discussion

ROC-AUC đo ranking trên positive–negative pairs; AP bổ sung chất lượng positive retrieval trong dữ liệu fraud hiếm.
Predict non-fraud cho mọi row có thể đạt accuracy cao vì positive rate≈1,67%; đó không chứng minh khả năng phát hiện fraud.
Không tối ưu threshold bằng V; không chạy threshold metrics trong protocol này.
LR học decision function tuyến tính trên standardized numeric/OHE inputs; trees và ensembles có thể học nonlinearities/interactions.
Các cơ chế này là lý do kiểm tra thực nghiệm, không bảo đảm family nào thắng trên mọi dataset.
Dummy là lower-information baseline quan trọng; AP của constant predictions liên hệ prevalence nhưng actual AP vẫn được tính.
KNN không chạy: distance-based inference trên gần700krows tốn computation/memory và nhạy scaling/categorical encoding/distance metric. Không sampled KNN trial.

## K. Limitations

Fixed configurations không phải family-optimal settings. Chỉ development split42,3folds không independent datasets.
Preprocessing và computational budgets khác nhau; S2 historical timings không phản ánh concurrent workstation load hiện tại.
Không external independent test; synthetic data và repeated development use hạn chế external generalization.
Blocked/partial algorithms không được xếp hạng bằng missing AUC. Paired fold deltas descriptive, không significance claim; không bootstrap thêm.

## L. Nội dung cho báo cáo CS116

'''
    if len(complete):
        text+='Trong thí nghiệm đối chứng, các thuật toán được cung cấp cùng24biến đầu vào và đánh giá trên ba outer folds cố định của split seed42. '
        text+='; '.join(f"{r['model']} đạt mean ROC-AUC {r['mean_cv_auc']:.6f} và mean Average Precision {r['mean_ap']:.6f}" for r in complete.to_dict('records'))+'. '
        text+='LightGBM S2 reference đạt mean ROC-AUC0,946832; A1 bổ sung18Digit-Key TE đạt0,948863 trong saved evaluation. '
        text+='Chênh lệch giữa S2 và A1 cho thấy đóng góp của representation trong hệ thống hiện tại. Benchmark dùng configurations cố định và preprocessing theo từng family; các khác biệt hiệu năng không thể được quy hoàn toàn cho architecture. Các kết quả này phục vụ phân tích học thuật và không tự động thay đổi incumbent A1.\n'
    else:
        text+='Thí nghiệm đã khóa thiết kế so sánh các thuật toán trên24biến đầu vào và cùng các outer folds của split seed42. Do resource guard chưa cho phép hoàn tất các baselines mới, chưa có cơ sở thực nghiệm trong Experiment15 để xếp hạng Logistic Regression, Decision Tree, Random Forest hoặc XGBoost. Saved LightGBM S2 và A1 được trình bày như evidence lịch sử đã xác minh, không thay thế cho các kết quả benchmark còn thiếu. Resource-blocked không được diễn giải thành khả năng phân biệt kém của thuật toán.\n'
    text+=f'''\n## M. Artifact Integrity

One notebook15_classical_ml_benchmark.ipynb; Run All đọc saved artifacts, không retrain.
Existing files/models/OOF/notebooks00–14 được hash trước và verify khi seal. Protocol SHA `{sha256(PROTOCOL)}`.
Tests thực thi trong test_results.json; completed-result assertions chỉ dùng khi có corresponding actual fits.
Operational code recovery/tests trong `code_readiness.json`, `code_readiness_tests.json` và `operational_amendment_01.json`.
Scientific protocol không đổi; recovery snapshot bảo toàn toàn bộ artifacts của phiên trước.

## N. Next Step

A1 giữ nguyên incumbent dù benchmark descriptive có model khác đạt điểm cao hơn. Nếu muốn nghiên cứu challenger cần protocol riêng.
Đề xuất A1 finalist confirmation bằng3407 như milestone tiếp theo sau review; chưa tự thực hiện. Không tạo submission hoặc push GitHub.
'''
    (OUT/'analysis.md').write_text(text,encoding='utf-8');(OUT/'decision_note.md').write_text('# Academic benchmark; A1 unchanged\n\nStatus: `'+state['status']+'`.\nKhông HPO/confirmation/submission.\n',encoding='utf-8')
    # Chỉ vẽ algorithms đã có metrics; không zero-fill cho blocked models.
    if len(complete):plot_benchmark(summary)
    notebook_path=ROOT/'notebooks/15_classical_ml_benchmark.ipynb'
    existing=nbformat.read(notebook_path,as_version=4) if notebook_path.exists() else nbformat.v4.new_notebook()
    existing.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python')
    by_role={c.metadata.get('benchmark_role'):c for c in existing.cells if c.metadata.get('benchmark_role')}
    cells=[]
    def add(role,kind,source):
        cell=by_role.get(role)
        if cell is None:cell=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source)
        else:cell.source=source
        cell.metadata['benchmark_role']=role;cells.append(cell)
    add('title','markdown',f'# Experiment15 — `{state["status"]}`\n\nAcademic benchmark; A1 unchanged. Run All chỉ đọc saved artifacts. NR không phải measured AUC.')
    add('setup','code',"from pathlib import Path\nimport sys,json,pandas as pd\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment15_classical_ml'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef show_json(name):\n    p=OUT/name\n    if p.exists(): display(json.loads(p.read_text(encoding='utf-8')))\n    else: print('Chưa có completed artifact:',name)\ndef show_csv(name):\n    p=OUT/name\n    if p.exists():\n        data=pd.read_csv(p);display(data.astype(object).where(pd.notna(data),'NR'))\n    else: print('Chưa có completed results:',name)\nprint('Saved artifacts only;0 model fits')")
    sections=[('Introduction và research questions','benchmark_protocol.json'),('Dataset overview','feature_schema.json'),('Fraud class imbalance','feature_schema.json'),
        ('Experimental design','benchmark_protocol.json'),('Saved CV splits','split_verification.json'),('Shared input information','feature_schema.json'),
        ('Preprocessing by family','preprocessing_protocol.json'),('Dummy classifier','dummy'),('Logistic Regression','logreg'),
        ('Decision Tree','decision_tree'),('Random Forest','random_forest'),('XGBoost','xgboost'),('LightGBM S2 reference','split_verification.json'),
        ('Main benchmark table','benchmark_summary.csv'),('ROC-AUC comparison','benchmark_summary.csv'),('Average Precision comparison','benchmark_summary.csv'),
        ('Overfitting analysis','fold_results.csv'),('Training time và resources','resource_usage.json'),('Model complexity','model_complexity.csv'),
        ('Class imbalance discussion','feature_schema.json'),('System-level comparison','system_level_comparison.csv'),('Why Digit-Key TE matters','system_level_comparison.csv'),
        ('Limitations','benchmark_protocol.json'),('Final model justification','experiment_summary.json'),('Conclusions for CS116','run_state.json')]
    for i,(title,file) in enumerate(sections,1):
        add(f'h{i}','markdown',f'## {i}. {title}')
        if file in ORDER:
            code=f"table=pd.read_csv(OUT/'benchmark_summary.csv')\nrow=table.loc[table.model=={file!r}]\ndisplay(row.astype(object).where(pd.notna(row),'NR'))"
        elif file.endswith('.csv'):code=f'show_csv({file!r})'
        else:code=f'show_json({file!r})'
        add(f'c{i}','code',code)
    add('discussion','markdown','### Discussion và limitations\n\nAccuracy cao có thể chỉ phản ánh fraud prevalence thấp. ROC-AUC/AP cần được đọc cùng overfitting và compute cost. Không threshold tuning. KNN không chạy do distance-based inference cost và sensitivity với scaling/encoding. Cùng24variables nhưng preprocessing khác theo family, không architecture-only comparison. Fixed settings không phải HPO optimum. S2 resources là historical scope. Resource-blocked không phải AUC failure; A1 unchanged, chưa3407/submission.')
    readiness=read(OUT/'code_readiness.json') if (OUT/'code_readiness.json').exists() else {}
    add('code_readiness','markdown','### Code readiness\n\n'+str(readiness.get('status','Code implemented; training status is reported separately.'))+'\n\nXem `code_readiness.json` và `code_readiness_tests.json`. Chưa có main fits thì không có empirical ROC-AUC/AP hay resource profile mới.')
    add('figures','code',"from IPython.display import Image,display\np=OUT/'benchmark_comparison.png'\nif p.exists(): display(Image(filename=str(p)))\nelse: print('Không vẽ comparison chart khi chưa có complete new baselines.')")
    existing.cells=cells;nbformat.validate(existing);nbformat.write(existing,notebook_path)
    for cell in existing.cells:
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'];client=None;executed=0;errors=[]
    with (OUT/'notebook_kernel.log').open('w',encoding='utf-8') as log:
        try:
            km.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for c in existing.cells:
                if c.cell_type!='code':continue
                c.outputs=[]
                def capture(m):
                    if m['header']['msg_type'] in ['stream','display_data','execute_result','error']:c.outputs.append(nbformat.v4.output_from_msg(m))
                reply=client.execute_interactive(c.source,timeout=120,output_hook=capture);c.execution_count=reply['content']['execution_count'];executed+=1
                if reply['content']['status']!='ok':errors.append(reply['content']);break
        except Exception as exc:
            errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client is not None:client.stop_channels()
    nbformat.validate(existing);nbformat.write(existing,notebook_path)
    save_json(OUT/'notebook_execution.json',dict(passed=not errors,code_cells_executed=executed,errors=errors,kernel_python=sys.executable,model_fits=0,package_installs=0,one_notebook=True));assert not errors
    before=read(OUT/'input_manifest.json');changed=[p for p,h in before.items() if not(ROOT/p).exists() or sha256(ROOT/p)!=h]
    save_json(OUT/'artifact_integrity.json',dict(passed=not changed,prior_files_checked=len(before),changed=changed,all_notebooks00_14_preserved=True));assert not changed,changed
    files=[q for q in OUT.rglob('*') if q.is_file() and q not in [OUT/'artifact_manifest.json',OUT/'files_created.md',OUT/'runner.lock']]+[notebook_path,ROOT/'scripts/run_classical_ml_benchmark.py',ROOT/'src/classical_ml_preprocessing.py',ROOT/'tests/test_classical_ml_benchmark.py',ROOT/'tests/test_classical_ml_recovery.py']
    (OUT/'files_created.md').write_text('# Experiment15 files\n\n'+'\n'.join('- `'+str(q.relative_to(ROOT))+'`' for q in files)+'\n',encoding='utf-8');files.append(OUT/'files_created.md')
    manifest={str(q.relative_to(ROOT)):sha256(q) for q in files};save_json(OUT/'artifact_manifest.json',manifest)
    assert all(sha256(ROOT/p)==h for p,h in manifest.items())
    print('Notebook executed',executed,'status',state['status'],'complete models',complete.model.tolist(),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser()
    for flag in ['preflight','run','report']:parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--smoke-worker',type=Path,help=argparse.SUPPRESS);args=parser.parse_args(argv)
    if args.worker:worker(args.worker);return
    if args.smoke_worker:smoke_worker(args.smoke_worker);return
    if not any([args.preflight,args.run,args.report]):parser.error('Specify --preflight, --run or --report')
    with SessionLock():
        if args.preflight:preflight()
        if args.run:
            try:run()
            finally:report()  # Also rebuild partial results after a safe resource stop.
        elif args.report:report()  # Saved artifacts only; never calls run/worker/factory.


if __name__=='__main__':main()
