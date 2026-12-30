"""E20 fixed Plain/Joint GLM contrasts, conditional external-margin LightGBM, saved nested CV."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[name]='2'
import sys,json,argparse,time,threading,traceback,gc,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,joblib,psutil,lightgbm as lgb
from threadpoolctl import threadpool_limits,threadpool_info
from src.common import ROOT,sha256,load_config,fit_schema
from src.plain_joint_glm import REGISTRY,NAMES,TE_NAMES,ARMS,LOG_COLUMNS,crossfit,SparseDesign,model_parameters,select_glm,fixed_ensemble
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL,native_frame
from src.digit_key_target_encoder import index_hash,FEATURE_NAMES,SOURCE_COLUMNS
from src.glm_initialized_lightgbm import FEATURES,GLM_CONFIGS,fit_glm,probability,reconstruct,distribution,matrix_info,correction_diagnostics
from src.shallow_training import convergence,inspect_model
from src.public_methods_math import align_oof,verify_splits,metrics
from src.xgboost_digit_te import gate,correlation,pair_disagreements,scores
from scripts.run_tabm_pilot import cv_splits,cv_validate_a1,supervise_pilot
from scripts.run_classical_ml_benchmark import atomic_model,atomic_csv,worker_watchdog,telemetry_records
from scripts.catboost_process_tree_watchdog import safe_publish_json

OUT=ROOT/'results/evaluations/experiment20_plain_joint_glm';PROTOCOL=OUT/'frozen_protocol.json';E18=ROOT/'results/evaluations/experiment18_glm_initialized_lightgbm';P10=ROOT/'configs/experiment10_digit_te_protocol.json'
START=3*1024**3;MIN=2*1024**3;RSS=3*1024**3;BUDGET=10800;_CHECKED={}


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def publish(p,v):safe_publish_json(p,v)
def checked(path,expected):
    path=Path(path);s=path.stat();key=(s.st_size,s.st_mtime_ns,expected)
    if _CHECKED.get(str(path))!=key:assert sha256(path)==expected,str(path);assert (path.stat().st_size,path.stat().st_mtime_ns)==key[:2];_CHECKED[str(path)]=key
def sample():return dict(time_unix=time.time(),rss_bytes=psutil.Process().memory_info().rss,available_ram_bytes=psutil.virtual_memory().available)
def memory_reason(s,start=False):
    if s['available_ram_bytes']<(START if start else MIN):return 'Available RAM <3GiB start target' if start else 'Available RAM <2GiB hard guard'
    if s['rss_bytes']>RSS:return 'RSS >3GiB hard guard'
    return None
def state(status,**extra):publish(OUT/'run_state.json',dict(status=status,code_complete=True,experiment_complete=False,**extra))


class Lock:
    def __enter__(self):
        import msvcrt
        OUT.mkdir(parents=True,exist_ok=True);self.f=(OUT/'runner.lock').open('a+b');self.f.seek(0,2)
        if not self.f.tell():self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:self.f.close();raise RuntimeError('E20 already running')
        return self
    def __exit__(self,*args):
        import msvcrt
        self.f.seek(0);msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1);self.f.close()


def verify():
    load_config();checked(PROTOCOL,read(OUT/'protocol_manifest.json')['sha256']);p=read(PROTOCOL);assert p['arms']==ARMS and p['registry']==REGISTRY and p['booster_parameters']==read(P10)['parameters'];assert p['resources']==dict(threads=2,start=START,minimum=MIN,combined_rss=RSS,active_worker_seconds=BUDGET)
    sources=dict(p['sources']);amendment=OUT/'memory_operational_amendment_01.json'
    if amendment.exists():
        import ast
        a=read(amendment);checked(amendment,read(OUT/'memory_operational_amendment_manifest.json')['sha256']);assert a['protocol_sha256']==sha256(PROTOCOL) and a['scientific_parameters_changed'] is False and a['main_estimator_fits_before_amendment']==10 and a['automatic_main_retry'] is False
        for n,h in a['sources'].items():
            archived=ROOT/a['archived_sources'][n]['path'];checked(archived,sources[n])
            recovery=OUT/'recovery_operational_amendment_02.json';target=ROOT/n
            if recovery.exists() and n in read(recovery)['sources']:target=ROOT/read(recovery)['archived_sources'][n]['path'];checked(target,h)
            old,new=[ast.parse(q.read_text(encoding='utf8')) for q in [archived,target]]
            if n=='scripts/run_plain_joint_glm.py':
                def protected(tree):return [ast.dump(v,include_attributes=False) for v in tree.body if not isinstance(v,ast.FunctionDef) or v.name!='verify']
                assert protected(old)==protected(new),'Training/splits/selection/gates/guards changed'
            elif n=='src/plain_joint_glm.py':
                def protected(tree):
                    result=[]
                    for v in tree.body:
                        if isinstance(v,ast.ClassDef) and v.name=='SparseDesign':
                            v.body=[m for m in v.body if not isinstance(m,ast.FunctionDef) or m.name not in ['transform','_transform_chunk']]
                        result.append(ast.dump(v,include_attributes=False))
                    return result
                # Compare independent parses because protected() removes only assembly methods.
                assert protected(ast.parse(archived.read_text(encoding='utf8')))==protected(ast.parse((ROOT/n).read_text(encoding='utf8'))),'Scientific feature definitions/scalers/configurations changed'
                old_transform=next(m for v in old.body if isinstance(v,ast.ClassDef) and v.name=='SparseDesign' for m in v.body if isinstance(m,ast.FunctionDef) and m.name=='transform');chunk=next(m for v in new.body if isinstance(v,ast.ClassDef) and v.name=='SparseDesign' for m in v.body if isinstance(m,ast.FunctionDef) and m.name=='_transform_chunk');old_transform.name='_transform_chunk';assert ast.dump(old_transform,include_attributes=False)==ast.dump(chunk,include_attributes=False),'Per-row matrix values changed'
            else:assert n=='tests/test_plain_joint_glm.py'
            sources[n]=h
    recovery=OUT/'recovery_operational_amendment_02.json'
    if recovery.exists():
        import ast
        a=read(recovery);checked(recovery,read(OUT/'recovery_operational_amendment_manifest.json')['sha256']);assert a['protocol_sha256']==sha256(PROTOCOL) and a['scientific_parameters_changed'] is False and a['main_estimator_fits_before_recovery']==10
        for n,h in a['sources'].items():
            archived=ROOT/a['archived_sources'][n]['path'];checked(archived,sources[n]);old,new=[ast.parse(q.read_text(encoding='utf8')) for q in [archived,ROOT/n]]
            if n=='scripts/run_plain_joint_glm.py':
                allowed=set(a['allowed_operational_functions'])
                def protected(tree):return [ast.dump(v,include_attributes=False) for v in tree.body if not isinstance(v,ast.FunctionDef) or v.name not in allowed]
                assert protected(old)==protected(new),'Scientific functions/configuration changed during recovery'
                def fits(tree):return [ast.dump(v,include_attributes=False) for v in ast.walk(tree) if isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr in ['fit','decision_function','predict_proba']]
                assert fits(next(v for v in old.body if isinstance(v,ast.FunctionDef) and v.name=='worker'))==fits(next(v for v in new.body if isinstance(v,ast.FunctionDef) and v.name=='worker')),'Learner fitting/inference calls changed'
                def bootstrap_prefix(tree):
                    fn=next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='analysis_worker');i=next(i for i,v in enumerate(fn.body) if isinstance(v,ast.For) and isinstance(v.iter,ast.List) and [getattr(x,'value',None) for x in v.iter.elts]==[0,1,2,3]);return [ast.dump(v,include_attributes=False) for v in fn.body[:i]]
                assert bootstrap_prefix(old)==bootstrap_prefix(new),'Frozen bootstrap/statistical procedure changed'
            else:assert n in ['src/plain_joint_reporting.py','tests/test_plain_joint_glm.py']
            sources[n]=h
        for n,h in a['immutable_inputs'].items():checked(ROOT/n,h)
    for n,h in {**sources,**p['inputs']}.items():checked(ROOT/n,h)
    for n,v in p['versions'].items():assert metadata.version(n)==v
    if (OUT/'selected_glm.json').exists():
        checked(OUT/'selected_glm.json',read(OUT/'selected_glm_manifest.json')['sha256']);choice=read(OUT/'selected_glm.json');assert choice['protocol_sha256']==sha256(PROTOCOL) and choice['arm_config']==ARMS[choice['recipe']]
    assert read(OUT/'test_results.json')['passed'] and read(OUT/'init_score_parity.json')['passed'];return p


def reference_checkpoint(folder,seed,fold,phase,arm,truth):
    m=read(folder/'complete.json');j=read(folder/'job.json');assert m['job_sha256']==sha256(folder/'job.json') and m['arm']==arm and m['seed']==seed and m['fold']==fold and m['phase']==phase and m['converged']
    for role in ['training','validation']:assert m[f'{role}_index_sha256']==index_hash(cv_splits(seed)[f'{phase}_{"train" if role=="training" else "valid"}_{fold}'])
    for n,h in m['files'].items():checked(folder/n,h)
    checked(ROOT/m['cache']/'complete.json',m['cache_sha256']);cache=ROOT/m['cache'];c=read(cache/'complete.json')
    for n,h in c['files'].items():checked(cache/n,h)
    proof=read(cache/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder']
    if phase=='outer':assert not m['validation_labels_available'] and not m['outer_eval_set_used']
    assert m['parameters']==(GLM_CONFIGS['B2'] if arm=='B2' else read(P10)['parameters'])
    if arm=='B3':
        glmfolder=ROOT/j['glm_folder'];checked(glmfolder/'complete.json',m['glm_checkpoint_sha256']);gm=read(glmfolder/'complete.json');assert gm['arm']=='B2' and gm['converged'] and gm['training_index_sha256']==m['training_index_sha256']
    vi=cv_splits(seed)[f'{phase}_valid_{fold}'];pred=np.load(folder/'prediction.npy');assert pred.shape==(len(vi),) and np.isfinite(pred).all();met=metrics(truth.is_fraud.to_numpy()[vi],pred)
    if phase=='inner':assert abs(met['roc_auc']-m['roc_auc'])<1e-12
    return dict(folder=str(folder.relative_to(ROOT)),metadata_sha256=sha256(folder/'complete.json'),cache=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),**met,converged=True,train_auc=m['train_auc'])


def preflight():
    if PROTOCOL.exists():verify();return True
    load_config();OUT.mkdir(parents=True,exist_ok=True);truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);assert len(truth)==699960 and truth.id.is_unique and set(truth.is_fraud)=={0,1};p10=read(P10);refs={};inputs=[str(P10.relative_to(ROOT)),'data/raw/train.csv','results/evaluations/stage2/cv_splits.npz','results/evaluations/stage3a/cv_splits_seed2026.npz',str((E18/'frozen_protocol.json').relative_to(ROOT))];splits={}
    for seed in [42,2026]:
        s=cv_splits(seed);verify_splits(s,p10['split_hashes'][str(seed)],len(truth));cv_validate_a1(seed,truth);splits[str(seed)]=p10['split_hashes'][str(seed)]
        for arm in ['B2','B3']:
            path=E18/f'oof_{arm}_seed{seed}.csv';frame=align_oof(pd.read_csv(path),truth,s,seed);inputs.append(str(path.relative_to(ROOT)))
            for f in [1,2,3]:
                for phase in ['inner','outer']:
                    folder=E18/'fits'/f'{arm}_seed{seed}_fold{f}_{phase}_attempt1';ref=reference_checkpoint(folder,seed,f,phase,arm,truth);refs[f'{arm}_{seed}_{f}_{phase}']=ref;m=read(folder/'complete.json');cache=ROOT/ref['cache'];cm=read(cache/'complete.json');inputs +=[str((folder/n).relative_to(ROOT)) for n in ['job.json','complete.json',*m['files']]]+[str((cache/n).relative_to(ROOT)) for n in ['complete.json',*cm['files']]]
                    if phase=='outer':np.testing.assert_allclose(frame.prediction.to_numpy()[s[f'outer_valid_{f}']],np.load(folder/'prediction.npy'),rtol=0,atol=2e-16)
        inputs.append(f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv')
    from scripts.run_per_value_hierarchical_te import verify_control
    a1=verify_control(truth);refs['A1_inner']=a1
    inputs +=[str((ROOT/a1['folder']/n).relative_to(ROOT)) for n in ['complete.json','prediction.npy']]
    # Domain checks use training data only, no labels or test distribution. Invalid log1p
    # domains are a protocol conflict, not silently clipped/signed-logged.
    bounds={}
    for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=LOG_COLUMNS,chunksize=50000):
        for c in LOG_COLUMNS:bounds[c]=min(bounds.get(c,float('inf')),float(chunk[c].min()))
    if any(v<=-1 for v in bounds.values()):raise ValueError('protocol_conflict: invalid log1p domain '+str(bounds))
    publish(OUT/'reference_verification.json',refs);publish(OUT/'split_verification.json',dict(passed=True,saved=splits,rows=699960,saved_inner_row_order_preserved=True));publish(OUT/'domain_validation.json',dict(minima=bounds,domain='x > -1',passed=True));atomic_csv(pd.DataFrame(REGISTRY),OUT/'feature_registry.csv');atomic_csv(pd.DataFrame([dict(arm=a,**c) for a,c in ARMS.items()]),OUT/'glm_arm_registry.csv')
    versions={n:metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','lightgbm','joblib','psutil','threadpoolctl']};publish(OUT/'environment.json',dict(python=sys.executable,versions=versions,resources=sample(),no_install=True))
    if memory_reason(sample()):state('code_ready_training_pending',reason='RAM below2GiB for correctness preflight');return False
    import unittest
    from tests.test_glm_initialized_lightgbm import init_score_probe
    publish(OUT/'init_score_parity.json',init_score_probe())
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf8') as log:result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_plain_joint_glm','tests.test_per_value_hierarchical_te.EncoderTests']))
    publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],main_fits=0));assert result.wasSuccessful()
    inputs +=[str((OUT/n).relative_to(ROOT)) for n in ['reference_verification.json','domain_validation.json','feature_registry.csv','glm_arm_registry.csv']]
    inputs +=['references/public_s6e11/credit-card-fraud-lb-0-9542-shallow-tree-stack.ipynb','references/public_s6e11/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298.ipynb']
    sources=['scripts/run_plain_joint_glm.py','src/plain_joint_glm.py','src/plain_joint_reporting.py','tests/test_plain_joint_glm.py','src/glm_initialized_lightgbm.py','src/per_value_hierarchical_te.py','src/digit_key_target_encoder.py','src/public_methods_math.py','src/xgboost_digit_te.py','src/catboost_digit_te.py','src/common.py','src/shallow_training.py','scripts/run_tabm_pilot.py','scripts/run_classical_ml_benchmark.py','scripts/catboost_process_tree_watchdog.py','scripts/run_per_value_hierarchical_te.py']
    p=dict(experiment=20,arms=ARMS,registry=REGISTRY,encoder=dict(folds=5,seed=731,smoothing=[20,50],key_precision='float64 before any conversion',prior='complement only',reference='preserve saved unsorted I/T indices',dedup='identical source+formula only; observed coincidence not equivalence'),solver='lbfgs same E18 sparse L2 default, max3000 tol1e-6; no adaptive solver/config changes',
        screening=dict(seed=42,fold=1,phase='inner',G0='verified E18 B2',selection='Highest converged AUC; within <1e-4 prefer simpler G1/G2/G3/G4/G5 then memory/time',glm_pilot_eligibility='selected valid GLM ROC-AUC > G0',booster_promotion='GB-B3>0 OR E20-R-B3>0, valid convergence'),
        booster_parameters=p10['parameters'],tree_inputs=FEATURES,tree_encoding='Read-only own E18 exact A1 m20 cache, verified same I/J or T/V; no expanded TE tree features',init_score='in-sample permitted I/T GLM margins; J/V held-out; explicit expit(GLM+rawcorrection)',patience=200,
        ensemble=dict(name='E20-R',formula='expit(.75*logit(B3)+.25*logit(selected_GLM))',clip=1e-6,boosted_member_substitution=False),full_cv=dict(seeds=[42,2026],folds=[1,2,3],selected_only=True,screen_reuse=True),
        gate=dict(reference='B3',mean_delta=.0005,positive_folds=2,worst_delta=-.001,valid=True),weak_gate='fixed E20-R mean delta>0 each seed, >=2positivefolds each, worst>=-.001, correctness/convergence valid',
        bootstrap=dict(finalists=['GB','E20-R'],replicates=1000,rng=200731,strata='fold,target within seed',selection_bias_corrected=False),diversity=dict(pairs_per_fold=200000,chunk=50000,rng='20731+seed*10+fold'),
        fit_budget=dict(maximum_logical_GLM_fits=16,maximum_logical_booster_fits=12,maximum_attempts_each=2,automatic_retry=False,notes='G1..G5 screen5; selected inner reused, other11 selected GLM fits; all12 booster fits includes pilot'),resources=dict(threads=2,start=START,minimum=MIN,combined_rss=RSS,active_worker_seconds=BUDGET),versions=versions,public_incumbent=dict(arm='B3',auc=.95047,source='user-reported'),no=['seed3407','test inference','submission','HPO','external predictions','E21 execution'],inputs={n:sha256(ROOT/n) for n in dict.fromkeys(inputs)},sources={n:sha256(ROOT/n) for n in sources})
    publish(PROTOCOL,p);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)));save_ledger([]);state('code_ready_training_pending',preflight_passed=True);print('Frozen E20',sha256(PROTOCOL),flush=True);return True


def phase_cache(j,check):
    arm=j['recipe'];m=ARMS[arm]['smoothing'];seed,fold,phase=j['seed'],j['fold'],j['phase'];s=cv_splits(seed);ti,vi=[s[f'{phase}_{role}_{fold}'] for role in ['train','valid']];folder=OUT/'encoding'/f'seed{seed}_fold{fold}_{phase}_m{m}';folder.mkdir(parents=True,exist_ok=True)
    identity=dict(data=read(PROTOCOL)['inputs']['data/raw/train.csv'],protocol=sha256(PROTOCOL),seed=seed,fold=fold,phase=phase,training_hash=index_hash(ti),validation_hash=index_hash(vi),registry=NAMES,smoothing=m,CFseed=731,validation_labels_stored=phase=='inner')
    if (folder/'complete.json').exists():
        c=read(folder/'complete.json');assert c['identity']==identity
        for n,h in c['files'].items():check();checked(folder/n,h)
        return (*joblib.load(folder/'data.joblib',mmap_mode='r'),folder)
    check();raw=pd.read_csv(ROOT/'data/raw/train.csv',usecols=ORIGINAL);a,b=raw.iloc[ti],raw.iloc[vi];del raw;needed=np.union1d(ti,vi) if phase=='inner' else ti;parts=[]
    for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud'],chunksize=50000):check();parts.append(chunk.loc[chunk.index.isin(needed)])
    labels=pd.concat(parts);yt=labels.loc[ti,'is_fraud'].to_numpy(np.uint8);yv=labels.loc[vi,'is_fraud'].to_numpy(np.uint8) if phase=='inner' else None;del parts,labels,chunk
    ta,tb,encoder,diag,proof,assign=crossfit(a,yt,b,ti,vi,m,check=check,reference_indices=ti)
    if m==20:
        # The 18 shared keys are numerically identical to A1, but remain E20-owned maps.
        ref=read(OUT/'reference_verification.json')[f'B2_{seed}_{fold}_{phase}'];oa,ob,oy,ov=joblib.load(ROOT/ref['cache']/'data.joblib',mmap_mode='r');np.testing.assert_array_equal(yt,oy)
        for oldname in FEATURE_NAMES:
            source,kind=oldname[len('digit_te__'):].rsplit('__',1);col=NAMES.index(f'digit__{source}__{kind}');np.testing.assert_array_equal(ta[:,col],oa[oldname]);np.testing.assert_array_equal(tb[:,col],ob[oldname])
        publish(folder/'legacy_parity.json',dict(passed=True,shared_groups=18,maximum_difference=0.));del oa,ob,oy,ov;gc.collect()
    check();atomic_model(folder/'data.joblib',(a,b,yt,yv,ta,tb));atomic_model(folder/'encoder.joblib',encoder);atomic_model(folder/'raw_probe.joblib',b.iloc[:1000].copy());np.save(folder/'encoder_folds.npy',assign);publish(folder/'integrity.json',dict(proof,outer_validation_labels_stored=False));atomic_csv(pd.DataFrame(diag),folder/'diagnostics.csv');names=['data.joblib','encoder.joblib','raw_probe.joblib','encoder_folds.npy','integrity.json','diagnostics.csv']+(['legacy_parity.json'] if m==20 else []);publish(folder/'complete.json',dict(identity=identity,files={n:sha256(folder/n) for n in names}));return a,b,yt,yv,ta,tb,folder


def checkpoint(folder):
    p=verify();m=read(folder/'complete.json');j=read(folder/'job.json');assert m['protocol_sha256']==sha256(PROTOCOL) and m['job_sha256']==sha256(folder/'job.json')
    for n in ['fit_id','arm','recipe','seed','fold','phase']:assert m[n]==j[n]
    if 'selected_config_sha256' in j:checked(OUT/'selected_glm.json',j['selected_config_sha256']);assert j['recipe']==read(OUT/'selected_glm.json')['recipe']
    required={'prediction.npy','valid_margin.npy'}|({'glm.joblib','train_margin.npy','preprocessing.json','matrix_probe.json','glm_diagnostics.json','coefficients.csv'} if j['arm']=='GLM' else {'booster.txt','correction_margin.npy','correction_diagnostics.json','feature_importance.json'})
    if j['arm']=='GB' and j['phase']=='inner':required.add('curve.json')
    assert required.issubset(m['files'])
    for n,h in m['files'].items():checked(folder/n,h)
    s=cv_splits(j['seed'])
    for role in ['training','validation']:assert m[f'{role}_hash']==index_hash(s[f'{j["phase"]}_{"train" if role=="training" else "valid"}_{j["fold"]}'])
    cache=ROOT/m['cache'];checked(cache/'complete.json',m['cache_sha256']);c=read(cache/'complete.json');assert c['identity']['protocol']==sha256(PROTOCOL) and c['identity']['smoothing']==ARMS[j['recipe']]['smoothing'] and c['identity']['training_hash']==m['training_hash'] and c['identity']['validation_hash']==m['validation_hash']
    for n,h in c['files'].items():checked(cache/n,h)
    proof=read(cache/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder']
    if j['phase']=='outer':assert not m['validation_labels_available'] and not m['outer_eval_set_used']
    a=np.load(folder/'prediction.npy',mmap_mode='r');z=np.load(folder/'valid_margin.npy',mmap_mode='r');assert len(a)==m['validation_rows'] and np.isfinite(z).all();np.testing.assert_allclose(a,probability(z),rtol=0,atol=1e-15)
    if j['arm']=='GB':
        checked(ROOT/j['glm_folder']/'complete.json',m['glm_checkpoint_sha256']);gm=read(ROOT/j['glm_folder']/'complete.json');assert gm['converged'] and gm['recipe']==j['recipe'] and gm['training_hash']==m['training_hash'] and gm['validation_hash']==m['validation_hash'];assert m['parameters']==p['booster_parameters']
        if j['phase']=='outer':assert m['rounds']==j['rounds']==m['complexity']['tree_count']
    else:assert m['parameters']==model_parameters(j['recipe'])
    return m


def csr_storage(x):
    def owner_bytes(a):
        seen=set()
        while isinstance(getattr(a,'base',None),np.ndarray) and id(a.base) not in seen:seen.add(id(a));a=a.base
        return int(a.nbytes)
    return dict(matrix_info(x),backing_buffer_bytes=sum(owner_bytes(a) for a in [x.data,x.indices,x.indptr]),index_dtype=str(x.indices.dtype))


def worker(path):
    p=verify();j=read(path);folder=Path(j['folder']);assert folder.parent==OUT/'fits' and j['seed'] in [42,2026] and j['fold'] in [1,2,3] and j['protocol_sha256']==sha256(PROTOCOL);j['worker_started_unix']=time.time();stop=threading.Event()
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    monitor=threading.Thread(target=worker_watchdog,args=(j,folder,stop),daemon=True);monitor.start()
    def check():
        if not monitor.is_alive():raise RuntimeError('Watchdog died')
        reason=memory_reason(sample())
        if reason:raise MemoryError(reason)
    try:
        with threadpool_limits(limits=2):
            if j['arm']=='analysis':analysis_worker(j,check);publish(folder/'complete.json',dict(analysis=True,estimator_fits=0));return
            preprocessing_started=time.perf_counter();events=[]
            def mark(name,**details):
                events.append(dict(step=name,elapsed_seconds=time.perf_counter()-preprocessing_started,**sample(),**details));publish(folder/'preprocessing_trace.json',events)
            mark('preprocessing_start')
            inner=j['phase']=='inner';s=cv_splits(j['seed']);ti,vi=[s[f'{j["phase"]}_{role}_{j["fold"]}'] for role in ['train','valid']]
            if j['arm']=='GLM':
                raw,valid,yt,yv,ta,tb,cache=phase_cache(j,check);assert (yv is not None)==inner;mark('encoding_cache_loaded');d=SparseDesign(j['recipe']).fit(raw,ta,check);mark('preprocessor_fitted');a=d.transform(raw,ta,check);mark('training_CSR_complete',matrix=csr_storage(a));b=d.transform(valid,tb,check);mark('validation_CSR_complete',matrix=csr_storage(b));preprocessing_seconds=time.perf_counter()-preprocessing_started;publish(folder/'preprocessing.json',d.metadata());publish(folder/'matrix_probe.json',dict(training=matrix_info(a),validation=matrix_info(b),training_buffers=csr_storage(a),validation_buffers=csr_storage(b),preprocessing_seconds=preprocessing_seconds,resources=sample()))
                if j.get('matrix_probe_only'):
                    for frame,te,matrix in [(raw,ta,a),(valid,tb,b)]:
                        legacy=d._transform_chunk(frame.iloc[:1000],te[:1000],check);current=matrix[:1000]
                        for x,y in [(legacy.data,current.data),(legacy.indices,current.indices),(legacy.indptr,current.indptr)]:np.testing.assert_array_equal(x,y)
                    check();publish(folder/'complete.json',dict(memory_probe=True,estimator_fits=0,protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(path),cache=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),training_hash=index_hash(ti),validation_hash=index_hash(vi),matrix_parity=True,preprocessing_seconds=preprocessing_seconds,training=csr_storage(a),validation=csr_storage(b),files={n:sha256(folder/n) for n in ['preprocessing.json','matrix_probe.json','preprocessing_trace.json']}));print('Full-size CSR probe complete; no estimator fit',flush=True);return
                check();publish(folder/'estimator_fit_started.json',dict(time_unix=time.time()));model,fit=fit_glm(a,yt,model_parameters(j['recipe']));check();za=model.decision_function(a);zv=model.decision_function(b);pred=probability(zv);np.testing.assert_allclose(pred,model.predict_proba(b)[:,1],rtol=0,atol=1e-15);atomic_model(folder/'glm.joblib',(d,model));np.save(folder/'train_margin.npy',za)
                ld,lm=joblib.load(folder/'glm.joblib');encoder=joblib.load(cache/'encoder.joblib');probe=valid.iloc[:1000];q=lm.decision_function(ld.transform(probe,encoder.transform(probe)));parity=float(np.max(np.abs(q-zv[:len(q)])));assert parity<=1e-12
                diagnostic=dict(training=distribution(za,yt),validation=distribution(zv,yv),mean_logit_shift=float(zv.mean()-za.mean()),std_ratio=float(zv.std()/za.std()),train_auc=metrics(yt,probability(za))['roc_auc'],train_logits_kind='in-sample on permitted I/T; not OOF',**fit)
                if inner:diagnostic.update(**metrics(yv,pred),train_validation_gap=diagnostic['train_auc']-metrics(yv,pred)['roc_auc'])
                publish(folder/'glm_diagnostics.json',diagnostic);atomic_csv(pd.DataFrame(dict(feature=d.names,coefficient=model.coef_[0],absolute_coefficient=np.abs(model.coef_[0]))),folder/'coefficients.csv');extra=dict(fit,parameters=model_parameters(j['recipe']),train_auc=diagnostic['train_auc'],matrix=matrix_info(a),reload_margin_error=parity)
                if inner:extra.update(**metrics(yv,pred))
                names=['glm.joblib','train_margin.npy','preprocessing.json','matrix_probe.json','glm_diagnostics.json','coefficients.csv','preprocessing_trace.json'];extra['preprocessing_seconds']=preprocessing_seconds
            else:
                assert j['arm']=='GB';glmfolder=ROOT/j['glm_folder'];gm=checkpoint(glmfolder);assert gm['recipe']==j['recipe'] and gm['phase']==j['phase'] and gm['seed']==j['seed'] and gm['fold']==j['fold'] and gm['converged'];cache=ROOT/gm['cache'];ref=read(OUT/'reference_verification.json')[f'B2_{j["seed"]}_{j["fold"]}_{j["phase"]}'];treecache=ROOT/ref['cache'];checked(treecache/'complete.json',ref['cache_sha256']);tx,vx,yt,yv=joblib.load(treecache/'data.joblib',mmap_mode='r');assert (yv is not None)==inner and tx.columns.tolist()==FEATURES and vx.columns.tolist()==FEATURES
                schema=read(treecache/'schema.json');a,b=native_frame(tx,schema),native_frame(vx,schema);za=np.load(glmfolder/'train_margin.npy');zv=np.load(glmfolder/'valid_margin.npy');assert len(za)==len(ti) and len(zv)==len(vi);params=dict(p['booster_parameters']);history={};stopping={'stop_at':None}
                def guard(env):
                    if env.iteration%25==0:check()
                guard.order=5;guard.before_iteration=True;callbacks=[guard]
                if inner:
                    es=lgb.early_stopping(200,first_metric_only=True,verbose=False)
                    def tracked(env):
                        try:es(env)
                        except lgb.callback.EarlyStopException:stopping['stop_at']=env.iteration+1;raise
                    tracked.order=es.order;tracked.before_iteration=es.before_iteration;callbacks +=[lgb.record_evaluation(history),tracked]
                else:params['n_estimators']=j['rounds']
                kwargs=dict(init_score=za,categorical_feature=list(schema['categories']),callbacks=callbacks)
                if inner:kwargs.update(eval_X=b,eval_y=yv,eval_init_score=[zv],eval_metric='auc')
                model=lgb.LGBMClassifier(**params);check();mark('booster_preprocessing_complete');preprocessing_seconds=time.perf_counter()-preprocessing_started;publish(folder/'estimator_fit_started.json',dict(time_unix=time.time()));start=time.perf_counter();model.fit(a,yt,**kwargs);seconds=time.perf_counter()-start;check();rounds=int(model.best_iteration_) if inner else j['rounds'];raw_correction=model.booster_.predict(b,raw_score=True,num_threads=2);zv,pred=reconstruct(zv,raw_correction);tr=model.booster_.predict(a,raw_score=True,num_threads=2);train_auc=metrics(yt,probability(za+tr))['roc_auc'];np.save(folder/'correction_margin.npy',raw_correction);model.booster_.save_model(str(folder/'booster.txt'));loaded=lgb.Booster(model_file=str(folder/'booster.txt'))
                design,glm=joblib.load(glmfolder/'glm.joblib');rawprobe=joblib.load(cache/'raw_probe.joblib');wide=joblib.load(cache/'encoder.joblib');tree_encoder=joblib.load(treecache/'encoder.joblib');fresh_tree=tree_encoder.transform(rawprobe)
                for c in CATEGORICAL:fresh_tree[c]=rawprobe[c].to_numpy()
                fresh_glm=glm.decision_function(design.transform(rawprobe,wide.transform(rawprobe)));q=fresh_glm+loaded.predict(native_frame(fresh_tree,schema),raw_score=True,num_threads=2);parity=float(np.max(np.abs(q-zv[:len(q)])));assert parity<=1e-12;info=inspect_model(model);assert info['actual_depth_max']<=2 and info['actual_leaves_max']<=4
                diagnostic=dict(training=correction_diagnostics(za,tr,yt),validation=correction_diagnostics(np.load(glmfolder/'valid_margin.npy'),raw_correction,yv));publish(folder/'correction_diagnostics.json',diagnostic);publish(folder/'feature_importance.json',dict(zip(loaded.feature_name(),loaded.feature_importance(importance_type='gain').tolist())))
                extra=dict(parameters=p['booster_parameters'],rounds=rounds,fit_seconds=seconds,preprocessing_seconds=preprocessing_seconds,train_auc=train_auc,complexity=info,reload_margin_error=parity,glm_checkpoint_sha256=sha256(glmfolder/'complete.json'),tree_cache=ref['cache'],tree_cache_sha256=ref['cache_sha256'],converged=True)
                if inner:
                    curve=next(iter(history.values()))['auc'];native=float(next(iter(model.best_score_.values()))['auc']);met=metrics(yv,pred);assert abs(native-met['roc_auc'])<=1e-12;conv=convergence(rounds,len(curve),6000,stopping['stop_at']);extra.update(conv,converged=conv['early_stopping_triggered'] and not conv['cap_limited'],**met);publish(folder/'curve.json',curve);publish(folder/'native_eval_parity.json',dict(passed=True,maximum_auc_error=abs(native-met['roc_auc'])))
                else:assert info['tree_count']==rounds
                names=['booster.txt','correction_margin.npy','correction_diagnostics.json','feature_importance.json','preprocessing_trace.json']+(['curve.json','native_eval_parity.json'] if inner else [])
            np.save(folder/'prediction.npy',pred);np.save(folder/'valid_margin.npy',zv);check();base=dict(fit_id=j['fit_id'],arm=j['arm'],recipe=j['recipe'],seed=j['seed'],fold=j['fold'],phase=j['phase'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(path),cache=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),training_hash=index_hash(ti),validation_hash=index_hash(vi),training_rows=len(ti),validation_rows=len(vi),validation_labels_available=inner,outer_eval_set_used=False,cpu_pools=threadpool_info(),**extra);base['files']={n:sha256(folder/n) for n in ['prediction.npy','valid_margin.npy',*names]};publish(folder/'complete.json',base);print('Completed',j['fit_id'],'converged',base['converged'],flush=True)
    except BaseException as exc:publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();monitor.join(timeout=5)


def save_ledger(rows):publish(OUT/'fit_ledger.json',rows);atomic_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=['fit_id','arm','status']),OUT/'fit_ledger.csv')
def ledger():
    rows=read(OUT/'fit_ledger.json') if (OUT/'fit_ledger.json').exists() else []
    for r in rows:
        f=ROOT/r['folder']
        if (f/'complete.json').exists():
            checkpoint(f)
            if r['status']=='complete':checked(f/'complete.json',r['metadata_sha256'])
            else:r.update(status='complete',metadata_sha256=sha256(f/'complete.json'))
        else:r['status']='interrupted'
        r['estimator_started']=(f/'estimator_fit_started.json').exists()
        if r.get('wall_seconds') is None:
            ss=telemetry_records(f/'supervisor_resources.jsonl');r['wall_seconds']=read(f/'supervisor_result.json')['wall_seconds'] if (f/'supervisor_result.json').exists() else max([s['elapsed_seconds'] for s in ss],default=read(f/'job.json')['remaining_seconds'])+7
    return rows
def consumed(rows):
    analyses=(read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else [])+(read(OUT/'memory_probe_ledger.json') if (OUT/'memory_probe_ledger.json').exists() else [])
    for r in analyses:
        if r.get('wall_seconds') is None:
            f=ROOT/r['folder'];ss=telemetry_records(f/'supervisor_resources.jsonl');r['wall_seconds']=read(f/'supervisor_result.json')['wall_seconds'] if (f/'supervisor_result.json').exists() else max([s['elapsed_seconds'] for s in ss],default=read(f/'job.json')['remaining_seconds'])+7;r['status']='interrupted'
    return sum(r.get('wall_seconds',0) for r in rows+analyses)


def execute(spec):
    verify();rows=ledger();done=[r for r in rows if r['fit_id']==spec['fit_id'] and r['status']=='complete']
    if done:
        f=ROOT/done[0]['folder'];m=checkpoint(f)
        if 'rounds' in spec:assert m['rounds']==spec['rounds']
        return m,f
    probe=sample();reason=memory_reason(probe,True) or headroom_reason(spec,probe);remaining=BUDGET-consumed(rows);publish(OUT/f'pre_fit_probe_{spec["fit_id"]}.json',dict(resources=probe,reason=reason))
    if reason or remaining<=0:state('code_ready_training_pending',execution_status='resource_blocked',reason=reason or '10800s active worker budget exhausted');return None,None
    attempts=sum(r['fit_id']==spec['fit_id'] for r in rows)
    if attempts>=2:state('runtime_blocked',reason='Registered stage attempt limit2 exhausted');return None,None
    f=OUT/'fits'/f'{spec["fit_id"]}_attempt{attempts+1}';f.mkdir(parents=True,exist_ok=False);job=dict(spec,folder=str(f),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining,protocol_sha256=sha256(PROTOCOL));publish(f/'job.json',job);rows.append(dict(spec,folder=str(f.relative_to(ROOT)),status='started',wall_seconds=None,estimator_started=False));save_ledger(rows)
    result=supervise_pilot(f,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(f/'job.json')],total_seconds=remaining);rows[-1].update(wall_seconds=result['wall_seconds'],estimator_started=(f/'estimator_fit_started.json').exists())
    if result['reason'] or result['exit_code']:
        error=read(f/'worker_failure.json') if (f/'worker_failure.json').exists() else read(f/'worker_error.json') if (f/'worker_error.json').exists() else result;rows[-1].update(status='interrupted',error=error);save_ledger(rows);resource=any(w in json.dumps(error) for w in ['RAM','RSS','MemoryError','allocate','resource_blocked']);state('code_ready_training_pending' if resource else 'error_correctness',reason=str(error),execution_status='resource_blocked' if resource else 'runtime_blocked');return None,None
    m=checkpoint(f);rows[-1].update(status='complete',metadata_sha256=sha256(f/'complete.json'));save_ledger(rows);persist_pending_queue();state('running',last_fit=spec['fit_id']);return m,f


def persist_pending_queue():
    rows=ledger();done={r['fit_id']:r for r in rows if r['status']=='complete'};recipe=read(OUT/'selected_glm.json')['recipe'];queue=[]
    for seed in [42,2026]:
        for fold in [1,2,3]:
            iid=f'GB_{recipe}_seed{seed}_fold{fold}_inner';im=checkpoint(ROOT/done[iid]['folder']) if iid in done else None
            for phase,arm in [('inner','GLM'),('inner','GB'),('outer','GLM'),('outer','GB')]:
                fid=f'{arm}_{recipe}_seed{seed}_fold{fold}_{phase}'
                if fid in done:continue
                attempts=[r for r in rows if r['fit_id']==fid];queue.append(dict(fit_id=fid,arm=arm,recipe=recipe,seed=seed,fold=fold,phase=phase,prior_status=attempts[-1]['status'] if attempts else 'missing',prior_attempts=len(attempts),estimator_started=any(r['estimator_started'] for r in attempts),rounds=im['rounds'] if im and arm=='GB' and phase=='outer' else None,rounds_source=iid if arm=='GB' and phase=='outer' else None))
    publish(OUT/'pending_stage_queue.json',queue);atomic_csv(pd.DataFrame(queue) if queue else pd.DataFrame(columns=['fit_id','arm','recipe','seed','fold','phase','prior_status','prior_attempts','estimator_started','rounds','rounds_source']),OUT/'pending_stage_queue.csv');return queue


def resume_selection():
    verify();choice=read(OUT/'selected_glm.json');assert choice['recipe']=='G5' and choice['valid_gain_vs_G0'];checked(OUT/'screening_results.csv',choice['screening_sha256']);rows=ledger()
    for recipe in ARMS:
        matches=[r for r in rows if r['fit_id']==f'GLM_{recipe}_seed42_fold1_inner' and r['status']=='complete'];assert len(matches)==1;checkpoint(ROOT/matches[0]['folder'])
    pilot=[r for r in rows if r['fit_id']=='GB_G5_seed42_fold1_inner' and r['status']=='complete'];assert len(pilot)==1 and checkpoint(ROOT/pilot[0]['folder'])['converged'];decision=read(OUT/'booster_screening_decision.json');assert decision['promoted'] and decision['converged'] and decision['fixed_ensemble_member']=='selected GLM, not GB'
    # No recomputation of screening, ranking, pilot recipes, or their persisted results.
    return choice['recipe']


def headroom_reason(spec,probe):
    path=OUT/'full_matrix_memory_probe.json'
    if spec.get('arm')=='GLM' and spec.get('recipe')=='G5' and spec.get('phase')=='outer' and path.exists():
        m=read(path)
        if m.get('passed') and probe['available_ram_bytes']<m['recommended_start_available_bytes']:return 'Available RAM below measured full-G5 preprocessing headroom (hard guards unchanged)'
    return None


def memory_probe(spec):
    path=OUT/'full_matrix_memory_probe.json'
    if path.exists() and read(path).get('passed'):
        m=read(path);folder=ROOT/m['folder'];checked(folder/'complete.json',m['checkpoint_sha256']);c=read(folder/'complete.json');assert c['protocol_sha256']==sha256(PROTOCOL)
        for n,h in c['files'].items():checked(folder/n,h)
        return True
    if spec['arm']!='GLM' or spec['recipe']!='G5' or spec['phase']!='outer':return True
    start=sample();reason=memory_reason(start,True);remaining=BUDGET-consumed(ledger())
    if reason or remaining<=0:state('code_ready_training_pending',execution_status='resource_blocked',reason=reason or 'Worker budget exhausted before matrix probe');return False
    rows=read(OUT/'memory_probe_ledger.json') if (OUT/'memory_probe_ledger.json').exists() else [];attempt=1+len(rows);folder=OUT/'fits'/f'memory_probe_{spec["fit_id"]}_attempt{attempt}';folder.mkdir(parents=True)
    job={k:spec[k] for k in ['arm','recipe','seed','fold','phase']};job.update(fit_id='memory_probe_'+spec['fit_id'],matrix_probe_only=True,folder=str(folder),protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining);publish(folder/'job.json',job);rows.append(dict(folder=str(folder.relative_to(ROOT)),status='started',wall_seconds=None));publish(OUT/'memory_probe_ledger.json',rows)
    result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining);rows[-1].update(status='complete' if not result['reason'] and not result['exit_code'] else 'interrupted',wall_seconds=result['wall_seconds']);publish(OUT/'memory_probe_ledger.json',rows)
    ss=telemetry_records(folder/'supervisor_resources.jsonl');peak=max((s['rss_bytes'] for s in ss),default=None);minimum=min((s['available_ram_bytes'] for s in ss),default=None)
    if result['reason'] or result['exit_code']:publish(path,dict(passed=False,folder=str(folder.relative_to(ROOT)),result=result,peak_combined_rss_bytes=peak,minimum_available_ram_bytes=minimum));state('code_ready_training_pending',execution_status='resource_blocked',reason='Full-size revised CSR probe interrupted: '+str(result));return False
    c=read(folder/'complete.json');assert c['memory_probe'] and c['matrix_parity'] and not (folder/'estimator_fit_started.json').exists()
    for n,h in c['files'].items():checked(folder/n,h)
    drop=max(0,start['available_ram_bytes']-minimum);publish(path,dict(passed=True,folder=str(folder.relative_to(ROOT)),checkpoint_sha256=sha256(folder/'complete.json'),start_available_ram_bytes=start['available_ram_bytes'],peak_combined_rss_bytes=peak,minimum_available_ram_bytes=minimum,observed_available_drop_bytes=drop,recommended_start_available_bytes=MIN+drop+256*1024**2,estimator_fits=0,training=c['training'],validation=c['validation'],preprocessing_seconds=c['preprocessing_seconds'],matrix_parity=True,scope='same first pending G5 outer split; revised builder, no learner fit'))
    reason=headroom_reason(spec,sample())
    if reason:state('code_ready_training_pending',execution_status='resource_blocked',reason=reason);return False
    return True


def stage(arm,recipe,seed,fold,phase,glm_folder=None,rounds=None):
    spec=dict(fit_id=f'{arm}_{recipe}_seed{seed}_fold{fold}_{phase}',arm=arm,recipe=recipe,seed=seed,fold=fold,phase=phase)
    if (OUT/'selected_glm.json').exists():spec['selected_config_sha256']=sha256(OUT/'selected_glm.json')
    if glm_folder is not None:spec['glm_folder']=str(glm_folder.relative_to(ROOT))
    if rounds is not None:spec['rounds']=int(rounds)
    return execute(spec)


def screening():
    refs=read(OUT/'reference_verification.json');g0=refs['B2_42_1_inner'];rows=[dict(arm='G0',**{k:g0[k] for k in ['roc_auc','average_precision','train_auc','converged']},source=g0['folder'],reused=True)];selected=[]
    for recipe in ARMS:
        m,f=stage('GLM',recipe,42,1,'inner')
        if m is None:atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv');return None
        row=dict(arm=recipe,**{k:m[k] for k in ['roc_auc','average_precision','train_auc','converged','n_iter','fit_seconds','reload_margin_error']},matrix_bytes=m['matrix']['bytes'],columns=m['matrix']['columns'],source=str(f.relative_to(ROOT)));selected.append(row);rows.append(row)
        for n,r in enumerate(rows):
            r['delta_auc_vs_G0']=r['roc_auc']-g0['roc_auc'];r['train_validation_gap']=r['train_auc']-r['roc_auc']
            if n:r['delta_auc_vs_previous']=r['roc_auc']-rows[n-1]['roc_auc']
        atomic_csv(pd.DataFrame(rows),OUT/'screening_results.csv')
    recipe=select_glm(selected)
    if recipe is None:state('convergence_inconclusive',reason='No converged GLM arm',experiment_complete=True);return None
    row=next(r for r in selected if r['arm']==recipe);choice=dict(recipe=recipe,protocol_sha256=sha256(PROTOCOL),arm_config=ARMS[recipe],screening_sha256=sha256(OUT/'screening_results.csv'),roc_auc=row['roc_auc'],valid_gain_vs_G0=row['roc_auc']>g0['roc_auc'],selection='AUC only; <1e-4 simpler recipe first')
    if (OUT/'selected_glm.json').exists():assert read(OUT/'selected_glm.json')==choice
    else:publish(OUT/'selected_glm.json',choice);publish(OUT/'selected_glm_manifest.json',dict(sha256=sha256(OUT/'selected_glm.json')))
    if not choice['valid_gain_vs_G0']:state('glm_representation_not_promising',scientific_state='screening_not_promising',experiment_complete=True);return None
    return recipe


def booster_pilot(recipe):
    gm,gf=stage('GLM',recipe,42,1,'inner');bm,bf=stage('GB',recipe,42,1,'inner',gf)
    if bm is None:return False
    ref=read(OUT/'reference_verification.json')['B3_42_1_inner'];vi=cv_splits(42)['inner_valid_1'];y=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud']).is_fraud.to_numpy()[vi];ensemble=fixed_ensemble(np.load(ROOT/ref['folder']/'prediction.npy'),np.load(gf/'prediction.npy'));met=metrics(y,ensemble);atomic_csv(pd.DataFrame([dict(arm='B3',**{k:ref[k] for k in ['roc_auc','average_precision']}),dict(arm='GB',roc_auc=bm['roc_auc'],average_precision=bm['average_precision'],rounds=bm['rounds'],converged=bm['converged'],fit_seconds=bm['fit_seconds']),dict(arm='E20-R',**met,glm_member=recipe,boosted_member=False)]),OUT/'booster_screening.csv');np.save(OUT/'screening_E20_R_prediction.npy',ensemble)
    promoted=bool(gm['converged'] and bm['converged'] and (bm['roc_auc']>ref['roc_auc'] or met['roc_auc']>ref['roc_auc']));publish(OUT/'booster_screening_decision.json',dict(promoted=promoted,standalone_delta_auc=bm['roc_auc']-ref['roc_auc'],ensemble_delta_auc=met['roc_auc']-ref['roc_auc'],converged=bm['converged'],fixed_ensemble_member='selected GLM, not GB'))
    if not promoted:state('screening_not_promising_for_incumbent' if bm['converged'] else 'convergence_inconclusive',scientific_state='glm_representation_candidate_found',experiment_complete=True)
    return promoted


def reference_frames(seed,truth):
    paths={'A1':ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv','G0':E18/f'oof_B2_seed{seed}.csv','B3':E18/f'oof_B3_seed{seed}.csv'}
    return {a:align_oof(pd.read_csv(p),truth,cv_splits(seed),seed) for a,p in paths.items()}


def memory_report(resources):
    details=[]
    for r in ledger():
        folder=ROOT/r['folder'];base=dict(fit_id=r['fit_id'],arm=r['arm'],recipe=r['recipe'],seed=r['seed'],fold=r['fold'],phase=r['phase'],status=r['status'],checkpoint_path=r['folder'],estimator_started=r.get('estimator_started',False))
        if r['status']=='complete':
            m=checkpoint(folder);base.update(training_rows=m['training_rows'],validation_rows=m['validation_rows'],fit_seconds=m['fit_seconds'],preprocessing_seconds=m.get('preprocessing_seconds'),converged=m['converged'],rounds=m.get('rounds'),n_iter=m.get('n_iter'))
            if 'matrix' in m:base.update({k:m['matrix'][k] for k in ['rows','columns','nnz','bytes','dtype','format']})
        samples=telemetry_records(folder/'supervisor_resources.jsonl');base.update(peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples],default=None),worker_wall_seconds=r.get('wall_seconds'))
        if (folder/'preprocessing_trace.json').exists():
            events=read(folder/'preprocessing_trace.json');ws=telemetry_records(folder/'worker_resources.jsonl');window=[s for s in ws if events[0]['time_unix']<=s['time_unix']<=events[-1]['time_unix']];peak=max([s['rss_bytes'] for s in window]+[e['rss_bytes'] for e in events]);base.update(last_preprocessing_step=events[-1]['step'],preprocessing_peak_worker_rss_bytes=peak,observed_transient_worker_rss_above_final_trace_bytes=max(0,peak-events[-1]['rss_bytes']),transient_measurement='sampled RSS difference, not exact allocator peak')
        if (folder/'matrix_probe.json').exists():
            mp=read(folder/'matrix_probe.json')
            for part in ['training','validation']:
                for k,v in mp.get(part+'_buffers',{}).items():base[f'{part}_CSR_{k}']=v
        details.append(base)
    atomic_csv(pd.DataFrame(details),OUT/'resource_usage_by_stage.csv')
    baseline=read(OUT/'recovery_baseline_02.json') if (OUT/'recovery_baseline_02.json').exists() else None;old=read(OUT/'resource_blocker.json') if (OUT/'resource_blocker.json').exists() else {};probe=read(OUT/'full_matrix_memory_probe.json') if (OUT/'full_matrix_memory_probe.json').exists() else None
    comparison=dict(original_failure=old,revised_probe=probe,recovery_completed_fits=len([r for r in details if r['status']=='complete'])-(len(baseline['completed_stages']) if baseline else 0),current_total_valid_fits=len([r for r in details if r['status']=='complete']),same_scientific_protocol=True,old_new_comparison_limit='Old attempt stopped in preprocessing; new probe measures completed same-scope preprocessing without learner fitting. Full revised stage measurements recorded separately.')
    if baseline:
        comparison['prior_completed_fits']=len(baseline['completed_stages']);comparison['first_pending_at_recovery']='GLM_G5_seed42_fold2_outer';comparison['old_checkpoints_preserved']=all(sha256(ROOT/n)==h for n,h in baseline['protected_files'].items())
    publish(OUT/'memory_recovery_measurements.json',comparison)


def collect():
    rows=ledger() if PROTOCOL.exists() else [];resources=[];convs=[];designs=[];encodings=[];foldrows=[];summaries=[];deltas=[];gates=[];complete_seeds=[];recipe=read(OUT/'selected_glm.json')['recipe'] if (OUT/'selected_glm.json').exists() else None
    for row in rows:
        f=ROOT/row['folder'];ss=telemetry_records(f/'supervisor_resources.jsonl');resources.append(dict(fit_id=row['fit_id'],arm=row['arm'],recipe=row['recipe'],status=row['status'],wall_seconds=row.get('wall_seconds'),peak_combined_rss_bytes=max([s['rss_bytes'] for s in ss],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in ss],default=None)))
        if row['status']=='complete':
            m=checkpoint(f);resources[-1].update(fit_seconds=m['fit_seconds'],reload_margin_error=m['reload_margin_error'],converged=m['converged'])
            if row['arm']=='GLM':
                convs.append(dict(fit_id=row['fit_id'],recipe=row['recipe'],seed=row['seed'],fold=row['fold'],phase=row['phase'],n_iter=m['n_iter'],converged=m['converged'],warnings=json.dumps(m['warnings']),fit_seconds=m['fit_seconds'],train_auc=m['train_auc']));designs.append(dict(fit_id=row['fit_id'],**m['matrix'],joint=ARMS[row['recipe']]['joint'],metadata=str((f/'preprocessing.json').relative_to(ROOT))))
    for c in (OUT/'encoding').glob('*/complete.json') if (OUT/'encoding').exists() else []:
        m=read(c);checked(c.parent/'diagnostics.csv',m['files']['diagnostics.csv']);d=pd.read_csv(c.parent/'diagnostics.csv');d['scope']=c.parent.name;encodings.append(d)
    for name,values in [('glm_convergence',convs),('sparse_design_diagnostics',designs)]:
        if values:atomic_csv(pd.DataFrame(values),OUT/f'{name}.csv')
    if encodings:atomic_csv(pd.concat(encodings,ignore_index=True),OUT/'encoding_diagnostics.csv')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);y=truth.is_fraud.to_numpy()
    for seed in [42,2026]:
        done={arm:[r for r in rows if r['arm']==arm and r['recipe']==recipe and r['seed']==seed and r['phase']=='outer' and r['status']=='complete'] for arm in ['GLM','GB']}
        if any({r['fold'] for r in rr}!={1,2,3} for rr in done.values()):continue
        frames=reference_frames(seed,truth);valid=True
        for arm,label in [('GLM','G'),('GB','GB')]:
            pred=np.full(len(truth),np.nan);fold=np.zeros(len(truth),int);checkpoints={}
            for r in done[arm]:
                f=ROOT/r['folder'];m=checkpoint(f);vi=cv_splits(seed)[f'outer_valid_{r["fold"]}'];assert np.isnan(pred[vi]).all();pred[vi]=np.load(f/'prediction.npy');fold[vi]=r['fold'];checkpoints[r['fit_id']]=sha256(f/'complete.json');valid=valid and m['converged'];inners=[v for v in rows if v['arm']==arm and v['recipe']==recipe and v['seed']==seed and v['fold']==r['fold'] and v['phase']=='inner' and v['status']=='complete'];assert len(inners)==1;inner=checkpoint(ROOT/inners[0]['folder']);valid=valid and inner['converged']
                if arm=='GB':assert m['rounds']==inner['rounds']
            assert np.isfinite(pred).all() and (fold>0).all();frame=pd.DataFrame(dict(row_index=np.arange(len(truth)),id=truth.id,y_true=y,fold=fold,prediction=pred,split_seed=seed,recipe=recipe,protocol_sha256=sha256(PROTOCOL)));frames[label]=align_oof(frame,truth,cv_splits(seed),seed);atomic_csv(frame,OUT/f'oof_{label}_seed{seed}.csv');publish(OUT/f'oof_{label}_seed{seed}_provenance.json',dict(protocol=sha256(PROTOCOL),source_data=read(PROTOCOL)['inputs']['data/raw/train.csv'],recipe=recipe,config=ARMS[recipe],registry_sha256=sha256(OUT/'feature_registry.csv'),split_hashes=read(P10)['split_hashes'][str(seed)],checkpoints=checkpoints,OOF_sha256=sha256(OUT/f'oof_{label}_seed{seed}.csv')))
        frames['E20-R']=frames['G'].copy();frames['E20-R']['prediction']=fixed_ensemble(frames['B3'].prediction.to_numpy(),frames['G'].prediction.to_numpy());atomic_csv(frames['E20-R'],OUT/f'oof_E20-R_seed{seed}.csv');sr=[]
        for arm,fr in frames.items():
            for f in [1,2,3]:
                mask=fold==f;met=metrics(y[mask],fr.prediction.to_numpy()[mask]);r=dict(arm=arm,recipe=recipe if arm in ['G','GB','E20-R'] else None,seed=seed,fold=f,**met)
                if arm in ['G','GB']:
                    rr=next(r for r in done['GLM' if arm=='G' else 'GB'] if r['fold']==f);m=checkpoint(ROOT/rr['folder']);r.update(train_auc=m['train_auc'],train_validation_gap=m['train_auc']-met['roc_auc'],fit_seconds=m['fit_seconds'],rounds=m.get('rounds'),converged=m['converged'])
                sr.append(r)
            a=[r for r in sr if r['arm']==arm];pooled=metrics(y,fr.prediction);summaries.append(dict(arm=arm,seed=seed,mean_auc=float(np.mean([r['roc_auc'] for r in a])),std_auc=float(np.std([r['roc_auc'] for r in a],ddof=1)),mean_ap=float(np.mean([r['average_precision'] for r in a])),pooled_auc=pooled['roc_auc'],pooled_ap=pooled['average_precision']))
        foldrows.extend(sr)
        for candidate in ['G','GB','E20-R']:
            for reference in ['A1','G0','B3']:
                ds=[]
                for f in [1,2,3]:
                    a=next(r for r in sr if r['arm']==candidate and r['fold']==f);b=next(r for r in sr if r['arm']==reference and r['fold']==f);ds.append(a['roc_auc']-b['roc_auc']);deltas.append(dict(candidate=candidate,reference=reference,seed=seed,fold=f,delta_auc=ds[-1],delta_ap=a['average_precision']-b['average_precision']))
                if reference=='B3':gates.append(dict(candidate=candidate,seed=seed,mean_delta_auc=float(np.mean(ds)),worst_delta_auc=float(min(ds)),positive_folds=int(np.sum(np.array(ds)>0)),valid=bool(valid),strict_gate=gate(ds,valid),weak_gate=gate(ds,valid,False)))
        complete_seeds.append(seed)
    if foldrows:
        for name,values in [('fold_results',foldrows),('cv_summary',summaries),('paired_deltas',deltas),('selection_gate',gates)]:atomic_csv(pd.DataFrame(values),OUT/f'{name}.csv')
        atomic_csv(pd.DataFrame(summaries).query("arm=='E20-R'"),OUT/'ensemble_results.csv')
    analyses=(read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else [])+(read(OUT/'memory_probe_ledger.json') if (OUT/'memory_probe_ledger.json').exists() else [])
    for r in analyses:
        ss=telemetry_records(ROOT/r['folder']/'supervisor_resources.jsonl');resources.append(dict(fit_id=f'analysis_seed{r["seed"]}' if 'seed' in r else 'full_matrix_memory_probe',status=r['status'],wall_seconds=r.get('wall_seconds'),peak_combined_rss_bytes=max([s['rss_bytes'] for s in ss],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in ss],default=None)))
    resource=dict(stages=resources,active_worker_seconds=consumed(rows),peak_combined_rss_bytes=max([r['peak_combined_rss_bytes'] for r in resources if r['peak_combined_rss_bytes'] is not None],default=None),minimum_available_ram_bytes=min([r['minimum_available_ram_bytes'] for r in resources if r['minimum_available_ram_bytes'] is not None],default=None),threads=2,sequential=True);publish(OUT/'resource_usage.json',resource)
    s=read(OUT/'run_state.json') if (OUT/'run_state.json').exists() else dict(status='code_ready_training_pending');adone=all((OUT/f'analysis_seed{seed}/complete.json').exists() for seed in [42,2026]);decision=dict(strict_candidates=[],weak_candidates=[])
    if adone:
        for seed in [42,2026]:
            dest=OUT/f'analysis_seed{seed}';c=read(dest/'complete.json');assert c['identity']['protocol']==sha256(PROTOCOL)
            for n,h in c['files'].items():checked(dest/n,h)
            for arm,h in c['identity']['inputs'].items():checked(E18/f'oof_B3_seed{seed}.csv' if arm=='B3' else OUT/f'oof_{arm}_seed{seed}.csv',h)
    if complete_seeds==[42,2026]:
        for c in ['G','GB','E20-R']:
            rr=[r for r in gates if r['candidate']==c]
            if all(r['strict_gate'] for r in rr):decision['strict_candidates'].append(c)
            if c=='E20-R' and all(r['weak_gate'] for r in rr):decision['weak_candidates'].append(c)
        final='glm_boost_candidate_found' if 'GB' in decision['strict_candidates'] else 'glm_representation_candidate_found' if 'G' in decision['strict_candidates'] else 'ensemble_candidate_found' if 'E20-R' in decision['strict_candidates'] else 'exploratory_competition_candidate' if decision['weak_candidates'] else 'full_cv_no_material_gain';decision['status']=final
        if adone:s=dict(status=final,experiment_complete=True,code_complete=True);publish(OUT/'run_state.json',s)
    result=dict(state=s,protocol_sha256=sha256(PROTOCOL) if PROTOCOL.exists() else None,selected_glm=recipe,completed_seeds=complete_seeds,full_cv_complete=complete_seeds==[42,2026],analyses_complete=adone,decision=decision,cv_summary=summaries,selection_gate=gates,physical_estimator_attempts=sum(r.get('estimator_started',False) for r in rows),successful_estimator_fits=sum(r['status']=='complete' for r in rows),resource_usage=resource,incumbent='B3 unchanged, user-reported Public .95047',public_prediction=None);publish(OUT/'experiment_summary.json',result)
    if (OUT/'selected_glm.json').exists():persist_pending_queue();memory_report(resources)
    return result


def analysis_worker(job,check):
    from src.catboost_digit_te import weighted_rank_auc
    seed=job['seed'];truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);frames=reference_frames(seed,truth);dest=OUT/f'analysis_seed{seed}';dest.mkdir(exist_ok=True)
    for arm in ['G','GB','E20-R']:
        check();path=OUT/f'oof_{arm}_seed{seed}.csv';checked(path,job['input_hashes'][arm]);frames[arm]=align_oof(pd.read_csv(path),truth,cv_splits(seed),seed)
    checked(E18/f'oof_B3_seed{seed}.csv',job['input_hashes']['B3']);y=truth.is_fraud.to_numpy();fold=frames['B3'].fold.to_numpy();names=['B3','GB','E20-R'];scopes=[]
    for f in [1,2,3]:
        mask=fold==f;yy=y[mask];codes={}
        for a in names:check();u,c=np.unique(frames[a].prediction.to_numpy()[mask],return_inverse=True);codes[a]=(c,len(u))
        scopes.append((np.flatnonzero(yy==1),np.flatnonzero(yy==0),codes))
    identity=dict(inputs=job['input_hashes'],protocol=sha256(PROTOCOL),seed=seed,replicates=1000,finalists=['GB','E20-R']);cp=dest/'bootstrap_checkpoint.joblib';rng=np.random.default_rng(200731);values={a:[] for a in ['GB','E20-R']}
    if cp.exists():saved=joblib.load(cp);assert saved['identity']==identity;values=saved['values'];rng.bit_generator.state=saved['rng']
    for rep in range(len(values['GB']),1000):
        check();aucs={a:[] for a in names}
        for pos,neg,codes in scopes:
            pw=np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos));nw=np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg))
            for a,(c,n) in codes.items():aucs[a].append(weighted_rank_auc(c,pos,neg,pw,nw,n))
        for a in values:values[a].append(float(np.mean(np.array(aucs[a])-aucs['B3'])))
        if (rep+1)%50==0:atomic_model(cp,dict(identity=identity,values=values,rng=rng.bit_generator.state));print('Bootstrap',seed,rep+1,flush=True)
    intervals=[dict(candidate=a,seed=seed,reference='B3',replicates=1000,bootstrap_mean=float(np.mean(v)),ci_lower=float(np.quantile(v,.025)),ci_upper=float(np.quantile(v,.975)),selection_bias_corrected=False) for a,v in values.items()];atomic_csv(pd.DataFrame(intervals),dest/'bootstrap_intervals.csv');diversity=[];pairs=[];scales=[];base=frames['B3'].prediction.to_numpy()
    for f in [0,1,2,3]:
        scope=np.ones(len(y),bool) if not f else fold==f
        for label in ['all',0,1]:
            check();mask=scope if label=='all' else scope&(y==label)
            for arm in ['G','GB']:diversity.append(dict(candidate=arm,seed=seed,fold='pooled' if not f else f,target=label,**correlation(base[mask],frames[arm].prediction.to_numpy()[mask])))
            for arm,fr in frames.items():scales.append(dict(arm=arm,seed=seed,fold='pooled' if not f else f,target=label,**scores(fr.prediction.to_numpy()[mask],y[mask])))
        if f:
            for arm in ['G','GB']:pairs.append(dict(candidate=arm,seed=seed,fold=f,**pair_disagreements(base,frames[arm].prediction.to_numpy(),y,np.flatnonzero(scope),rng_seed=20731+seed*10+f)))
    for name,values in [('model_diversity',diversity),('pair_disagreements',pairs),('score_diagnostics',scales)]:check();atomic_csv(pd.DataFrame(values),dest/f'{name}.csv')
    names=['bootstrap_checkpoint.joblib','bootstrap_intervals.csv','model_diversity.csv','pair_disagreements.csv','score_diagnostics.csv'];publish(dest/'complete.json',dict(identity=identity,files={n:sha256(dest/n) for n in names}))


def analyses():
    for seed in [42,2026]:
        inputs={a:sha256(E18/f'oof_B3_seed{seed}.csv' if a=='B3' else OUT/f'oof_{a}_seed{seed}.csv') for a in ['B3','G','GB','E20-R']};dest=OUT/f'analysis_seed{seed}'
        if (dest/'complete.json').exists():
            c=read(dest/'complete.json');assert c['identity']['inputs']==inputs and c['identity']['protocol']==sha256(PROTOCOL)
            for n,h in c['files'].items():checked(dest/n,h)
            continue
        reason=memory_reason(sample(),True);remaining=BUDGET-consumed(ledger())
        if reason or remaining<=0:state('code_ready_training_pending',execution_status='resource_blocked',reason=reason or '10800s worker budget exhausted');return False
        rows=read(OUT/'analysis_ledger.json') if (OUT/'analysis_ledger.json').exists() else [];attempt=1+sum(r['seed']==seed for r in rows);folder=OUT/'fits'/f'analysis_seed{seed}_attempt{attempt}';folder.mkdir(parents=True);j=dict(folder=str(folder),arm='analysis',seed=seed,fold=1,phase='analysis',input_hashes=inputs,protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining);publish(folder/'job.json',j);rows.append(dict(seed=seed,folder=str(folder.relative_to(ROOT)),status='started',wall_seconds=None));publish(OUT/'analysis_ledger.json',rows);result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining);rows[-1].update(wall_seconds=result['wall_seconds'],status='complete' if not result['reason'] and not result['exit_code'] else 'interrupted');publish(OUT/'analysis_ledger.json',rows)
        if rows[-1]['status']!='complete':state('code_ready_training_pending' if result['reason'] else 'error_correctness',reason=str(result));return False
    for name in ['bootstrap_intervals','model_diversity','pair_disagreements','score_diagnostics']:atomic_csv(pd.concat([pd.read_csv(OUT/f'analysis_seed{s}/{name}.csv') for s in [42,2026]],ignore_index=True),OUT/f'{name}.csv')
    return True


def run():
    if not preflight():return
    if (OUT/'selected_glm.json').exists() and (OUT/'booster_screening_decision.json').exists():recipe=resume_selection()
    else:
        recipe=screening()
        if recipe is None:return
        if not booster_pilot(recipe):return
    pending=persist_pending_queue()
    if pending and not memory_probe(pending[0]):return
    for seed in [42,2026]:
        for fold in [1,2,3]:
            gm,gf=stage('GLM',recipe,seed,fold,'inner')
            if gm is None:return
            if not gm['converged']:state('convergence_inconclusive',reason=gm['fit_id'],experiment_complete=True);return
            bm,bf=stage('GB',recipe,seed,fold,'inner',gf)
            if bm is None:return
            if not bm['converged']:state('convergence_inconclusive',reason=bm['fit_id'],experiment_complete=True);return
            om,of=stage('GLM',recipe,seed,fold,'outer')
            if om is None:return
            if not om['converged']:state('convergence_inconclusive',reason=om['fit_id'],experiment_complete=True);return
            m,f=stage('GB',recipe,seed,fold,'outer',of,bm['rounds'])
            if m is None:return
    result=collect();assert result['full_cv_complete'];gc.collect();analyses()


def report():
    if PROTOCOL.exists():verify()
    from src.plain_joint_reporting import render
    render(collect())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','run','report']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--worker',type=Path);args=parser.parse_args(argv)
    if args.worker:worker(args.worker);return
    with Lock():
        try:
            if args.preflight:preflight()
            elif args.run:run()
        except Exception as exc:state('error_correctness',reason=repr(exc),traceback=traceback.format_exc());raise
        finally:report()


if __name__=='__main__':main()
