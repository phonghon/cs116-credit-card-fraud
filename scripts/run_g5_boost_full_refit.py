"""M20.5 frozen G5 full-data calibration, refit and self-generated submissions."""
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
from src.g5_boost_full_inference import G5BoostBundle,select_rounds,validate_submission,prediction_stats
from src.plain_joint_glm import ARMS,REGISTRY,NAMES,SparseDesign,crossfit,model_parameters,fixed_ensemble
from scripts.run_tabm_pilot import supervise_pilot
from scripts.run_classical_ml_benchmark import atomic_model,atomic_csv,worker_watchdog,telemetry_records
from scripts.catboost_process_tree_watchdog import safe_publish_json

OUT=ROOT/'results/evaluations/milestone20_5_g5_boost_full_refit';PROTOCOL=OUT/'frozen_protocol.json';E18=ROOT/'results/evaluations/experiment18_glm_initialized_lightgbm';E20=ROOT/'results/evaluations/experiment20_plain_joint_glm';M185=ROOT/'results/evaluations/milestone18_5_b3_full_refit';SUB=ROOT/'results/submissions'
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
        except OSError:self.f.close();raise RuntimeError('M20.5 runner/report already running')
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

def state(status,**extra):publish(OUT/'run_state.json',dict(status=status,code_complete=True,**extra))

def population(scope):
    if scope=='full':return np.arange(699960),None
    f=int(scope[3:]);s=np.load(OUT/'calibration_splits.npz');return s[f'train_{f}'],s[f'valid_{f}']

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

def copy_component(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha256(source)==sha256(target);return
    fd,name=tempfile.mkstemp(dir=target.parent,prefix=target.name+'.',suffix='.tmp');os.close(fd)
    try:shutil.copyfile(source,name);os.replace(name,target)
    finally:
        if Path(name).exists():Path(name).unlink()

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

def resource_summary(rows):
    details=[]
    for r in rows:
        samples=telemetry_records(ROOT/r['folder']/'supervisor_resources.jsonl');details.append(dict(stage_id=r['stage_id'],kind=r['kind'],scope=r['scope'],status=r['status'],wall_seconds=r.get('wall_seconds'),peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples],default=None)))
    return dict(stages=details,active_worker_seconds=consumed(rows),peak_combined_rss_bytes=max([r['peak_combined_rss_bytes'] for r in details if r['peak_combined_rss_bytes'] is not None],default=None),minimum_available_ram_bytes=min([r['minimum_available_ram_bytes'] for r in details if r['minimum_available_ram_bytes'] is not None],default=None),threads=2,sequential=True)

def report():
    from src.g5_boost_full_reporting import generate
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


def verify():
    load_config();p=read(PROTOCOL);verified_hash(PROTOCOL,read(OUT/'protocol_manifest.json')['sha256'])
    assert p['g5']==ARMS['G5'] and p['glm']==model_parameters('G5') and p['registry']==REGISTRY
    assert p['features']==FEATURES and p['booster']==read(E20/'frozen_protocol.json')['booster_parameters']
    assert p['calibration']==dict(folds=5,shuffle=True,seed=731,cap=6000,patience=200,selection='Integer median of all five; no scaling',independent_evaluation=False)
    assert p['resources']==dict(threads=2,sequential=True,start_available_bytes=START,minimum_available_bytes=MIN,maximum_combined_rss_bytes=RSS,active_worker_seconds=BUDGET)
    for name,h in {**p['inputs'],**p['sources']}.items():verified_hash(ROOT/name,h)
    for name,v in p['versions'].items():assert metadata.version(name)==v
    assert read(OUT/'test_results.json')['passed'];return p


def audit_b3():
    """Audit self-generated M18.5 chain, without invoking its runner or modifying it."""
    try:
        original=M185/'model_bundle';m=read(original/'model_bundle_manifest.json');s=read(SUB/'submission_b3_glm_boost_manifest.json')
        assert m['complete'] and m['self_trained'] and m['train_rows']==699960 and m['features']==FEATURES
        assert sha256(original/'model_bundle_manifest.json')==s['model_bundle_sha256']
        for n,h in m['files'].items():verified_hash(original/n,h)
        p=read(original/'frozen_protocol.json');assert sha256(original/'frozen_protocol.json')==m['protocol_sha256']==s['protocol_sha256']
        for n,v in p['versions'].items():assert metadata.version(n)==v
        for n,h in p['sources'].items():verified_hash(ROOT/n,h)
        for k in ['glm_checkpoint','booster_checkpoint']:
            stage=ROOT/m[k];verified_hash(stage/'complete.json',m[k+'_sha256']);c=read(stage/'complete.json')
            assert c['scope']=='full' and c['train_rows']==699960 and c['converged']
            for n,h in c['files'].items():verified_hash(stage/n,h)
        for n,k in [('data/raw/train.csv','training_data_sha256'),('data/raw/test.csv','input_test_sha256'),('results/submissions/submission_b3_glm_boost.csv','submission_sha256')]:verified_hash(ROOT/n,s[k])
        verified_hash(ROOT/s['prediction_file'],s['prediction_sha256']);assert s['self_generated'] and s['rows']==299984
        assert read(M185/'inference_parity.json')['passed'] and read(M185/'artifact_integrity.json')['passed']
        frame=pd.read_csv(SUB/'submission_b3_glm_boost.csv',float_precision='round_trip');validate_submission(frame,pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id)
        paths=[SUB/'submission_b3_glm_boost.csv',SUB/'submission_b3_glm_boost_manifest.json',original/'model_bundle_manifest.json',M185/'inference_parity.json']
        return dict(eligible=True,self_generated=True,model_refitted=False,rows=299984,bundle_sha256=sha256(original/'model_bundle_manifest.json'),submission_sha256=sha256(paths[0]),files={str(n.relative_to(ROOT)):sha256(n) for n in paths})
    except Exception as exc:return dict(eligible=False,status='e20r_pending_b3_provenance',reason=repr(exc))


def preflight():
    if PROTOCOL.exists():verify();return True
    OUT.mkdir(parents=True,exist_ok=True);load_config();old=read(E20/'frozen_protocol.json');selected=read(E20/'selected_glm.json')
    assert sha256(E20/'frozen_protocol.json')==selected['protocol_sha256']=='96e3e3920ab01d5eb94bf9a0e3ae5248854c91899430f846a132beb7837afc70'
    assert selected['recipe']=='G5' and selected['arm_config']==ARMS['G5']==old['arms']['G5'] and old['registry']==REGISTRY
    assert read(E20/'run_state.json')['status']=='glm_boost_candidate_found'
    assert read(E20/'recovery_final_validation_02.json')['passed'] and read(E20/'artifact_integrity.json')['passed']
    # Latest E20 manifest binds authorized CSR/recovery source amendments, not obsolete pre-amendment hashes.
    for n,h in read(E20/'artifact_manifest.json').items():verified_hash(ROOT/n,h)
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);test=pd.read_csv(ROOT/'data/raw/test.csv',nrows=1000);ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']);sample_ids=pd.read_csv(ROOT/'data/raw/sample_submission.csv')
    assert len(truth)==699960 and truth.id.is_unique and set(truth.is_fraud)=={0,1}
    assert len(ids)==299984 and ids.id.is_unique and test.columns.tolist()==['id']+ORIGINAL and sample_ids.columns.tolist()==['id','is_fraud']
    np.testing.assert_array_equal(ids.id,sample_ids.id);assert not np.intersect1d(truth.id,ids.id).size
    from src.per_value_hierarchical_te import validate_frame
    raw=pd.read_csv(ROOT/'data/raw/train.csv',nrows=1000)[ORIGINAL];validate_frame(raw);validate_frame(test[ORIGINAL])
    original_inputs=read(M185/'frozen_protocol.json')['inputs']
    for n in ['train','test','sample_submission']:verified_hash(ROOT/f'data/raw/{n}.csv',original_inputs[f'data/raw/{n}.csv'])
    versions={n:metadata.version(n) for n in old['versions']};assert versions==old['versions']
    publish(OUT/'environment.json',dict(python=sys.executable,versions=versions,resource=sample(),packages_installed=False))
    b3=audit_b3();publish(OUT/'b3_provenance.json',b3)
    copy_component(E20/'feature_registry.csv',OUT/'feature_registry.csv')
    assert pd.read_csv(OUT/'feature_registry.csv').name.tolist()==NAMES
    publish(OUT/'g5_config.json',dict(recipe='G5',arm_config=ARMS['G5'],model_parameters=model_parameters('G5'),E20_protocol_sha256=selected['protocol_sha256'],selected_glm_sha256=sha256(E20/'selected_glm.json')))
    publish(OUT/'booster_config.json',old['booster_parameters'])
    publish(OUT/'feature_schema.json',dict(original=ORIGINAL,features=FEATURES,tree_feature_count=42,tree_smoothing=20,g5_smoothing=50,expanded_registry=NAMES,raw_dtypes={c:str(raw[c].dtype) for c in ORIGINAL},train_rows=len(truth),test_rows=len(ids),test_id_sha256=index_hash(ids.id)))
    splits={};records=[];y=truth.is_fraud.to_numpy()
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=731).split(np.zeros(len(y)),y),1):
        splits[f'train_{f}']=a;splits[f'valid_{f}']=b;records.append(dict(fold=f,train_rows=len(a),validation_rows=len(b),train_sha256=index_hash(a),validation_sha256=index_hash(b),validation_positives=int(y[b].sum())))
    np.savez(OUT/'calibration_splits.npz',**splits);publish(OUT/'calibration_split_manifest.json',dict(folds=records,sha256=sha256(OUT/'calibration_splits.npz'),split_seed=731,independent_evaluation=False))
    if reason(sample()):state('code_ready_training_pending',reason='RAM below2GiB for synthetic correctness tests');return False
    import unittest
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf8') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_g5_boost_full_refit','tests.test_plain_joint_glm']))
    publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],main_model_fits=0));assert result.wasSuccessful()
    sources=['scripts/run_g5_boost_full_refit.py','src/g5_boost_full_inference.py','src/g5_boost_full_reporting.py','tests/test_g5_boost_full_refit.py']+list(old['sources'])+['src/b3_full_inference.py']
    inputs=[f'data/raw/{n}.csv' for n in ['train','test','sample_submission']]+[str(n.relative_to(ROOT)) for n in [E20/'frozen_protocol.json',E20/'selected_glm.json',E20/'artifact_manifest.json',E20/'memory_operational_amendment_01.json',E20/'recovery_operational_amendment_02.json',OUT/'calibration_splits.npz',OUT/'g5_config.json',OUT/'booster_config.json',OUT/'feature_registry.csv',OUT/'feature_schema.json',OUT/'b3_provenance.json']]
    if b3['eligible']:inputs+=list(b3['files'])
    p=dict(milestone='20.5',created_utc=now(),E20_protocol_sha256=selected['protocol_sha256'],selected_glm_sha256=sha256(E20/'selected_glm.json'),g5=ARMS['G5'],glm=model_parameters('G5'),registry=REGISTRY,features=FEATURES,booster=old['booster_parameters'],
        calibration=dict(folds=5,shuffle=True,seed=731,cap=6000,patience=200,selection='Integer median of all five; no scaling',independent_evaluation=False),
        encoders=dict(g5_smoothing=50,tree_smoothing=20,folds=5,seed=731,reference='actual saved A/full order',training='Complement-only CF TE; no self-target or held-out labels',inference='Full permitted-training maps only'),
        resources=dict(threads=2,sequential=True,start_available_bytes=START,minimum_available_bytes=MIN,maximum_combined_rss_bytes=RSS,active_worker_seconds=BUDGET),
        fit_budget=dict(logical_glm=6,logical_booster=6,max_estimator_attempts_per_stage=2,automatic_retry=False),
        full_training='699960; G5 in-sample training margins; fixed median booster rounds; no eval_set',
        inference=dict(chunksize=20000,rows=299984,parity_atol=1e-12,probe_rows=1000,full_vector_processes=2,formula='expit(G5_margin+raw_A1_correction)'),
        E20R=dict(optional=True,weights=[.75,.25],clip=1e-6,members=['M18.5 B3','standalone G5; never G5-Boost']),
        versions=versions,inputs={n:sha256(ROOT/n) for n in inputs},sources={n:sha256(ROOT/n) for n in dict.fromkeys(sources)})
    publish(PROTOCOL,p);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)));save_ledger([]);state('code_ready_training_pending',preflight_passed=True)
    print('Frozen M20.5 SHA256',sha256(PROTOCOL),flush=True);return True


def phase_cache(job,check):
    scope=job['scope'];wide=job['kind']=='glm';ti,vi=population(scope)
    key=dict(protocol_sha256=sha256(PROTOCOL),scope=scope,pipeline='wide_m50' if wide else 'tree_m20',train_sha256=index_hash(ti),valid_sha256=index_hash(vi) if vi is not None else None)
    folder=OUT/'encoding'/scope/key['pipeline'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        c=read(folder/'complete.json');assert c['key']==key
        for n,h in c['files'].items():check();verified_hash(folder/n,h)
        return (*joblib.load(folder/'data.joblib',mmap_mode='r'),folder)
    check();raw=pd.read_csv(ROOT/'data/raw/train.csv');a=raw.iloc[ti][ORIGINAL];yt=raw.is_fraud.to_numpy(dtype=np.uint8)[ti]
    if vi is None:b=pd.read_csv(ROOT/'data/raw/test.csv',nrows=1000)[ORIGINAL];encode_vi=np.arange(699960,700960);yv=None
    else:b=raw.iloc[vi][ORIGINAL];encode_vi=vi;yv=raw.is_fraud.to_numpy(dtype=np.uint8)[vi]
    del raw;gc.collect();check();tick=time.perf_counter()
    if wide:
        ta,tb,encoder,diag,proof,assigned=crossfit(a,yt,b,ti,encode_vi,50,check=check,reference_indices=ti)
        data=(a,b,yt,yv,ta,tb);schema=dict(registry=NAMES,smoothing=50)
    else:
        tx,vx,encoder,diag,proof,assigned=prepare(a,yt,b,ti,encode_vi,'C0',check=check,reference_indices=ti)
        data=(tx,vx,yt,yv);schema=encoder.schema;assert tx.columns.tolist()==FEATURES
    atomic_model(folder/'data.joblib',data);atomic_model(folder/'encoder.joblib',encoder);atomic_model(folder/'raw_probe.joblib',b.iloc[:1000].copy());publish(folder/'schema.json',schema)
    publish(folder/'integrity.json',dict(proof,key=key,encoding_seconds=time.perf_counter()-tick));np.save(folder/'encoder_folds.npy',assigned);atomic_csv(pd.DataFrame(diag),folder/'diagnostics.csv')
    if scope=='full':np.testing.assert_array_equal(assigned,np.load(ROOT/'results/evaluations/experiment11/full_training_encoding_folds.npy'))
    names=['data.joblib','encoder.joblib','raw_probe.joblib','schema.json','integrity.json','encoder_folds.npy','diagnostics.csv'];check();publish(folder/'complete.json',dict(key=key,files={n:sha256(folder/n) for n in names}));return (*data,folder)


def checkpoint(folder):
    p=verify();m=read(folder/'complete.json');j=read(folder/'job.json');assert m['protocol_sha256']==sha256(PROTOCOL) and m['job_sha256']==sha256(folder/'job.json')
    for k in ['stage_id','kind','scope']:assert m[k]==j[k]
    for n,h in m['files'].items():verified_hash(folder/n,h)
    if j['kind'] in ['glm','booster']:
        ti,vi=population(j['scope']);assert m['train_sha256']==index_hash(ti) and m['train_rows']==len(ti)
        assert m['parameters']==(p['glm'] if j['kind']=='glm' else p['booster'])
        cache=ROOT/m['cache'];verified_hash(cache/'complete.json',m['cache_sha256']);c=read(cache/'complete.json')
        expected='wide_m50' if j['kind']=='glm' else 'tree_m20';assert c['key']['pipeline']==expected and c['key']['scope']==j['scope']
        for n,h in c['files'].items():verified_hash(cache/n,h)
        proof=read(cache/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder']
        if j['kind']=='booster':
            verified_hash(ROOT/j['glm_folder']/'complete.json',m['glm_sha256'])
            gm=read(ROOT/j['glm_folder']/'complete.json');assert gm['kind']=='glm' and gm['converged'] and gm['scope']==j['scope'] and gm['train_sha256']==m['train_sha256'] and gm['valid_sha256']==m['valid_sha256']
            if vi is None:assert m['selected_rounds']==j['rounds']==m['model_info']['tree_count'] and not m['eval_set_used']
        if vi is not None:assert m['valid_sha256']==index_hash(vi)
        pred=np.load(folder/'prediction.npy',mmap_mode='r');assert pred.shape==(len(vi) if vi is not None else 1000,) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
    else:
        assert j['kind'] in ['infer','parity'] and m['bundle_sha256']==sha256(OUT/'model_bundle/model_bundle_manifest.json') and m['rows']==299984
        if j['kind']=='parity':verified_hash(ROOT/j['reference_folder']/'complete.json',m['reference_sha256'])
    return m


def worker(path):
    p=verify();job=read(path);folder=Path(job['folder']);assert folder.parent==OUT/'stages' and job['protocol_sha256']==sha256(PROTOCOL)
    job['worker_started_unix']=time.time();stop=threading.Event()
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    monitor=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);monitor.start()
    def check():
        if not monitor.is_alive():raise RuntimeError('Watchdog died')
        problem=reason(sample())
        if problem:raise MemoryError(problem)
    try:
        with threadpool_limits(limits=2):
            if job['kind'] in ['infer','parity']:inference_worker(job,check);return
            tick=time.perf_counter();data=phase_cache(job,check);cache=data[-1];cal=job['scope']!='full';key=read(cache/'complete.json')['key']
            meta=dict(stage_id=job['stage_id'],kind=job['kind'],scope=job['scope'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(path),cache=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),train_sha256=key['train_sha256'],valid_sha256=key['valid_sha256'],train_rows=len(data[0]),validation_rows=len(data[1]),eval_set_used=cal and job['kind']=='booster')
            if job['kind']=='glm':
                tx,vx,yt,yv,ta,tb,_=data;design=SparseDesign('G5').fit(tx,ta,check);a=design.transform(tx,ta,check);b=design.transform(vx,tb,check);check()
                publish(folder/'matrix_probe.json',dict(train=matrix_info(a),validation=matrix_info(b),resources=sample(),preprocessing_seconds=time.perf_counter()-tick));publish(folder/'preprocessing.json',design.metadata())
                publish(folder/'estimator_fit_started.json',dict(time_unix=time.time()));model,fit=fit_glm(a,yt,p['glm']);check();za=model.decision_function(a);zv=model.decision_function(b)
                np.testing.assert_allclose(probability(zv),model.predict_proba(b)[:,1],atol=1e-15,rtol=0)
                np.save(folder/'train_margin.npy',za);np.save(folder/'valid_margin.npy',zv);np.save(folder/'prediction.npy',probability(zv));atomic_model(folder/'glm.joblib',(design,model))
                d,m=joblib.load(folder/'glm.joblib');enc=joblib.load(cache/'encoder.joblib');probe=joblib.load(cache/'raw_probe.joblib');q=m.decision_function(d.transform(probe,enc.transform(probe)));error=float(np.max(np.abs(q-zv[:len(q)])));assert error<=1e-12
                meta.update(fit);meta.update(parameters=p['glm'],reload_margin_max_error=error,train_auc=metrics(yt,probability(za))['roc_auc'],matrix=matrix_info(a))
                publish(folder/'glm_diagnostics.json',dict(training_logits='in-sample GLM on CF features; not OOF logits',training=distribution(za,yt),validation=distribution(zv,yv),**fit))
                names=['train_margin.npy','valid_margin.npy','prediction.npy','glm.joblib','matrix_probe.json','preprocessing.json','glm_diagnostics.json']
            else:
                tx,vx,yt,yv,_=data;gmfolder=ROOT/job['glm_folder'];gm=checkpoint(gmfolder);assert gm['converged'] and gm['scope']==job['scope'] and gm['train_sha256']==meta['train_sha256'] and gm['valid_sha256']==meta['valid_sha256']
                za=np.load(gmfolder/'train_margin.npy');zv=np.load(gmfolder/'valid_margin.npy');schema=read(cache/'schema.json');a,b=native_frame(tx,schema),native_frame(vx,schema);assert a.columns.tolist()==FEATURES
                params=dict(p['booster']);history={};st={'at':None}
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
                model.fit(a,yt,**kwargs);seconds=time.perf_counter()-started;check();n=int(model.best_iteration_) if cal else job['rounds']
                raw=model.booster_.predict(b,raw_score=True,num_iteration=n,num_threads=2);z=zv+raw;pred=probability(z)
                np.save(folder/'valid_margin.npy',z);np.save(folder/'prediction.npy',pred);np.save(folder/'correction.npy',raw);model.booster_.save_model(str(folder/'booster.txt'))
                reloaded=lgb.Booster(model_file=str(folder/'booster.txt'));enc=joblib.load(cache/'encoder.joblib');probe=joblib.load(cache/'raw_probe.joblib');q=zv[:len(probe)]+reloaded.predict(enc.transform(probe),raw_score=True,num_iteration=n,num_threads=2);error=float(np.max(np.abs(q-z[:len(q)])));assert error<=1e-12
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


def pending(message):
    rows=read(OUT/'fit_ledger.json') if (OUT/'fit_ledger.json').exists() else []
    status='full_fit_complete_inference_pending' if (OUT/'model_bundle/model_bundle_manifest.json').exists() else 'g5_full_fit_complete_booster_pending' if any(r['stage_id']=='full_glm' and r['status']=='complete' for r in rows) else 'calibration_complete_refit_pending' if (OUT/'round_selection.json').exists() else 'code_ready_training_pending'
    state(status,reason=message,execution_status='resource_or_budget_blocked')


def calibration():
    results=[]
    for f in range(1,6):
        gm,gfolder=train_stage(f'cal{f}','glm')
        if gm is None:return False
        if not gm['converged']:state('error_correctness',reason=f'cal{f}: GLM convergence_inconclusive; no rescue');return False
        bm,bfolder=train_stage(f'cal{f}','booster',gfolder)
        if bm is None:return False
        r=dict(fold=f,best_iteration=bm['best_iteration'],evaluated_rounds=bm['evaluated_rounds'],roc_auc=bm['roc_auc'],average_precision=bm['average_precision'],converged=bm['converged'],glm_converged=gm['converged'],glm_n_iter=gm['n_iter'],cap_limited=bm['cap_limited'],glm_fit_seconds=gm['fit_seconds'],booster_fit_seconds=bm['fit_seconds'],glm_columns=gm['matrix']['columns'],native_auc_error=bm['native_auc_error'],reload_margin_max_error=bm['reload_margin_max_error'],glm_checkpoint=str(gfolder.relative_to(ROOT)),booster_checkpoint=str(bfolder.relative_to(ROOT)),glm_checkpoint_sha256=sha256(gfolder/'complete.json'),booster_checkpoint_sha256=sha256(bfolder/'complete.json'))
        results.append(r);atomic_csv(pd.DataFrame(results),OUT/'calibration_fold_results.csv')
        if not bm['converged']:state('error_correctness',reason=f'cal{f}: cap_hit/convergence_inconclusive');return False
    selection=select_rounds(results);selection.update(protocol_sha256=sha256(PROTOCOL),calibration_results_sha256=sha256(OUT/'calibration_fold_results.csv'))
    if (OUT/'round_selection.json').exists():assert read(OUT/'round_selection.json')==selection
    else:publish(OUT/'round_selection.json',selection)
    values=np.array(selection['best_iterations']);publish(OUT/'calibration_diagnostics.json',dict(passed=True,minimum=int(values.min()),median=float(np.median(values)),maximum=int(values.max()),mean=float(values.mean()),standard_deviation=float(values.std(ddof=1)),IQR=float(np.quantile(values,.75)-np.quantile(values,.25)),cap_hit_folds=sum(r['cap_limited'] for r in results),all_converged=True,selection=selection,interpretation='Five training-only calibration folds; median cannot be dominated by one extreme fold. Variability is a stability warning, not independent performance evidence.'))
    state('calibration_complete_refit_pending',selected_rounds=selection['selected_rounds']);return True


def bundle():
    selected=read(OUT/'round_selection.json')['selected_rounds'];gm,gfolder=train_stage('full','glm')
    if gm is None:return False
    if not gm['converged']:state('error_correctness',reason='Full G5 convergence_inconclusive');return False
    publish(OUT/'g5_full_fit_manifest.json',dict(complete=True,rows=699960,checkpoint=str(gfolder.relative_to(ROOT)),checkpoint_sha256=sha256(gfolder/'complete.json'),matrix=gm['matrix'],fit_seconds=gm['fit_seconds'],n_iter=gm['n_iter'],converged=gm['converged'],parameters=gm['parameters']))
    publish(OUT/'glm_convergence.json',dict(converged=gm['converged'],n_iter=gm['n_iter'],warnings=gm['warnings'],max_iter=3000));state('g5_full_fit_complete_booster_pending')
    bm,bfolder=train_stage('full','booster',gfolder,selected)
    if bm is None:return False
    wide=ROOT/gm['cache'];tree=ROOT/bm['cache'];dest=OUT/'model_bundle';dest.mkdir(exist_ok=True)
    inputs={'wide_encoder.joblib':wide/'encoder.joblib','tree_encoder.joblib':tree/'encoder.joblib','tree_schema.json':tree/'schema.json','glm.joblib':gfolder/'glm.joblib','glm_preprocessing.json':gfolder/'preprocessing.json','booster.txt':bfolder/'booster.txt','frozen_protocol.json':PROTOCOL,'feature_schema.json':OUT/'feature_schema.json','feature_registry.csv':OUT/'feature_registry.csv','g5_config.json':OUT/'g5_config.json','booster_config.json':OUT/'booster_config.json','round_selection.json':OUT/'round_selection.json','inference_entrypoint.py':ROOT/'src/g5_boost_full_inference.py'}
    for n,path in inputs.items():copy_component(path,dest/n)
    manifest=dict(complete=True,self_trained=True,train_rows=699960,features=FEATURES,selected_rounds=selected,formula='expit(G5 margin + raw A1 correction)',protocol_sha256=sha256(PROTOCOL),glm_checkpoint=str(gfolder.relative_to(ROOT)),glm_checkpoint_sha256=sha256(gfolder/'complete.json'),booster_checkpoint=str(bfolder.relative_to(ROOT)),booster_checkpoint_sha256=sha256(bfolder/'complete.json'),wide_cache_sha256=sha256(wide/'complete.json'),tree_cache_sha256=sha256(tree/'complete.json'),inputs=read(PROTOCOL)['inputs'],versions=read(PROTOCOL)['versions'],inference_entrypoint='src.g5_boost_full_inference.G5BoostBundle(bundle_directory).predict(raw24_frame)',files={n:sha256(dest/n) for n in inputs})
    if (dest/'model_bundle_manifest.json').exists():assert read(dest/'model_bundle_manifest.json')==manifest
    else:publish(dest/'model_bundle_manifest.json',manifest)
    publish(OUT/'model_bundle_manifest.json',dict(path=str(dest.relative_to(ROOT)),sha256=sha256(dest/'model_bundle_manifest.json'),**manifest));publish(OUT/'full_booster_manifest.json',dict(complete=True,rows=699960,selected_rounds=selected,model_info=bm['model_info'],fit_seconds=bm['fit_seconds'],eval_set_used=False,checkpoint=str(bfolder.relative_to(ROOT)),checkpoint_sha256=sha256(bfolder/'complete.json')))
    state('full_fit_complete_inference_pending');return True


def inference_worker(job,check):
    folder=Path(job['folder']);model=G5BoostBundle(OUT/'model_bundle');components=['glm_margin','glm_probability','correction_margin','final_margin','prediction'];errors={k:0. for k in components};parts={k:[] for k in components};ids=[];start=0
    if job['kind']=='infer':
        rows=read(OUT/'fit_ledger.json');gf=ROOT/next(r['folder'] for r in rows if r['stage_id']=='full_glm' and r['status']=='complete');bf=ROOT/next(r['folder'] for r in rows if r['stage_id']=='full_booster' and r['status']=='complete')
        probe=pd.read_csv(ROOT/'data/raw/test.csv',nrows=1000)[ORIGINAL];got=model.predict(probe);z=np.load(gf/'valid_margin.npy');d=np.load(bf/'correction.npy');references=dict(glm_margin=z,glm_probability=probability(z),correction_margin=d,final_margin=np.load(bf/'valid_margin.npy'),prediction=np.load(bf/'prediction.npy'))
        for k in components:errors[k]=float(np.max(np.abs(got[k]-references[k])));assert errors[k]<=1e-12
    else:
        reference=ROOT/job['reference_folder'];checkpoint(reference);refs={k:np.load(reference/f'{k}.npy',mmap_mode='r') for k in components};refids=np.load(reference/'ids.npy',mmap_mode='r')
    for chunk in pd.read_csv(ROOT/'data/raw/test.csv',chunksize=20000):
        check();assert chunk.columns.tolist()==['id']+ORIGINAL;computed=model.predict(chunk[ORIGINAL]);end=start+len(chunk)
        if job['kind']=='infer':
            ids.append(chunk.id.to_numpy())
            for k in components:parts[k].append(computed[k])
        else:
            np.testing.assert_array_equal(chunk.id,refids[start:end])
            for k in components:errors[k]=max(errors[k],float(np.max(np.abs(computed[k]-refs[k][start:end]))));assert errors[k]<=1e-12
        start=end
    assert start==299984;names=[]
    if job['kind']=='infer':
        for k in components:np.save(folder/f'{k}.npy',np.concatenate(parts[k]));names.append(f'{k}.npy')
        np.save(folder/'ids.npy',np.concatenate(ids));names.append('ids.npy')
    proof=dict(passed=True,process_id=os.getpid(),process_create_time=psutil.Process().create_time(),probe_rows=1000 if job['kind']=='infer' else None,full_vector_rows=299984,errors=errors,model_fits=0,formula='expit(GLM margin + raw correction)')
    publish(folder/'inference_parity.json',proof);names.append('inference_parity.json');check()
    meta=dict(stage_id=job['stage_id'],kind=job['kind'],scope=job['scope'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(folder/'job.json'),rows=299984,model_fits=0,bundle_sha256=sha256(OUT/'model_bundle/model_bundle_manifest.json'),files={n:sha256(folder/n) for n in names})
    if job['kind']=='parity':meta['reference_sha256']=sha256(reference/'complete.json')
    publish(folder/'complete.json',meta)


def predictions():
    m,folder=execute(dict(stage_id='test_inference',kind='infer',scope='test'))
    if m is None:return False
    q,other=execute(dict(stage_id='test_fresh_process_parity',kind='parity',scope='test',reference_folder=str(folder.relative_to(ROOT))))
    if q is None:return False
    one,two=read(folder/'inference_parity.json'),read(other/'inference_parity.json');assert (one['process_id'],one['process_create_time'])!=(two['process_id'],two['process_create_time'])
    publish(OUT/'inference_parity.json',dict(passed=True,in_memory_probe=one,fresh_process_full_vector=two,rows=299984,separate_processes=True))
    ids=np.load(folder/'ids.npy');p=np.load(folder/'prediction.npy');g=np.load(folder/'glm_probability.npy');np.testing.assert_array_equal(ids,pd.read_csv(ROOT/'data/raw/sample_submission.csv',usecols=['id']).id)
    gp=OUT/'g5_test_predictions.csv';bp=OUT/'g5_boost_test_predictions.csv';publish_prediction_csv(gp,ids,g);publish_prediction_csv(bp,ids,p)
    diag={k:distribution(np.load(folder/f'{k}.npy')) for k in ['glm_margin','correction_margin','final_margin']};diag.update(g5=prediction_stats(g),g5_boost=prediction_stats(p),rows=len(p),ids_unique=True,test_statistics_used_for_tuning=False);publish(OUT/'prediction_diagnostics.json',diag)
    submissions={'G5-Boost':create_submission('submission_g5_joint_glm_boost.csv',bp,ids,p,['Self-trained M20.5 full-data G5 + initialized A1 correction'],'expit(G5_margin+raw_tree_correction)')}
    b3=audit_b3();publish(OUT/'b3_provenance_recheck.json',b3)
    if b3['eligible']:
        frame=pd.read_csv(SUB/'submission_b3_glm_boost.csv',float_precision='round_trip');validate_submission(frame,ids);e=fixed_ensemble(frame.is_fraud.to_numpy(),g);ep=OUT/'e20r_test_predictions.csv';publish_prediction_csv(ep,ids,e)
        submissions['E20-R']=create_submission('submission_e20r_b3_g5_logit.csv',ep,ids,e,['Verified existing self-trained M18.5 B3','Self-trained M20.5 standalone G5; NOT G5-Boost'],'expit(.75*logit(clip(B3,1e-6,1-1e-6))+.25*logit(clip(G5,1e-6,1-1e-6)))')
    publish(OUT/'submission_validation.json',submissions);state('g5_boost_and_e20r_submission_ready' if 'E20-R' in submissions else 'g5_boost_submission_ready',secondary_status='ready' if 'E20-R' in submissions else 'e20r_pending_b3_provenance',uploaded=False);return True


def validate_existing_submissions():
    results=read(OUT/'submission_validation.json');assert read(OUT/'inference_parity.json')['passed'];ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id
    for arm,r in results.items():
        verified_hash(ROOT/r['path'],r['sha256']);m=read(ROOT/r['manifest']);assert m['self_generated'] and m['submission_sha256']==r['sha256'] and m['model_bundle_sha256']==sha256(OUT/'model_bundle/model_bundle_manifest.json')
        verified_hash(ROOT/m['prediction_file'],m['prediction_sha256']);r['revalidation']=validate_submission(pd.read_csv(ROOT/r['path'],float_precision='round_trip'),ids)
    return results


if __name__=='__main__':main()
