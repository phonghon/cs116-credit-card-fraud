"""M21.5 frozen GB/B3 inference and submissions. Zero estimator fits."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[n]='2'
import sys,json,argparse,time,threading,traceback,gc,shutil,tempfile,importlib.metadata as metadata
from datetime import datetime,timezone
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,psutil,joblib,lightgbm as lgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
from src.common import ROOT,sha256,load_config
from src.r21_frozen_inference import *
from src.g5_boost_full_inference import G5BoostBundle
from src.b3_full_inference import B3Bundle
from src.glm_initialized_lightgbm import FEATURES
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL
from scripts.run_tabm_pilot import supervise_pilot
from scripts.run_classical_ml_benchmark import atomic_model,atomic_csv,worker_watchdog,telemetry_records
from scripts.catboost_process_tree_watchdog import safe_publish_json
OUT=ROOT/'results/evaluations/milestone21_5_frozen_ensemble_submission';PROTOCOL=OUT/'inference_protocol.json'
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
        except OSError:self.f.close();raise RuntimeError('M21.5 runner/report already running')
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

def save_ledger(rows):
    publish(OUT/'fit_ledger.json',rows);publish(OUT/'stage_ledger.json',rows);atomic_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=['stage_id','scope','kind','status']),OUT/'fit_ledger.csv')

def consumed(rows):return sum(r.get('budget_charge_seconds',r.get('wall_seconds') or 0) for r in rows)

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

def resource_summary(rows):
    details=[]
    for r in rows:
        samples=telemetry_records(ROOT/r['folder']/'supervisor_resources.jsonl');details.append(dict(stage_id=r['stage_id'],kind=r['kind'],scope=r['scope'],status=r['status'],wall_seconds=r.get('wall_seconds'),peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples],default=None)))
    return dict(stages=details,active_worker_seconds=consumed(rows),peak_combined_rss_bytes=max([r['peak_combined_rss_bytes'] for r in details if r['peak_combined_rss_bytes'] is not None],default=None),minimum_available_ram_bytes=min([r['minimum_available_ram_bytes'] for r in details if r['minimum_available_ram_bytes'] is not None],default=None),threads=2,sequential=True)


def state(status,**extra):publish(OUT/'run_state.json',dict(status=status,code_complete=True,estimator_fits=0,Kaggle_uploaded=False,**extra))


def verify():
    p=read(PROTOCOL);verified_hash(PROTOCOL,read(OUT/'protocol_manifest.json')['sha256'])
    assert p['recipe_sha256']==RECIPE_SHA and p['E21_protocol_sha256']==E21_SHA and p['weights']=={'GB':.75,'B3':.25} and p['epsilon']==EPS==1e-6
    assert p['resources']==dict(threads=2,sequential=True,start_available_bytes=START,minimum_available_bytes=MIN,maximum_combined_rss_bytes=RSS,active_worker_seconds=BUDGET)
    for n,h in {**p['inputs'],**p['sources']}.items():verified_hash(ROOT/n,h)
    for n,v in p['versions'].items():assert metadata.version(n)==v
    assert read(OUT/'test_results.json')['passed'];return p


def preflight():
    if PROTOCOL.exists():verify();return True
    OUT.mkdir(exist_ok=True);load_config()
    try:
        e21=verify_e21();bundles={m:audit_bundle(m) for m in ['GB','B3']}
        truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id.to_numpy();template=pd.read_csv(ROOT/'data/raw/sample_submission.csv')
        assert len(truth)==699960 and truth.id.is_unique and set(truth.is_fraud)=={0,1} and len(ids)==299984 and len(np.unique(ids))==len(ids)
        np.testing.assert_array_equal(ids,template.id);assert template.columns.tolist()==['id','is_fraud'] and not np.intersect1d(truth.id,ids).size
        assert pd.read_csv(ROOT/'data/raw/test.csv',nrows=0).columns.tolist()==['id']+ORIGINAL
    except Exception as exc:state('blocked_model_provenance',reason=repr(exc),traceback=traceback.format_exc());publish(OUT/'bundle_audit.json',dict(passed=False,reason=repr(exc)));return False
    publish(OUT/'source_bundle_manifest.json',bundles);publish(OUT/'bundle_audit.json',dict(passed=True,bundles=bundles,E21=e21,estimator_fits=0))
    publish(OUT/'frozen_recipe.json',dict(recipe_id='R21-01',recipe_sha256=RECIPE_SHA,E21_protocol_sha256=E21_SHA,weights=e21['weights'],epsilon=EPS,dtype='float64',formula='expit(.75*logit(clip(p_GB))+.25*logit(clip(p_B3)))',GB='Complete G5 margin + raw correction probability',B3='Complete M18.5 probability',secondary='GB standalone; no R21-02 CSV'))
    publish(OUT/'test_alignment.json',dict(passed=True,train_rows=len(truth),test_rows=len(ids),ids_unique=True,ids_sha256=index_hash(ids),sample_order_equal=True,target_in_test=False))
    if reason(sample()):state('code_ready_inference_pending',reason='Available RAM below2GiB for synthetic preflight');return False
    import unittest
    with (OUT/'preflight_tests.txt').open('w',encoding='utf8') as log:result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_r21_frozen_submission'))
    publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],estimator_fits=0));assert result.wasSuccessful()
    inputs=[ROOT/f'data/raw/{n}.csv' for n in ['train','test','sample_submission']]+[OUT/n for n in ['source_bundle_manifest.json','bundle_audit.json','frozen_recipe.json','test_alignment.json']]+[E21/n for n in ['artifact_manifest.json','frozen_protocol.json','frozen_ensemble_recipes.json','candidate_selection.json','ensemble_results.csv','fold_results.csv','paired_deltas.csv','fit_ledger.json']]
    for source in e21['OOF_sources'].values():
        for kind,rel in source.items():
            folder=ROOT/rel;inputs +=[folder/'complete.json']
            names=['ids.npy','target.npy','fold.npy','GB.npy','B3.npy'] if kind=='audit' else ['R21-01.npy']
            inputs +=[folder/n for n in names]
    for label,b in bundles.items():
        folder=ROOT/b['bundle'];inputs +=[folder/'model_bundle_manifest.json']+[folder/n for n in b['files']]
        for role in ['full_glm_checkpoint','full_booster_checkpoint']:
            stage=ROOT/b[role];inputs +=[stage/'complete.json',stage/'valid_margin.npy',stage/'prediction.npy']
            if role=='full_booster_checkpoint':inputs +=[stage/'correction.npy']
        old=b['persisted']
        if old['eligible']:
            folder=ROOT/old['folder'];inputs +=[ROOT/old['csv'],ROOT/old['submission_manifest'],folder/'complete.json']+[folder/n for n in read(folder/'complete.json')['files']]
    sources=['scripts/run_r21_frozen_submission.py','src/r21_frozen_inference.py','src/r21_frozen_reporting.py','tests/test_r21_frozen_submission.py','src/g5_boost_full_inference.py','src/b3_full_inference.py','src/self_generated_ensemble.py','src/public_methods_math.py','src/plain_joint_glm.py','src/glm_initialized_lightgbm.py','src/per_value_hierarchical_te.py','src/digit_key_target_encoder.py','src/common.py','scripts/run_tabm_pilot.py','scripts/run_classical_ml_benchmark.py','scripts/catboost_process_tree_watchdog.py']
    versions={n:metadata.version(n) for n in ['lightgbm','scikit-learn','numpy','pandas','scipy','joblib','psutil','threadpoolctl']}
    p=dict(milestone='21.5',recipe_sha256=RECIPE_SHA,E21_protocol_sha256=E21_SHA,weights=e21['weights'],epsilon=EPS,dtype='float64',chunksize=25000,test_rows=299984,probe_rows=1000,parity_atol=1e-12,OOF_sources=e21['OOF_sources'],members=bundles,
        resources=dict(threads=2,sequential=True,start_available_bytes=START,minimum_available_bytes=MIN,maximum_combined_rss_bytes=RSS,active_worker_seconds=BUDGET),
        source_policy='Reuse verified own persisted probabilities/components; otherwise inference from unchanged existing full bundle. Never fit models or encoders.',
        submission_names=dict(R21='submission_r21_01_gb75_b325.csv',GB='submission_gb_joint_glm_boost.csv'),no=['new estimator fits','test fitting','new recipe selection','R21-02 CSV','Kaggle upload','seed3407'],versions=versions,inputs={str(n.relative_to(ROOT)):sha256(n) for n in dict.fromkeys(inputs)},sources={n:sha256(ROOT/n) for n in sources})
    publish(PROTOCOL,p);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)));save_ledger([]);publish(OUT/'environment.json',dict(python=sys.executable,versions=versions,resources=sample(),packages_installed=False));state('code_ready_inference_pending',preflight_passed=True);print('Frozen M21.5',sha256(PROTOCOL),flush=True);return True


def checkpoint(folder):
    verify();m=read(folder/'complete.json');j=read(folder/'job.json');assert m['job_sha256']==sha256(folder/'job.json') and m['protocol_sha256']==sha256(PROTOCOL) and m['stage_id']==j['stage_id'] and m['kind']==j['kind']
    for n,h in m['files'].items():verified_hash(folder/n,h)
    for n,h in m.get('external_files',{}).items():verified_hash(ROOT/n,h)
    for n,h in j.get('dependencies',{}).items():verified_hash(ROOT/n,h)
    assert m['estimator_fits']==0
    # Report/checkpoint verification hashes sealed chunk files; it does not regenerate predictions.
    return m


def ledger():
    rows=read(OUT/'stage_ledger.json') if (OUT/'stage_ledger.json').exists() else read(OUT/'fit_ledger.json');changed=False
    for r in rows:
        folder=ROOT/r['folder']
        if (folder/'complete.json').exists():
            checkpoint(folder)
            if r['status']=='complete':assert r['checkpoint_sha256']==sha256(folder/'complete.json')
            else:r.update(status='complete',checkpoint_sha256=sha256(folder/'complete.json'));changed=True
        elif r['status']=='started':r['status']='interrupted';changed=True
        if r.get('wall_seconds') is None:
            if (folder/'supervisor_result.json').exists():r['wall_seconds']=read(folder/'supervisor_result.json')['wall_seconds']
            else:r['budget_charge_seconds']=max([s['elapsed_seconds'] for s in telemetry_records(folder/'supervisor_resources.jsonl')],default=read(folder/'job.json')['remaining_seconds'])+7
            changed=True
    if changed:save_ledger(rows)
    return rows


def pending(message):
    rows=read(OUT/'fit_ledger.json') if (OUT/'fit_ledger.json').exists() else []
    status='inference_partial' if any((OUT/'chunks').glob('*/complete.json')) else 'gb_inference_ready' if any(r['stage_id']=='member_GB' and r['status']=='complete' for r in rows) else 'code_ready_inference_pending'
    state(status,reason=message)


def execute(kind,label=None,seed=None,**extra):
    verify();rows=ledger();stage=kind+('_'+str(label) if label else '_seed'+str(seed) if seed else '');done=[r for r in rows if r['stage_id']==stage and r['status']=='complete']
    if done:checkpoint(ROOT/done[0]['folder']);return ROOT/done[0]['folder']
    remaining=BUDGET-consumed(rows);problem=reason(sample(),True);publish(OUT/f'pre_stage_probe_{stage}.json',dict(resources=sample(),reason=problem,remaining_seconds=remaining))
    if problem or remaining<=0:pending(problem or '3h active-worker budget exhausted');return None
    previous=[r for r in rows if r['stage_id']==stage];folder=OUT/'stages'/f'{stage}_attempt{len(previous)+1}';folder.mkdir(parents=True,exist_ok=False)
    dependencies={str(Path(v).relative_to(ROOT)/'complete.json'):sha256(Path(v)/'complete.json') for k,v in extra.items() if k.endswith('_folder')}
    job=dict(stage_id=stage,kind=kind,label=label,seed=seed,folder=str(folder),protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining,dependencies=dependencies,**{k:str(v) for k,v in extra.items()})
    publish(folder/'job.json',job);rows.append(dict(stage_id=stage,kind=kind,scope=str(label or seed or 'test'),folder=str(folder.relative_to(ROOT)),status='started',estimator_started=False));save_ledger(rows)
    result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining);rows[-1]['wall_seconds']=result['wall_seconds']
    if result['reason'] or result['exit_code']:
        error=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else read(folder/'worker_error.json') if (folder/'worker_error.json').exists() else result
        rows[-1].update(status='interrupted',error=error);save_ledger(rows)
        if any(s in json.dumps(error) for s in ['RAM','RSS','MemoryError','resource_blocked','allocate']):pending(error)
        else:state('error_recipe_parity' if kind=='oof' else 'error_correctness',reason=error)
        return None
    checkpoint(folder);rows[-1].update(status='complete',checkpoint_sha256=sha256(folder/'complete.json'));save_ledger(rows);print('Sealed',stage,flush=True);return folder


def oof_worker(job,folder,check):
    p=verify();seed=job['seed'];source=p['OOF_sources'][str(seed)];audit=ROOT/source['audit'];evaluation=ROOT/source['evaluate'];ids=np.load(audit/'ids.npy');y=np.load(audit/'target.npy');fold=np.load(audit/'fold.npy')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);np.testing.assert_array_equal(ids,truth.id);np.testing.assert_array_equal(y,truth.is_fraud)
    gb=np.load(audit/'GB.npy',mmap_mode='r');b3=np.load(audit/'B3.npy',mmap_mode='r');saved=np.load(evaluation/'R21-01.npy',mmap_mode='r');pred=production_blend(gb,b3);error=float(np.max(np.abs(pred-saved)));assert error<=p['parity_atol']
    results=pd.read_csv(E21/'ensemble_results.csv');expected=results[(results.arm=='R21-01')&(results.seed==seed)].iloc[0];oldfold=pd.read_csv(E21/'fold_results.csv');records=[]
    for f in [1,2,3]:
        check();mask=fold==f;auc=float(roc_auc_score(y[mask],pred[mask]));ap=float(average_precision_score(y[mask],pred[mask]));gb_auc=float(roc_auc_score(y[mask],gb[mask]));old=oldfold[(oldfold.arm=='R21-01')&(oldfold.seed==seed)&(oldfold.fold==f)].iloc[0]
        assert abs(auc-old.roc_auc)<=p['parity_atol'] and abs(ap-old.average_precision)<=p['parity_atol'];records.append(dict(fold=f,roc_auc=auc,average_precision=ap,delta_vs_GB=auc-gb_auc))
    auc=float(np.mean([r['roc_auc'] for r in records]));assert abs(auc-expected.mean_auc)<=p['parity_atol'] and all(r['delta_vs_GB']>0 for r in records)
    publish(folder/'replay.json',dict(passed=True,seed=seed,rows=len(pred),pointwise_parity=True,pointwise_max_error=error,mean_fold_auc=auc,mean_fold_AP=float(np.mean([r['average_precision'] for r in records])),folds=records,recipe_sha256=RECIPE_SHA,weights=p['weights'],epsilon=EPS,estimator_fits=0))


def independent_components(label,bundle,raw,rounds):
    folder=Path(bundle);design,glm=joblib.load(folder/'glm.joblib');booster=lgb.Booster(model_file=str(folder/'booster.txt'))
    assert booster.feature_name()==FEATURES and booster.num_trees()==rounds
    if label=='GB':
        wide=joblib.load(folder/'wide_encoder.joblib');encoder=joblib.load(folder/'tree_encoder.joblib');x=design.transform(raw,wide.transform(raw));tree=encoder.transform(raw)
        expected=read(folder/'glm_preprocessing.json')['names'];assert design.names==expected and glm.n_features_in_==len(expected) and len(set(expected))==len(expected)
    else:
        encoder=joblib.load(folder/'encoder.joblib');tree=encoder.transform(raw);gx=tree.copy(deep=False)
        for c in CATEGORICAL:gx[c]=raw[c].to_numpy()
        x=design.transform(gx)
    z=glm.decision_function(x);correction=booster.predict(tree,raw_score=True,num_iteration=rounds,num_threads=2);final=z+correction
    return dict(glm_margin=z,correction_margin=correction,final_margin=final,prediction=expit(final),sparse_columns=x.shape[1],sparse_dtype=str(x.dtype))


def probe_worker(job,folder,check):
    p=verify();label=job['label'];source=p['members'][label];bundle=ROOT/source['bundle'];raw=pd.read_csv(ROOT/'data/raw/test.csv',nrows=p['probe_rows'])[ORIGINAL];check();model=(G5BoostBundle if label=='GB' else B3Bundle)(bundle);computed=model.predict(raw);check();manual=independent_components(label,bundle,raw,source['selected_rounds']);errors={}
    fullglm=ROOT/source['full_glm_checkpoint'];fullboost=ROOT/source['full_booster_checkpoint'];references=dict(glm_margin=np.load(fullglm/'valid_margin.npy'),correction_margin=np.load(fullboost/'correction.npy'),final_margin=np.load(fullboost/'valid_margin.npy'),prediction=np.load(fullboost/'prediction.npy'))
    for key in references:
        errors['independent_'+key]=float(np.max(np.abs(computed[key]-manual[key])));errors['original_fullfit_probe_'+key]=float(np.max(np.abs(computed[key]-references[key])));assert errors['independent_'+key]<=p['parity_atol'] and errors['original_fullfit_probe_'+key]<=p['parity_atol']
    del manual;gc.collect();chunk_tests=[]
    for size in [137,251]:
        parts={k:[] for k in references}
        for start in range(0,len(raw),size):
            check();q=model.predict(raw.iloc[start:start+size])
            for key in parts:parts[key].append(q[key])
        error=max(float(np.max(np.abs(np.concatenate(v)-computed[k]))) for k,v in parts.items());assert error<=p['parity_atol'];chunk_tests.append(dict(chunksize=size,rows=len(raw),maximum_error=error))
    if source['persisted']['eligible']:
        old=np.load(ROOT/source['persisted']['folder']/'prediction.npy',mmap_mode='r')[:len(raw)];error=float(np.max(np.abs(old-computed['prediction'])));assert error<=p['parity_atol'];errors['persisted_probability']=error
    publish(folder/'probe.json',dict(passed=True,label=label,rows=len(raw),process_id=os.getpid(),bundle_sha256=source['bundle_manifest_sha256'],selected_rounds=source['selected_rounds'],errors=errors,chunk_tests=chunk_tests,formula='expit(GLM_margin+raw_correction)',model_fits=0,full_test_model_inference_executed=False))


def member_worker(job,folder,check):
    p=verify();label=job['label'];source=p['members'][label];old=source['persisted'];check()
    names=['ids','glm_margin','correction_margin','prediction']
    if old['eligible']:
        origin=ROOT/old['folder']
        for name in names:copy_component(origin/(name+'.npy'),folder/(name+'.npy'));check()
        method='verified_self_generated_persisted_prediction_reuse';full_inference=False
    else:
        model=(G5BoostBundle if label=='GB' else B3Bundle)(ROOT/source['bundle']);parts={name:[] for name in names}
        with pd.read_csv(ROOT/'data/raw/test.csv',chunksize=p['chunksize']) as reader:
            for chunk in reader:
                check();assert chunk.columns.tolist()==['id']+ORIGINAL;pred=model.predict(chunk[ORIGINAL]);parts['ids'].append(chunk.id.to_numpy())
                for name in names[1:]:parts[name].append(pred[name])
        for name,arrays in parts.items():np.save(folder/(name+'.npy'),np.concatenate(arrays))
        method='fresh_inference_from_existing_frozen_full_data_bundle';full_inference=True
    ids=np.load(folder/'ids.npy',mmap_mode='r');glm=np.load(folder/'glm_margin.npy',mmap_mode='r');correction=np.load(folder/'correction_margin.npy',mmap_mode='r');prediction=np.load(folder/'prediction.npy',mmap_mode='r');expected=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id.to_numpy();np.testing.assert_array_equal(ids,expected)
    assert len(prediction)==p['test_rows'] and np.isfinite(glm).all() and np.isfinite(correction).all();error=float(np.max(np.abs(expit(glm+correction)-prediction)));assert error<=p['parity_atol'];canonical_prediction(pd.DataFrame(dict(id=ids,is_fraud=prediction)),expected)
    publish(folder/'member_source.json',dict(passed=True,label=label,rows=len(ids),method=method,full_test_model_inference_executed=full_inference,bundle_sha256=source['bundle_manifest_sha256'],source_prediction_sha256=sha256(folder/'prediction.npy'),source_csv_sha256=old.get('csv_sha256'),reconstruction_max_error=error,source_self_generated=True,estimator_fits=0))


def chunks_worker(job,folder,check):
    p=verify();gf,bf=Path(job['gb_folder']),Path(job['b3_folder']);checkpoint(gf);checkpoint(bf);gb={k:np.load(gf/(k+'.npy'),mmap_mode='r') for k in ['ids','glm_margin','correction_margin','prediction']};b3=np.load(bf/'prediction.npy',mmap_mode='r');np.testing.assert_array_equal(gb['ids'],np.load(bf/'ids.npy',mmap_mode='r'));rows=[];position=0
    with pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id'],chunksize=p['chunksize']) as reader:
        for frame in reader:
            ids=frame.id.to_numpy();start=position;stop=start+len(ids);np.testing.assert_array_equal(ids,gb['ids'][start:stop]);key=chunk_identity(sha256(PROTOCOL),start,stop,ids);key.update(gb_checkpoint_sha256=sha256(gf/'complete.json'),b3_checkpoint_sha256=sha256(bf/'complete.json'));dest=OUT/'chunks'/f'{start:06d}';dest.mkdir(parents=True,exist_ok=True)
            if (dest/'complete.json').exists():meta=validate_chunk(dest,key,ids)
            else:
                check();started=time.perf_counter();available=sample();a=gb['prediction'][start:stop];b=b3[start:stop];values=dict(id=ids,gb_glm_margin=gb['glm_margin'][start:stop],gb_raw_correction=gb['correction_margin'][start:stop],gb_probability=a,b3_probability=b,r21_probability=production_blend(a,b));atomic_npz(dest/'predictions.npz',values)
                meta=dict(complete=True,key=key,chunk_sha256=sha256(dest/'predictions.npz'),seconds=time.perf_counter()-started,resources=available,completed_utc=now(),source_mode='Existing verified full-data member probabilities/components; production blend executed here',estimator_fits=0);publish(dest/'complete.json',meta);validate_chunk(dest,key,ids)
            rows.append(dict(chunk_index=len(rows),start=start,stop=stop,rows=len(ids),status='complete',chunk_sha256=meta['chunk_sha256'],checkpoint=str(dest.relative_to(ROOT)),checkpoint_sha256=sha256(dest/'complete.json'),wall_seconds=meta['seconds'],available_ram_bytes=meta['resources']['available_ram_bytes'],rss_bytes=meta['resources']['rss_bytes']));atomic_csv(pd.DataFrame(rows),OUT/'chunk_ledger.csv');position=stop
    assert position==p['test_rows'];publish(folder/'chunks.json',dict(passed=True,rows=position,chunks=len(rows),chunk_size=p['chunksize'],source_GB_sha256=sha256(gf/'prediction.npy'),source_B3_sha256=sha256(bf/'prediction.npy'),completed_chunk_metadata=rows,estimator_fits=0))


def worker(path):
    verify();job=read(path);folder=Path(job['folder']);assert folder.parent==OUT/'stages' and job['protocol_sha256']==sha256(PROTOCOL);job['worker_started_unix']=time.time();stop=threading.Event();initial=psutil.Process().cpu_times()
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    monitor=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);monitor.start()
    def check():
        if not monitor.is_alive():raise RuntimeError('Watchdog died')
        problem=reason(sample())
        if problem:raise MemoryError(problem)
    try:
        with threadpool_limits(limits=2),no_fitting():
            check();dict(oof=oof_worker,probe=probe_worker,member=member_worker,chunks=chunks_worker)[job['kind']](job,folder,check);check();cpu=psutil.Process().cpu_times();files=[p for p in folder.iterdir() if p.is_file() and (p.suffix in ['.npy','.csv'] or p.name in ['replay.json','probe.json','member_source.json','chunks.json'])]
            external={str(f.relative_to(ROOT)):sha256(f) for f in (OUT/'chunks').glob('*/*') if f.is_file() and f.name in ['complete.json','predictions.npz']} if job['kind']=='chunks' else {}
            publish(folder/'complete.json',dict(stage_id=job['stage_id'],kind=job['kind'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(path),estimator_fits=0,cpu_user_seconds=cpu.user,cpu_system_seconds=cpu.system,work_cpu_seconds=cpu.user+cpu.system-initial.user-initial.system,files={p.name:sha256(p) for p in files},external_files=external))
    except BaseException as exc:publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();monitor.join(timeout=5)


def assemble_submissions(gf,bf,chunkfolder):
    p=verify();checkpoint(gf);checkpoint(bf);checkpoint(chunkfolder);records=read(chunkfolder/'chunks.json')['completed_chunk_metadata'];parts={k:[] for k in CHUNK_KEYS}
    for row in records:
        folder=ROOT/row['checkpoint'];values=np.load(folder/'predictions.npz',allow_pickle=False)
        for key in parts:parts[key].append(values[key].copy())
        values.close()
    data={k:np.concatenate(v) for k,v in parts.items()};ids=data['id'];expected=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id.to_numpy();np.testing.assert_array_equal(ids,expected);np.testing.assert_array_equal(ids,pd.read_csv(ROOT/'data/raw/sample_submission.csv').id)
    assert len(ids)==p['test_rows'];np.testing.assert_array_equal(data['r21_probability'],production_blend(data['gb_probability'],data['b3_probability']))
    outpaths={label:OUT/name for label,name in [('GB','gb_test_predictions.csv'),('R21','r21_01_test_predictions.csv')]}
    publish_prediction_csv(outpaths['GB'],ids,data['gb_probability']);publish_prediction_csv(outpaths['R21'],ids,data['r21_probability'])
    diag=dict(rows=len(ids),unique_ids=len(np.unique(ids)),ids_order_equal=True,GB=prediction_stats(data['gb_probability']),B3=prediction_stats(data['b3_probability']),R21=prediction_stats(data['r21_probability']),NaN=0,Inf=0,test_statistics_used_for_tuning=False)
    publish(OUT/'prediction_diagnostics.json',diag);subdir=ROOT/'results/submissions';subdir.mkdir(exist_ok=True);results={}
    for label,probability in [('R21',data['r21_probability']),('GB',data['gb_probability'])]:
        path=subdir/p['submission_names'][label];validation=publish_prediction_csv(path,ids,probability);manifest_path=path.with_name(path.stem+'_manifest.json');source_members=['GB','B3'] if label=='R21' else ['GB'];old=read(manifest_path) if manifest_path.exists() else None
        manifest=dict(submission_filename=str(path.relative_to(ROOT)),target_model_recipe='R21-01' if label=='R21' else 'GB standalone diagnostic',E21_frozen_recipe_sha256=RECIPE_SHA,E21_protocol_sha256=E21_SHA,blend_applied=label=='R21',weights=p['weights'] if label=='R21' else dict(GB=1.),epsilon=EPS if label=='R21' else None,
            input_test_sha256=sha256(ROOT/'data/raw/test.csv'),training_data_sha256=sha256(ROOT/'data/raw/train.csv'),full_data_model_bundle_hashes={m:p['members'][m]['bundle_manifest_sha256'] for m in source_members},
            source_prediction_hashes={m:sha256((gf if m=='GB' else bf)/'prediction.npy') for m in source_members},source_original_csv_hashes={m:p['members'][m]['persisted'].get('csv_sha256') for m in source_members},
            output_csv_sha256=sha256(path),prediction_file=str(outpaths[label].relative_to(ROOT)),prediction_file_sha256=sha256(outpaths[label]),model_execution_environment=dict(python=sys.executable,versions=p['versions']),rows=len(ids),distinct_id_count=len(np.unique(ids)),probability_statistics=prediction_stats(probability),inference_timestamp=old['inference_timestamp'] if old else now(),
            inference_code_hashes={n:sha256(ROOT/n) for n in ['scripts/run_r21_frozen_submission.py','src/r21_frozen_inference.py','src/g5_boost_full_inference.py','src/b3_full_inference.py','src/self_generated_ensemble.py']},chunksize=p['chunksize'],chunks=len(records),chunk_ledger_sha256=sha256(OUT/'chunk_ledger.csv'),source_self_generated=True,estimator_fits=0,Kaggle_upload_occurred=False,submission_status='generated_not_submitted',inference_protocol_sha256=sha256(PROTOCOL),member_source_modes={m:read((gf if m=='GB' else bf)/'member_source.json')['method'] for m in source_members})
        if old:assert old==manifest,'Existing submission manifest differs; do not overwrite'
        else:publish(manifest_path,manifest)
        results[label]=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),manifest=str(manifest_path.relative_to(ROOT)),manifest_sha256=sha256(manifest_path),validation=validation,status='generated_not_submitted')
    publish(OUT/'submission_validation.json',results);publish(OUT/'submission_manifest.json',dict(submissions=results,protocol_sha256=sha256(PROTOCOL),estimator_fits=0,Kaggle_uploaded=False));state('r21_and_gb_submission_ready',chunks=len(records),rows=len(ids),source_reuse={m:read((gf if m=='GB' else bf)/'member_source.json')['method'] for m in ['GB','B3']})


def run():
    replays=[]
    for seed in [42,2026]:
        folder=execute('oof',seed=seed)
        if folder is None:return
        replays.append(read(folder/'replay.json'))
    publish(OUT/'oof_recipe_replay.json',dict(passed=True,pointwise_parity=True,seeds=replays,positive_folds=6,recipe_sha256=RECIPE_SHA,estimator_fits=0));probes={}
    for label in ['GB','B3']:
        folder=execute('probe',label=label)
        if folder is None:return
        probes[label]=read(folder/'probe.json')
    publish(OUT/'inference_parity.json',dict(passed=True,new_M215_probe=probes,new_probe_rows_per_model=1000,new_full_test_model_reload_pass_claimed=False,historical_full_vector_parity={m:read(PROTOCOL)['members'][m]['persisted'].get('historical_full_vector_parity') for m in ['GB','B3']},interpretation='Fresh process probes against independent components/original full-fit probe; complete saved vectors verified by original provenance and full pointwise margin reconstruction. Chunk blend executed in M21.5.'))
    gf=execute('member',label='GB')
    if gf is None:return
    state('gb_inference_ready',rows=299984)
    bf=execute('member',label='B3')
    if bf is None:return
    cf=execute('chunks',gb_folder=gf,b3_folder=bf)
    if cf is None:return
    assemble_submissions(gf,bf,cf)


def validate_submissions():
    verify();results=read(OUT/'submission_validation.json');ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id.to_numpy();assert set(results)=={'R21','GB'}
    for label,row in results.items():
        verified_hash(ROOT/row['path'],row['sha256']);verified_hash(ROOT/row['manifest'],row['manifest_sha256']);manifest=read(ROOT/row['manifest']);assert manifest['output_csv_sha256']==row['sha256'] and manifest['estimator_fits']==0 and not manifest['Kaggle_upload_occurred'] and manifest['E21_frozen_recipe_sha256']==RECIPE_SHA
        verified_hash(ROOT/manifest['prediction_file'],manifest['prediction_file_sha256']);frame=pd.read_csv(ROOT/row['path'],float_precision='round_trip');validate_submission(frame,ids)
        np.testing.assert_array_equal(frame.is_fraud,pd.read_csv(ROOT/manifest['prediction_file'],float_precision='round_trip').is_fraud)
    return dict(passed=True,rows=len(ids),submissions=results,estimator_fits=0,model_inference_runs=0)


def report():
    from src.r21_frozen_reporting import generate
    if PROTOCOL.exists():
        verify();rows=ledger();resources=resource_summary(rows);resources['worker_cpu_user_seconds']=sum(read(ROOT/r['folder']/'complete.json').get('cpu_user_seconds',0.) for r in rows if r['status']=='complete');resources['worker_cpu_system_seconds']=sum(read(ROOT/r['folder']/'complete.json').get('cpu_system_seconds',0.) for r in rows if r['status']=='complete');publish(OUT/'resource_usage.json',resources)
        result=dict(state=read(OUT/'run_state.json'),protocol_sha256=sha256(PROTOCOL),recipe_sha256=RECIPE_SHA,worker_attempts=len(rows),completed_workers=sum(r['status']=='complete' for r in rows),estimator_fits=0,resources=resources)
    else:result=dict(state=read(OUT/'run_state.json'),protocol_sha256=None,recipe_sha256=RECIPE_SHA,worker_attempts=0,completed_workers=0,estimator_fits=0,resources=dict(probe=sample()))
    publish(OUT/'milestone_summary.json',result);generate(OUT,result)


def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','run','report','validate-submissions']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--worker',type=Path,help=argparse.SUPPRESS);a=parser.parse_args()
    if a.worker:worker(a.worker);return
    with Lock():
        if a.report:report();return
        if a.validate_submissions:print(json.dumps(validate_submissions()),flush=True);return
        if not preflight():report();return
        try:
            if a.preflight:
                replays=[]
                for seed in [42,2026]:
                    folder=execute('oof',seed=seed)
                    if folder is None:return
                    replays.append(read(folder/'replay.json'))
                publish(OUT/'oof_recipe_replay.json',dict(passed=True,pointwise_parity=True,seeds=replays,positive_folds=6,recipe_sha256=RECIPE_SHA,estimator_fits=0))
            else:run()
        except BaseException as exc:state('error_correctness',reason=repr(exc),traceback=traceback.format_exc());raise
        finally:report()


if __name__=='__main__':main()
