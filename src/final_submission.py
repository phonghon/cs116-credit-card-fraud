"""E27: immutable full-data inference, zero-fit guards, exact historical parity."""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[_key]='2'
import json,time,gc,threading,uuid,importlib.metadata as metadata
from pathlib import Path
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
import numpy as np,pandas as pd,psutil,joblib,lightgbm as lgb
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits,threadpool_info
from src.common import ROOT,sha256,save_json
from src.r21_frozen_inference import audit_bundle,no_fitting,production_blend,atomic_npz,RECIPE_SHA
from src.g5_boost_full_inference import G5BoostBundle
from src.b3_full_inference import B3Bundle,validate_submission,prediction_stats
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL,NUMERIC,BOOLEAN,validate_frame
from src.glm_initialized_lightgbm import FEATURES
from src.public_methods_math import logit as historical_logit,index_hash

OUT=ROOT/'results/evaluations/experiment27_final_submission'
CONFIG=ROOT/'configs/experiment27_final_submission_protocol.json'
SUBMISSION=ROOT/'results/submissions/submission_final_r21_01_e27.csv'
NOTEBOOK=ROOT/'notebooks/27_final_integrity_submission.ipynb'
E25=ROOT/'results/evaluations/experiment25_final_ensemble'
E26=ROOT/'results/evaluations/experiment26_locked_confirmation'
HISTORICAL=ROOT/'results/submissions/submission_r21_01_gb75_b325.csv'
E25_SHA='8a92a77530f5dad014ed27bb9bc5ed03b1498d43c92e492db2233795f93da629'
E26_SHA='2396cd57711dbe5b7e281c583c937032b32ef1405f8e2829ad7768a51d8dfddd'
NEW_SOURCES=['src/final_submission.py','src/final_submission_reporting.py','scripts/run_experiment27_final_submission.py','tests/test_final_submission.py']
DEPENDENCIES=['src/r21_frozen_inference.py','src/g5_boost_full_inference.py','src/b3_full_inference.py','src/self_generated_ensemble.py','src/public_methods_math.py','src/plain_joint_glm.py','src/glm_initialized_lightgbm.py','src/per_value_hierarchical_te.py','src/digit_key_target_encoder.py','src/common.py','src/locked_confirmation.py']
KEYS=['glm_margin','correction_margin','final_margin','prediction']

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def relative(path):return str(Path(path).relative_to(ROOT))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');save_json(tmp,value);os.replace(tmp,path)
def array_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as stream:np.save(stream,value,allow_pickle=False);stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)
def csv_save(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf8',newline='') as stream:frame.to_csv(stream,index=False);stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)
def checked(files):
    for name,h in files.items():
        if not (ROOT/name).is_file() or sha256(ROOT/name)!=h:raise ValueError('SHA256 mismatch: '+name)

@contextmanager
def inference_only():
    def forbidden(*args,**kwargs):raise RuntimeError('E27 forbids every training/update call')
    with no_fitting(),ExitStack() as stack:
        stack.enter_context(patch.object(lgb,'train',forbidden));stack.enter_context(patch.object(lgb.Booster,'update',forbidden));yield

class Lock:
    def __enter__(self):
        import msvcrt
        OUT.mkdir(parents=True,exist_ok=True);self.file=(OUT/'runner.lock').open('a+b');self.file.seek(0,2)
        if not self.file.tell():self.file.write(b'0');self.file.flush()
        self.file.seek(0)
        try:msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:self.file.close();raise RuntimeError('E27 worker already active: monitor it instead of launching a duplicate')
        save(OUT/'runner_owner.json',dict(pid=os.getpid(),create_time=psutil.Process().create_time(),command=psutil.Process().cmdline()));return self
    def __exit__(self,*args):
        import msvcrt
        self.file.seek(0);msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1);self.file.close()

def resources():
    p=psutil.Process();m=p.memory_info();c=p.cpu_times()
    return dict(time_unix=time.time(),rss_bytes=m.rss,private_bytes=getattr(m,'private',0),available_ram_bytes=psutil.virtual_memory().available,cpu_seconds=c.user+c.system)

class Measured:
    def __init__(self,name):self.name=name
    def __enter__(self):
        self.start=resources();self.peak=self.start['rss_bytes'];self.private=self.start['private_bytes'];self.minimum=self.start['available_ram_bytes'];self.stop=threading.Event();self.samples=0
        def watch():
            while not self.stop.wait(.5):
                s=resources();self.peak=max(self.peak,s['rss_bytes']);self.private=max(self.private,s['private_bytes']);self.minimum=min(self.minimum,s['available_ram_bytes']);self.samples+=1
                if self.samples%20==0:save(OUT/'heartbeat.json',dict(stage=self.name,**s))
        self.thread=threading.Thread(target=watch,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join();s=resources();save(OUT/'resources'/f'{self.name}.json',dict(stage=self.name,wall_seconds=s['time_unix']-self.start['time_unix'],CPU_seconds=s['cpu_seconds']-self.start['cpu_seconds'],peak_sampled_RSS_bytes=max(self.peak,s['rss_bytes']),peak_sampled_private_bytes=max(self.private,s['private_bytes']),minimum_available_RAM_bytes=min(self.minimum,s['available_ram_bytes']),sampling_seconds=.5,CPU_pools=threadpool_info(),memory_threshold=None))

def state(status,**details):save(OUT/'run_state.json',dict(status=status,finalist='R21-01',estimator_fits=0,Kaggle_uploaded=False,**details))

def snapshot():
    path=OUT/'historical_input_manifest.json'
    if path.exists():return read(path)
    # Revalidate every previously verified historical/E26 file once; reuse those freshly
    # computed hashes when composing the superset snapshot rather than double hashing.
    known={}
    for name in ['historical_input_manifest.json','artifact_manifest.json']:
        for n,h in read(E26/name).items():known[str(Path(n))]=h
    checked(known)
    owned={*NEW_SOURCES,relative(CONFIG).replace('\\','/'),relative(SUBMISSION).replace('\\','/'),relative(NOTEBOOK).replace('\\','/')};result={}
    for f in sorted(ROOT.rglob('*')):
        if not f.is_file() or OUT in f.parents or any(n in f.parts for n in ['.git','__pycache__','.ipynb_checkpoints','.pytest_cache']):continue
        n=relative(f)
        if n.replace('\\','/') not in owned:result[n]=known.get(n) or sha256(f)
    save(path,result);return result

def inspect_inputs():
    paths=[E26/n for n in ['experiment27_handoff.md','final_report_vi.md','independent_validation.json','final_validation.json','locked_protocol.json','artifact_manifest.json','reporting_recovery_amendment.json','reporting_recovery_amendment_manifest.json']]
    paths +=[E25/n for n in ['locked_finalist_recipe.json','full_data_readiness.json','finalist_decision.json']]
    for label in ['GB','B3']:
        parent=ROOT/'results/evaluations'/('milestone20_5_g5_boost_full_refit' if label=='GB' else 'milestone18_5_b3_full_refit')
        paths +=[parent/'model_bundle'/'frozen_protocol.json',parent/'model_bundle'/'model_bundle_manifest.json',parent/'inference_parity.json']
    records=[]
    for path in paths:
        text=path.read_text(encoding='utf8');records.append(dict(path=relative(path),sha256=sha256(path),characters_read=len(text)))
    save(OUT/'source_inspection.json',records)
    assert sha256(ROOT/'configs/experiment25_final_ensemble_protocol.json')==E25_SHA
    assert sha256(ROOT/'configs/experiment26_locked_confirmation_protocol.json')==E26_SHA
    from src.locked_confirmation import verify_protocol as verify_E26
    verify_E26();assert read(E26/'run_state.json')['status']=='confirmation_completed' and read(E26/'independent_validation.json')['passed']
    finalist=read(E25/'locked_finalist_recipe.json');assert finalist['finalist']=='R21-01' and finalist['weights']==dict(GB=.75,B3=.25) and finalist['epsilon']==1e-6
    assert read(E25/'finalist_decision.json')['finalist']=='R21-01';return paths,finalist

def schema_validation(bundles):
    test=pd.read_csv(ROOT/'data/raw/test.csv');train_header=pd.read_csv(ROOT/'data/raw/train.csv',nrows=0).columns.tolist();sample=pd.read_csv(ROOT/'data/raw/sample_submission.csv')
    assert test.columns.tolist()==['id']+ORIGINAL and train_header==['id']+ORIGINAL+['is_fraud'];assert len(test)==299984
    validate_frame(test[ORIGINAL]);assert test.id.is_unique and not test.id.isna().any();assert sample.columns.tolist()==['id','is_fraud'];np.testing.assert_array_equal(test.id,sample.id)
    train_ids=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id']).id.to_numpy();assert len(train_ids)==699960 and not np.intersect1d(train_ids,test.id).size
    categories={}
    for model,b in bundles.items():
        folder=ROOT/b['bundle'];schema=read(folder/('tree_schema.json' if model=='GB' else 'schema.json'));assert schema['features']==FEATURES
        categories[model]={c:dict(training_categories=schema['categories'][c],test_unique=sorted(test[c].unique().tolist()),unknown_test_rows=int((~test[c].isin(schema['categories'][c])).sum()),policy='train-fitted native category mapping; GLM OHE ignore_unknown; no fitting') for c in CATEGORICAL}
    result=dict(passed=True,test_rows=len(test),train_rows=699960,columns=test.columns.tolist(),predictors=ORIGINAL,raw_feature_count=24,correction_features=FEATURES,target_column='is_fraud',target_in_test=False,sample_columns=sample.columns.tolist(),ID_unique=True,ID_missing=0,ID_order_equals_template=True,ID_sha256=index_hash(test.id),dtypes={c:str(t) for c,t in test.dtypes.items()},missing_values={c:int(n) for c,n in test.isna().sum().items()},categories=categories,numeric_columns=NUMERIC,boolean_columns=BOOLEAN,numeric_policy='exact original bundle scalers and GB log1p semantics; float64; test transform only',row_reordering=False)
    save(OUT/'test_schema_validation.json',result);array_save(OUT/'test_ids.npy',test.id.to_numpy());return result

def verify():
    p=read(CONFIG);h=read(OUT/'protocol_manifest.json')['sha256']
    if sha256(CONFIG)!=h or sha256(OUT/'locked_protocol.json')!=h:raise ValueError('E27 frozen protocol mismatch')
    checked(p['sources']);checked(p['inputs'])
    assert p['weights']==dict(GB=.75,B3=.25) and p['epsilon']==1e-6 and p['submission_representation']=='probability from frozen production_blend'
    for name,version in p['versions'].items():assert metadata.version(name)==version
    return p

def preflight():
    OUT.mkdir(parents=True,exist_ok=True)
    if CONFIG.exists():return verify()
    state('preflight_running');snapshot();paths,finalist=inspect_inputs()
    with inference_only():bundles={label:audit_bundle(label) for label in ['GB','B3']}
    for m,b in bundles.items():assert b['bundle_manifest_sha256']==finalist['components'][m]['bundle_manifest_sha256'] and b['selected_rounds']==(279 if m=='GB' else 1110) and b['persisted']['eligible']
    save(OUT/'model_bundle_integrity.json',dict(passed=True,bundles=bundles,unchanged_full_data_models=True,estimator_fits=0))
    schema=schema_validation(bundles);paths +=[ROOT/f'data/raw/{n}.csv' for n in ['train','test','sample_submission']]
    paths +=[HISTORICAL,HISTORICAL.with_name(HISTORICAL.stem+'_manifest.json')]
    old=read(paths[-1]);assert old['output_csv_sha256']==sha256(HISTORICAL) and old['weights']==dict(GB=.75,B3=.25) and old['epsilon']==1e-6 and old['E21_frozen_recipe_sha256']==RECIPE_SHA
    for b in bundles.values():
        folder=ROOT/b['bundle'];paths +=[folder/'model_bundle_manifest.json']+[folder/n for n in b['files']]
        persisted=b['persisted'];paths +=[ROOT/persisted['csv'],ROOT/persisted['submission_manifest'],ROOT/persisted['folder']/'complete.json']
        paths +=[ROOT/persisted['folder']/n for n in read(ROOT/persisted['folder']/'complete.json')['files']]
    p=dict(experiment=27,finalist='R21-01',recipe_sha256=RECIPE_SHA,E25_protocol_sha256=E25_SHA,E26_protocol_sha256=E26_SHA,E25_finalist_sha256=sha256(E25/'locked_finalist_recipe.json'),weights=dict(GB=.75,B3=.25),epsilon=1e-6,
      members=bundles,test_rows=299984,test_ID_sha256=schema['ID_sha256'],original_features=ORIGINAL,tree_features=FEATURES,chunksize=25000,probe_rows=1000,
      submission_representation='probability from frozen production_blend',historical_math='np.log(q)-np.log1p(-q), GB then B3 weighted accumulation, expit once',explicit_math='scipy.special.logit + expit diagnostic',
      parity=dict(historical_probabilities_atol=0,model_reload_atol=0,chunk_vs_whole_atol=0,alternative_scipy_implementation_atol=1e-12,ID_mismatches_allowed=0),
      resources=dict(threads=2,sequential=True,minimum_Available_RAM=None,maximum_RSS=None,wall_time_limit=None,paging=True),
      recovery='Atomic per-model per25000-row fresh inference checkpoints pinned to protocol/data/source/bundle/ID range; complete verified stages reused; no refit or silently stale output',
      submission_path=relative(SUBMISSION),historical_submission_sha256=sha256(HISTORICAL),no=['model or preprocessor fitting','new validation seed','weight or leaderboard tuning','automatic Kaggle upload','historical overwrite','another experiment'],
      sources={n:sha256(ROOT/n) for n in NEW_SOURCES+DEPENDENCIES},inputs={relative(n).replace('\\','/'):sha256(n) for n in dict.fromkeys(paths)},versions={n:metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','lightgbm','joblib','psutil','threadpoolctl','nbformat','jupyter_client','ipykernel']},freeze_unix=time.time(),run_id=uuid.uuid4().hex)
    save(CONFIG,p);save(OUT/'locked_protocol.json',p);save(OUT/'protocol_manifest.json',dict(sha256=sha256(CONFIG)));(OUT/'protocol_sha256.txt').write_text(sha256(CONFIG)+'\n',encoding='utf8')
    save(OUT/'source_integrity.json',dict(passed=True,E25_protocol_sha256=E25_SHA,E26_protocol_sha256=E26_SHA,E26_reporting_recovery_honored=True,sources=p['sources'],inputs=p['inputs'],packages_installed=False));state('protocol_frozen',protocol_sha256=sha256(CONFIG));print('FROZEN E27',sha256(CONFIG),flush=True);return verify()

def difference(actual,expected,ids,reference_ids,atol=0):
    a,b=np.asarray(actual,np.float64),np.asarray(expected,np.float64);ids,reference_ids=np.asarray(ids),np.asarray(reference_ids)
    if a.shape!=b.shape or ids.shape!=reference_ids.shape or a.shape!=ids.shape:raise ValueError('Parity row shape mismatch')
    mismatch=int(np.count_nonzero(ids!=reference_ids));nonfinite=int(np.count_nonzero(~np.isfinite(a))+np.count_nonzero(~np.isfinite(b)))
    if mismatch or nonfinite:raise ValueError(f'Parity invalid IDs={mismatch}, nonfinite={nonfinite}')
    d=np.abs(a-b);r=dict(compared_rows=len(a),maximum_absolute_difference=float(d.max()),mean_absolute_difference=float(d.mean()),mismatched_IDs=mismatch,nonfinite_scores=nonfinite,exact_equal=bool(np.array_equal(a,b)),differing_values=int(np.count_nonzero(a!=b)),tolerance=atol,passed=bool(d.max()<=atol))
    if not r['passed']:raise ValueError('Inference parity failed: '+json.dumps(r))
    return r

def chunk_key(label,start,stop,ids):return dict(protocol_sha256=sha256(CONFIG),model=label,bundle_sha256=read(CONFIG)['members'][label]['bundle_manifest_sha256'],start=start,stop=stop,ID_sha256=index_hash(ids))
def validate_chunk(folder,key,ids):
    m=read(folder/'complete.json')
    if m['identity']!=key or m['npz_sha256']!=sha256(folder/'predictions.npz'):raise ValueError('Corrupt/incompatible E27 chunk checkpoint')
    with np.load(folder/'predictions.npz',allow_pickle=False) as q:
        if set(q.files)!={'id',*KEYS}:raise ValueError('Chunk schema mismatch')
        np.testing.assert_array_equal(q['id'],ids)
        if any(q[k].dtype!=np.float64 or q[k].shape!=(len(ids),) or not np.isfinite(q[k]).all() for k in KEYS):raise ValueError('Invalid chunk values')
        np.testing.assert_array_equal(q['glm_margin']+q['correction_margin'],q['final_margin']);np.testing.assert_array_equal(expit(q['final_margin']),q['prediction'])
        if ((q['prediction']<0)|(q['prediction']>1)).any():raise ValueError('Invalid chunk probabilities')
    return m

def manual_components(label,folder,raw):
    d,g=joblib.load(folder/'glm.joblib');b=lgb.Booster(model_file=str(folder/'booster.txt'))
    if label=='GB':
        wide=joblib.load(folder/'wide_encoder.joblib');enc=joblib.load(folder/'tree_encoder.joblib');z=g.decision_function(d.transform(raw,wide.transform(raw)));tree=enc.transform(raw)
    else:
        enc=joblib.load(folder/'encoder.joblib');tree=enc.transform(raw);gx=tree.copy(deep=False)
        for c in CATEGORICAL:gx[c]=raw[c].to_numpy()
        z=g.decision_function(d.transform(gx))
    assert tree.columns.tolist()==FEATURES==b.feature_name();correction=b.predict(tree,raw_score=True,num_iteration=b.num_trees(),num_threads=2)
    return dict(glm_margin=z,correction_margin=correction,final_margin=z+correction,prediction=expit(z+correction))

def member_inference(label):
    p=read(CONFIG);ids=np.load(OUT/'test_ids.npy');source=p['members'][label];folder=OUT/'members'/label;folder.mkdir(parents=True,exist_ok=True)
    identity=dict(protocol_sha256=sha256(CONFIG),model=label,bundle_sha256=source['bundle_manifest_sha256'],test_ID_sha256=index_hash(ids))
    if (folder/'complete.json').exists():
        m=read(folder/'complete.json');assert m['identity']==identity;checked(m['files']);print('REUSE MEMBER',label,flush=True);return
    start=0;model=None;parts=[]
    with Measured('inference_'+label),inference_only(),threadpool_limits(limits=2):
        for raw in pd.read_csv(ROOT/'data/raw/test.csv',chunksize=p['chunksize']):
            stop=start+len(raw);np.testing.assert_array_equal(raw.id,ids[start:stop]);assert raw.columns.tolist()==['id']+ORIGINAL
            chunk=OUT/'checkpoints'/label/f'{start:06d}_{stop:06d}';chunk.mkdir(parents=True,exist_ok=True);key=chunk_key(label,start,stop,raw.id.to_numpy())
            if (chunk/'complete.json').exists():validate_chunk(chunk,key,ids[start:stop]);print('REUSE CHUNK',label,start,stop,flush=True)
            else:
                if model is None:model=(G5BoostBundle if label=='GB' else B3Bundle)(ROOT/source['bundle'])
                q=model.predict(raw[ORIGINAL]);atomic_npz(chunk/'predictions.npz',dict(id=raw.id.to_numpy(),**{k:np.asarray(q[k],np.float64) for k in KEYS}));save(chunk/'complete.json',dict(identity=key,npz_sha256=sha256(chunk/'predictions.npz'),fresh_model_inference=True,estimator_fits=0));validate_chunk(chunk,key,ids[start:stop]);print('FRESH CHUNK',label,start,stop,flush=True)
            parts.append(chunk);start=stop
        assert start==299984
        for k in KEYS:
            values=[]
            for chunk in parts:
                with np.load(chunk/'predictions.npz') as q:values.append(q[k])
            array_save(folder/(k+'.npy'),np.concatenate(values));del values;gc.collect()
        if model is None:model=(G5BoostBundle if label=='GB' else B3Bundle)(ROOT/source['bundle'])
        raw=pd.read_csv(ROOT/'data/raw/test.csv')[ORIGINAL];whole=model.predict(raw);checks={}
        for k in KEYS:checks['whole_vs_chunked_'+k]=difference(whole[k],np.load(folder/(k+'.npy')),ids,ids,0)
        probe=raw.iloc[:p['probe_rows']];probe_result={k:whole[k][:len(probe)].copy() for k in KEYS};del whole,raw,model;gc.collect()
        loaded=(G5BoostBundle if label=='GB' else B3Bundle)(ROOT/source['bundle']);again=loaded.predict(probe)
        for k in KEYS:checks['reload_'+k]=difference(again[k],probe_result[k],ids[:len(probe)],ids[:len(probe)],0)
        del again,loaded;gc.collect();manual=manual_components(label,ROOT/source['bundle'],probe)
        for k in KEYS:checks['independent_components_'+k]=difference(manual[k],probe_result[k],ids[:len(probe)],ids[:len(probe)],0)
        historical_folder=ROOT/source['persisted']['folder'];oldids=np.load(historical_folder/'ids.npy');old=np.load(historical_folder/'prediction.npy',mmap_mode='r')
        checks['historical_probability']=difference(np.load(folder/'prediction.npy'),old,ids,oldids,0)
        for k in ['glm_margin','correction_margin']:
            checks['historical_'+k]=difference(np.load(folder/(k+'.npy')),np.load(historical_folder/(k+'.npy'),mmap_mode='r'),ids,oldids,0)
        save(folder/'parity.json',dict(passed=True,model=label,checks=checks,fresh_inference_rows=299984,full_unbatched_parity_rows=299984,probe_rows=len(probe),selected_rounds=source['selected_rounds'],estimator_fits=0))
    files={relative(f):sha256(f) for f in folder.iterdir() if f.is_file() and f.name!='complete.json'}
    for chunk in parts:files.update({relative(chunk/n):sha256(chunk/n) for n in ['complete.json','predictions.npz']})
    save(folder/'complete.json',dict(identity=identity,files=files,complete=True,fresh_model_inference=True));gc.collect();print('MEMBER VERIFIED',label,flush=True)

def assemble():
    p=verify();ids=np.load(OUT/'test_ids.npy');gb=np.load(OUT/'members/GB/prediction.npy');b3=np.load(OUT/'members/B3/prediction.npy');score=.75*historical_logit(gb)+.25*historical_logit(b3);prob=production_blend(gb,b3);np.testing.assert_array_equal(expit(score),prob)
    scipy_score=.75*logit(np.clip(gb,1e-6,1-1e-6))+.25*logit(np.clip(b3,1e-6,1-1e-6));scipy_prob=expit(scipy_score)
    math=dict(raw_logit=difference(score,scipy_score,ids,ids,1e-12),probability=difference(prob,scipy_prob,ids,ids,1e-12),nonzero_difference_reason='Only alternate logit floating-point operation ordering: scipy.special.logit versus frozen np.log(q)-np.log1p(-q); production uses frozen historical arithmetic unchanged.')
    historical=pd.read_csv(HISTORICAL,float_precision='round_trip');validate_submission(historical,ids);blend_parity=difference(prob,historical.is_fraud,ids,historical.id,0)
    old_gb=pd.read_csv(ROOT/p['members']['GB']['persisted']['csv'],float_precision='round_trip');old_b3=pd.read_csv(ROOT/p['members']['B3']['persisted']['csv'],float_precision='round_trip');validate_submission(old_gb,ids);validate_submission(old_b3,ids)
    old_score=.75*historical_logit(old_gb.is_fraud.to_numpy())+.25*historical_logit(old_b3.is_fraud.to_numpy());score_parity=difference(score,old_score,ids,old_gb.id,0)
    for k,a in [('gb_probability',gb),('b3_probability',b3),('r21_logit_score',score),('r21_probability',prob)]:array_save(OUT/(k+'.npy'),a)
    save(OUT/'inference_parity.json',dict(passed=True,rows=len(ids),GB=read(OUT/'members/GB/parity.json'),B3=read(OUT/'members/B3/parity.json'),historical_blend_score=score_parity,historical_submission_probability=blend_parity,alternative_scipy_math=math,submission_representation='probability',estimator_fits=0))
    frame=pd.DataFrame(dict(id=ids,is_fraud=prob));validate_submission(frame,ids)
    if SUBMISSION.exists():
        saved=pd.read_csv(SUBMISSION,float_precision='round_trip');validate_submission(saved,ids);difference(saved.is_fraud,prob,saved.id,ids,0)
    else:csv_save(SUBMISSION,frame)
    reloaded=pd.read_csv(SUBMISSION,float_precision='round_trip');valid=validate_submission(reloaded,ids);reloaded_parity=difference(reloaded.is_fraud,prob,reloaded.id,ids,0)
    checksum=sha256(SUBMISSION);(OUT/'submission_sha256.txt').write_text(checksum+'\n',encoding='utf8')
    save(OUT/'submission_validation.json',dict(**valid,path=relative(SUBMISSION),absolute_path=str(SUBMISSION),SHA256=checksum,independent_CSV_reload_parity=reloaded_parity,historical_submission_parity=blend_parity,byte_identical_historical=checksum==sha256(HISTORICAL),historical_SHA256=sha256(HISTORICAL),format=dict(delimiter=',',encoding='utf-8',index=False,column_order=['id','is_fraud']),statistics=prediction_stats(prob),Kaggle_uploaded=False,Kaggle_accepted=None,Public_score_for_this_file=None))

def history_check():
    old=read(OUT/'historical_input_manifest.json');checked(old)
    # Detect unexpected new files as well as modifications of the existing ones.
    allowed={*NEW_SOURCES,relative(CONFIG).replace('\\','/'),relative(NOTEBOOK).replace('\\','/'),relative(SUBMISSION).replace('\\','/')};unexpected=[]
    for f in ROOT.rglob('*'):
        if not f.is_file() or OUT in f.parents or any(n in f.parts for n in ['.git','__pycache__','.ipynb_checkpoints','.pytest_cache']):continue
        n=relative(f)
        if n not in old and n.replace('\\','/') not in allowed:unexpected.append(n)
    assert not unexpected,unexpected;save(OUT/'historical_integrity.json',dict(passed=True,historical_files_checked=len(old),changed=[],unexpected_new_files=unexpected))

def test_suite(final=False):
    import unittest
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromName('tests.test_final_submission.UnitTests')])
    if final:suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.test_final_submission.RealArtifactTests'))
    with (OUT/('tests.txt' if final else 'preflight_tests.txt')).open('w',encoding='utf8') as log:result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    save(OUT/('test_results.json' if final else 'preflight_test_results.json'),dict(passed=result.wasSuccessful(),tests_run=result.testsRun,failures=[str(x) for x in result.failures],errors=[str(x) for x in result.errors],skipped=result.skipped,estimator_fits=0))
    assert result.wasSuccessful(),'Tests failed; see test log';return result.testsRun

def resource_summary():
    stages=[read(f) for f in (OUT/'resources').glob('*.json')];save(OUT/'resource_usage.json',dict(scope='Fresh per-model chunks, whole-test parity, independent reconstruction, save-load and saved prediction checks; excludes preflight, historical hashing and reporting',stages=stages,wall_seconds=sum(s['wall_seconds'] for s in stages),CPU_seconds=sum(s['CPU_seconds'] for s in stages),peak_sampled_RSS_bytes=max(s['peak_sampled_RSS_bytes'] for s in stages),minimum_available_RAM_bytes=min(s['minimum_available_RAM_bytes'] for s in stages),CPU_threads_limit=2,sequential=True,minimum_Available_RAM_threshold=None,estimator_fits=0,GPU_training=False))

def manifest():
    files={relative(f):sha256(f) for f in OUT.rglob('*') if f.is_file() and f.name not in ['artifact_manifest.json','runner.lock','runner_owner.json','heartbeat.json','execution.stdout.log','execution.stderr.log'] and not f.name.endswith('.tmp')}
    for f in [CONFIG,NOTEBOOK,SUBMISSION,*[ROOT/n for n in NEW_SOURCES]]:
        if f.exists():files[relative(f)]=sha256(f)
    save(OUT/'artifact_manifest.json',files);checked(files)

def run():
    preflight();test_suite();state('fresh_inference_running',protocol_sha256=sha256(CONFIG))
    with inference_only(),threadpool_limits(limits=2):
        for label in ['GB','B3']:member_inference(label)
        assemble();resource_summary();test_suite(final=True)
    protected={relative(f):dict(hash=sha256(f),mtime_ns=f.stat().st_mtime_ns) for directory in [OUT/'checkpoints',OUT/'members'] for f in directory.rglob('*') if f.is_file()};protected[relative(SUBMISSION)]=dict(hash=sha256(SUBMISSION),mtime_ns=SUBMISSION.stat().st_mtime_ns)
    # Execute the actual inference entrypoints again: completed member stages must skip.
    with inference_only(),threadpool_limits(limits=2):
        for label in ['GB','B3']:member_inference(label)
        assemble()
    assert all(sha256(ROOT/n)==v['hash'] and (ROOT/n).stat().st_mtime_ns==v['mtime_ns'] for n,v in protected.items())
    save(OUT/'resume_validation.json',dict(passed=True,actual_pipeline_replay=True,protected_files=len(protected),unchanged=True,new_model_inference_chunks_on_replay=0,submission_not_rewritten=True))
    history_check()
    from src.final_submission_reporting import report
    report();verify()
    # Reporting is read-only for historic files and submission; verify the protected output.
    assert all(sha256(ROOT/n)==v['hash'] and (ROOT/n).stat().st_mtime_ns==v['mtime_ns'] for n,v in protected.items())
    save(OUT/'final_validation.json',dict(passed=True,status='final_submission_ready',protocol_sha256=sha256(CONFIG),submission_sha256=sha256(SUBMISSION),test_rows=299984,tests=read(OUT/'test_results.json'),notebook=read(OUT/'notebook_execution.json'),history=read(OUT/'historical_integrity.json'),estimator_fits=0,manual_upload_ready=True,Kaggle_uploaded=False))
    state('final_submission_ready',experiment_complete=True,manual_upload_ready=True,protocol_sha256=sha256(CONFIG),submission_sha256=sha256(SUBMISSION),test_rows=299984,completed_unix=time.time());manifest();print('FINAL_SUBMISSION_READY',str(SUBMISSION),sha256(SUBMISSION),flush=True)
