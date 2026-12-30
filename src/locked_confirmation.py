"""E26: fresh nested confirmation using unchanged E18/E20 scientific primitives."""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[_key]='2'
import json,time,gc,threading,traceback,uuid,importlib.metadata as metadata
from pathlib import Path
import numpy as np,pandas as pd,joblib,psutil,lightgbm as lgb
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits,threadpool_info
from src.common import ROOT,sha256,save_json
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL,prepare,native_frame
from src.glm_initialized_lightgbm import FEATURES,GLM_CONFIGS,Design,fit_glm,distribution,matrix_info
from src.plain_joint_glm import ARMS,NAMES,REGISTRY,SparseDesign,crossfit,model_parameters
from src.digit_key_target_encoder import index_hash
from src.shallow_training import convergence,inspect_model
from scripts.run_cv import make_splits,validate_splits

OUT=ROOT/'results/evaluations/experiment26_locked_confirmation'
CONFIG=ROOT/'configs/experiment26_locked_confirmation_protocol.json'
E25=ROOT/'results/evaluations/experiment25_final_ensemble'
E18=ROOT/'results/evaluations/experiment18_glm_initialized_lightgbm'
E20=ROOT/'results/evaluations/experiment20_plain_joint_glm'
TRAIN_SHA='87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5'
E25_SHA='8a92a77530f5dad014ed27bb9bc5ed03b1498d43c92e492db2233795f93da629'
SPLIT_CONFIG=dict(n_splits=3,seed=3407,inner_validation_fraction=.2)
SOURCES=['src/locked_confirmation.py','src/locked_confirmation_reporting.py','scripts/run_experiment26_confirmation.py','tests/test_locked_confirmation.py',
 'scripts/run_cv.py','configs/cv.json','scripts/run_plain_joint_glm.py','scripts/run_glm_initialized_lightgbm.py',
 'src/plain_joint_glm.py','src/glm_initialized_lightgbm.py','src/per_value_hierarchical_te.py','src/digit_key_target_encoder.py','src/common.py','src/shallow_training.py',
 'src/catboost_digit_te.py','src/public_methods_math.py']

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');save_json(tmp,value);os.replace(tmp,path)
def atomic_obj(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');joblib.dump(obj,tmp,compress=0);os.replace(tmp,path)
def atomic_array(path,a):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:np.save(f,a,allow_pickle=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def atomic_csv(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');frame.to_csv(tmp,index=False);os.replace(tmp,path)
def relative(p):return str(Path(p).relative_to(ROOT))
def score(gb,b3):
    a,b=np.asarray(gb,np.float64),np.asarray(b3,np.float64)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or ((a<0)|(a>1)|(b<0)|(b>1)).any():raise ValueError('Invalid component probabilities')
    return .75*logit(np.clip(a,1e-6,1-1e-6))+.25*logit(np.clip(b,1e-6,1-1e-6))
def metrics(y,p):return dict(roc_auc=float(roc_auc_score(y,np.asarray(p,np.float64))),average_precision=float(average_precision_score(y,np.asarray(p,np.float64))))
def sample():
    p=psutil.Process();m=p.memory_info();c=p.cpu_times()
    return dict(time_unix=time.time(),rss_bytes=m.rss,private_bytes=getattr(m,'private',0),available_ram_bytes=psutil.virtual_memory().available,cpu_seconds=c.user+c.system,process_threads=p.num_threads())

class Lock:
    def __enter__(self):
        import msvcrt
        OUT.mkdir(parents=True,exist_ok=True);self.f=(OUT/'runner.lock').open('a+b');self.f.seek(0,2)
        if not self.f.tell():self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:self.f.close();raise RuntimeError('E26 worker already alive: attach to existing logs; do not duplicate')
        atomic_json(OUT/'runner_owner.json',dict(pid=os.getpid(),create_time=psutil.Process().create_time(),command=psutil.Process().cmdline()))
        return self
    def __exit__(self,*args):
        import msvcrt
        self.f.seek(0);msvcrt.locking(self.f.fileno(),msvcrt.LK_UNLCK,1);self.f.close()

class Monitor:
    def __init__(self,name):self.name=name
    def __enter__(self):
        self.start=sample();self.maximum=self.start['rss_bytes'];self.private=self.start['private_bytes'];self.minimum=self.start['available_ram_bytes'];self.stop=threading.Event();self.count=0
        def watch():
            while not self.stop.wait(.5):
                s=sample();self.maximum=max(self.maximum,s['rss_bytes']);self.private=max(self.private,s['private_bytes']);self.minimum=min(self.minimum,s['available_ram_bytes']);self.count+=1
                if self.count%20==0:atomic_json(OUT/'heartbeat.json',dict(stage=self.name,**s,elapsed_seconds=s['time_unix']-self.start['time_unix']))
        self.thread=threading.Thread(target=watch,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join();end=sample();self.result=dict(stage=self.name,wall_seconds=end['time_unix']-self.start['time_unix'],cpu_seconds=end['cpu_seconds']-self.start['cpu_seconds'],peak_sampled_rss_bytes=max(self.maximum,end['rss_bytes']),peak_sampled_private_bytes=max(self.private,end['private_bytes']),minimum_available_ram_bytes=min(self.minimum,end['available_ram_bytes']),sampling_seconds=.5,no_resource_veto=True)
        atomic_json(OUT/'resources'/f'{self.name}.json',self.result)

def verify_files(files):
    for n,h in files.items():
        if not (ROOT/n).is_file() or sha256(ROOT/n)!=h:raise ValueError('Integrity mismatch: '+n)

def verify_protocol():
    p=read(CONFIG);expected=(OUT/'protocol_sha256.txt').read_text().strip()
    if sha256(CONFIG)!=expected or sha256(OUT/'locked_protocol.json')!=expected:raise ValueError('Frozen E26 protocol changed')
    sources=dict(p['sources']);amendment=OUT/'reporting_recovery_amendment.json'
    if amendment.exists():
        import ast
        a=read(amendment);assert sha256(amendment)==read(OUT/'reporting_recovery_amendment_manifest.json')['sha256']
        assert a['protocol_sha256']==expected and a['reporting_only'] and a['main_fits_complete_before_change']==24
        def protected(path,reporting=False):
            tree=ast.parse(Path(path).read_text(encoding='utf8'))
            if not reporting:tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name!='verify_protocol']
            else:
                tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name!='execute_notebook']
                for node in tree.body:
                    if isinstance(node,ast.FunctionDef) and node.name=='report':
                        node.body=[n for n in node.body if not (isinstance(n,ast.ImportFrom) and n.module in ['nbclient','nbconvert.preprocessors']) and not (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='client' for t in n.targets)) and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func) in ['client.execute','execute_notebook'])]
            return ast.dump(tree,include_attributes=False)
        for name,newsha in a['current_sources'].items():
            assert name in ['src/locked_confirmation.py','src/locked_confirmation_reporting.py']
            archived=ROOT/a['archived_sources'][name];assert sha256(archived)==p['sources'][name]
            assert protected(archived,name.endswith('_reporting.py'))==protected(ROOT/name,name.endswith('_reporting.py')),'Scientific/report content changed in operational recovery'
            sources[name]=newsha
    verify_files(p['inputs']);verify_files(sources);verify_files(p['split_files'])
    assert p['finalist']=='R21-01' and p['weights']==dict(GB=.75,B3=.25) and p['epsilon']==1e-6
    assert p['GB']['GLM']==ARMS['G5'] and p['B3']['GLM']==GLM_CONFIGS['B2']
    assert p['tree_features']==FEATURES and p['GB']['registry']==REGISTRY
    for n,v in p['versions'].items():assert metadata.version(n)==v,(n,v)
    return p

def historical_snapshot():
    target=OUT/'historical_input_manifest.json'
    if target.exists():return read(target)
    # Verify the previous audit, then snapshot every pre-existing project artifact.
    for name in ['historical_input_manifest.json','artifact_manifest.json']:verify_files(read(E25/name))
    files={}
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and OUT not in p.parents and relative(p).replace('\\','/') not in SOURCES[:4]+['configs/experiment26_locked_confirmation_protocol.json','notebooks/26_locked_finalist_confirmation.ipynb'] and not any(x in p.parts for x in ['.git','__pycache__','.ipynb_checkpoints','.pytest_cache']):files[relative(p)]=sha256(p)
    atomic_json(target,files);return files

def split_arrays():
    return {p.stem:np.load(p,allow_pickle=False) for p in (OUT/'split_indices').glob('*.npy') if not p.stem.endswith('_ids') and p.stem!='canonical_ids'}

def inspect_sources():
    required=[E25/n for n in ['experiment26_handoff.md','locked_finalist_recipe.json','finalist_decision.json','final_validation.json','full_data_readiness.json','final_report_vi.md']]
    required += [ROOT/n for n in ['scripts/run_cv.py','configs/cv.json','configs/experiment10_digit_te_protocol.json']]
    required += [E20/'frozen_protocol.json',E18/'frozen_protocol.json']
    required += [ROOT/'notebooks'/n for n in ['18_glm_initialized_lightgbm.ipynb','20_plain_joint_glm.ipynb','21_self_generated_ensemble.ipynb','25_final_ensemble_selection.ipynb']]
    audit=[]
    for path in required:
        content=path.read_text(encoding='utf8');row=dict(path=relative(path),sha256=sha256(path),characters_read=len(content))
        if path.suffix=='.ipynb':row['cells_inspected']=[dict(type=c['cell_type'],source=''.join(c['source'])[:160]) for c in json.loads(content)['cells']]
        audit.append(row)
    atomic_json(OUT/'source_inspection.json',audit)
    assert read(E25/'locked_finalist_recipe.json')['finalist']=='R21-01'
    assert read(E25/'finalist_decision.json')['protocol_sha256']==E25_SHA and read(E25/'final_validation.json')['passed']
    assert sha256(ROOT/'configs/experiment25_final_ensemble_protocol.json')==E25_SHA
    assert sha256(ROOT/'scripts/run_cv.py')=='1d9a2d3eab9f0b4b3b2a5270aa536d60dea8b57c7743bf7c4493f2e4613ee3a7'
    assert sha256(ROOT/'configs/cv.json')=='bc0286f64556f096f3f000f5ee8c24d21a622a4b5808b6908940c212475adfa5'
    assert sha256(ROOT/'data/raw/train.csv')==TRAIN_SHA
    a,b=read(E20/'frozen_protocol.json'),read(E18/'frozen_protocol.json')
    assert a['arms']['G5']==ARMS['G5'] and b['glm_configs']['B2']==GLM_CONFIGS['B2']
    assert a['booster_parameters']==b['booster_parameters']==read(ROOT/'configs/experiment10_digit_te_protocol.json')['parameters']
    assert a['tree_inputs']==b['features']==FEATURES and a['registry']==REGISTRY and a['patience']==b['patience']==200
    from src.r21_frozen_inference import audit_bundle,no_fitting
    with no_fitting():bundles={m:audit_bundle(m) for m in ['GB','B3']}
    expected={'GB':'a905e8086e5b132d14327ea91d8ddd2f52b8c23ebef0bc06ea809acd777efdb1','B3':'9864c3a8dd02cde45b2a3a58313802dc080c88e3e6d1da34a202996d1090ee15'}
    for m in bundles:assert bundles[m]['bundle_manifest_sha256']==expected[m]
    atomic_json(OUT/'full_data_bundle_integrity.json',dict(passed=True,reference_only=True,no_full_data_inference=True,bundles=bundles))
    return required,a,b

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if CONFIG.exists():return verify_protocol()
    historical_snapshot();required,a,b=inspect_sources()
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);assert len(truth)==699960 and truth.id.is_unique
    splits=make_splits(truth.is_fraud.to_numpy(),SPLIT_CONFIG);rows=[];folder=OUT/'split_indices';folder.mkdir(exist_ok=True)
    atomic_array(folder/'canonical_ids.npy',truth.id.to_numpy(np.int64))
    for name,idx in splits.items():
        fold=int(name[-1]);expected=373312 if name.startswith('inner_train') else 93328 if name.startswith('inner_valid') else 466640 if name.startswith('outer_train') else 233320
        assert len(idx)==expected;atomic_array(folder/f'{name}.npy',idx);atomic_array(folder/f'{name}_ids.npy',truth.id.to_numpy()[idx])
        yy=truth.is_fraud.to_numpy()[idx];rows.append(dict(partition=name,fold=fold,rows=len(idx),positive=int(yy.sum()),prevalence=float(yy.mean()),index_hash=index_hash(idx),ordered_ID_hash=index_hash(truth.id.to_numpy()[idx])))
    atomic_json(OUT/'split_manifest.json',dict(passed=True,definition=SPLIT_CONFIG,inner_seed='3407+one-based fold',canonical_order=True,partitions=rows,coverage=699960,I_J_disjoint=True,T_V_disjoint=True,exactly_one_V_per_row=True))
    inputs={relative(x):sha256(x) for x in required};inputs['data/raw/train.csv']=TRAIN_SHA
    p=dict(experiment=26,finalist='R21-01',E25_protocol_sha256=E25_SHA,weights=dict(GB=.75,B3=.25),epsilon=1e-6,blend='0.75 scipy.special.logit(clipped GB probability)+0.25 scipy.special.logit(clipped B3 probability)',
      split_definition=SPLIT_CONFIG,split_files={relative(x):sha256(x) for x in folder.glob('*.npy')},split_manifest_sha256=sha256(OUT/'split_manifest.json'),original_features=ORIGINAL,tree_features=FEATURES,
      GB=dict(GLM=ARMS['G5'],registry=REGISTRY,CF_folds=5,CF_seed=731,smoothing=50,training_margins='in-sample G5 on cross-fitted training TE',source_protocol=sha256(E20/'frozen_protocol.json')),
      B3=dict(GLM=GLM_CONFIGS['B2'],training_margins='in-sample B2 on cross-fitted A1 TE',raw_numeric='StandardScaler only',source_protocol=sha256(E18/'frozen_protocol.json')),
      A1_encoding=dict(folds=5,seed=731,smoothing=20,reference_order='Exact unsorted I / original T order',complement_prior=True,train_local_native_schema=True),booster_parameters=a['booster_parameters'],patience=200,
      learner_seed=42,inner_selection='original best J AUC iteration; cap6000 patience200; fresh GLM on I',outer_refit='fresh all components on T; exact model-specific inner best iteration; no V labels in training',
      metrics=dict(primary='arithmetic mean three R21 outer ROC-AUC',secondary='mean-fold AP',pooled='diagnostic only',fold_SD='sample ddof1'),
      resources=dict(threads=2,sequential=True,minimum_available_ram=None,RSS_limit=None,wall_limit=None,paging_allowed=True),
      checkpoint_policy='Atomic stage completion manifests; validate protocol/data/split/source/dependency/output hashes; skip complete; incomplete stages recompute only themselves; RNG seeds fixed42/731; no adaptive recovery',
      failure_conditions=['source/data/split mismatch','GLM nonconvergence','inner cap-limited or unknown stop','init-score/inference parity failure','actual allocation/disk/system failure'],
      forbidden=['post-confirmation tuning','alternate seeds/splits/weights','full-data heldout predictions','new models','Kaggle submission','E27 execution'],
      inputs=inputs,sources={n:sha256(ROOT/n) for n in SOURCES},versions={n:metadata.version(n) for n in a['versions']},freeze_unix=time.time(),run_id=uuid.uuid4().hex)
    atomic_json(CONFIG,p);atomic_json(OUT/'locked_protocol.json',p);(OUT/'protocol_sha256.txt').write_text(sha256(CONFIG)+'\n',encoding='utf8')
    atomic_json(OUT/'source_integrity.json',dict(passed=True,source_hashes=p['sources'],input_hashes=p['inputs'],historical_sources_unchanged=True))
    atomic_json(OUT/'run_state.json',dict(status='protocol_frozen',protocol_sha256=sha256(CONFIG),run_id=p['run_id'],main_fits_completed=0))
    print('FROZEN',sha256(CONFIG),flush=True);return verify_protocol()

def stage_identity(name,fold,phase,deps):
    p=read(CONFIG);splits=split_arrays();ti,vi=[splits[f'{phase}_{role}_{fold}'] for role in ['train','valid']]
    return dict(name=name,fold=fold,phase=phase,seed=3407,learner_seed=42,encoder_seed=731,run_id=p['run_id'],protocol_sha256=sha256(CONFIG),data_sha256=TRAIN_SHA,training_hash=index_hash(ti),validation_hash=index_hash(vi),dependencies={relative(d/'complete.json'):sha256(d/'complete.json') for d in deps})

def check_stage(folder,identity):
    c=read(folder/'complete.json')
    if c['identity']!=identity:raise ValueError('Checkpoint protocol/input/dependency mismatch: '+str(folder))
    for n,h in c['files'].items():
        if not (folder/n).is_file() or sha256(folder/n)!=h:raise ValueError('Checkpoint corrupt: '+str(folder/n))
    return c

def stage(name,fold,phase,deps,fn):
    folder=OUT/'checkpoints'/f'fold{fold}_{phase}_{name}';folder.mkdir(parents=True,exist_ok=True);identity=stage_identity(name,fold,phase,deps)
    if (folder/'complete.json').exists():
        c=check_stage(folder,identity);print('REUSE',folder.name,flush=True);return folder,c
    print('START',folder.name,flush=True);atomic_json(folder/'job.json',identity);start=time.time()
    with Monitor(folder.name),threadpool_limits(limits=2):meta=fn(folder)
    files={x.name:sha256(x) for x in folder.iterdir() if x.is_file() and x.name not in ['complete.json'] and not x.name.endswith('.tmp')}
    c=dict(identity=identity,files=files,metadata=meta,complete=True,verified=True,wall_seconds=time.time()-start,completed_unix=time.time())
    atomic_json(folder/'complete.json',c);check_stage(folder,identity)
    update_ledger();gc.collect();print('DONE',folder.name,json.dumps(meta.get('fit',{})),flush=True);return folder,c

def update_ledger():
    rows=[]
    for file in sorted((OUT/'checkpoints').glob('*/complete.json')):
        c=read(file);rows.append(dict(stage=file.parent.name,**c['identity'],metadata=c['metadata'],complete_sha256=sha256(file),wall_seconds=c['wall_seconds']))
    atomic_json(OUT/'training_stage_manifest.json',rows)
    atomic_json(OUT/'run_state.json',dict(status='running',run_id=read(CONFIG)['run_id'],protocol_sha256=sha256(CONFIG),completed_stages=len(rows),main_fits_completed=sum(r['metadata'].get('estimator_fits',0) for r in rows),last_completed=rows[-1]['stage'] if rows else None))

def populations(fold,phase):
    s=split_arrays();ti,vi=[s[f'{phase}_{role}_{fold}'] for role in ['train','valid']]
    raw=pd.read_csv(ROOT/'data/raw/train.csv',usecols=ORIGINAL)[ORIGINAL];a,b=raw.iloc[ti].copy(),raw.iloc[vi].copy();del raw
    # Only permitted training labels are exposed to fit functions; J labels for stopping only.
    wanted=np.union1d(ti,vi) if phase=='inner' else ti;parts=[]
    for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud'],chunksize=50000):parts.append(chunk.loc[chunk.index.isin(wanted)])
    yy=pd.concat(parts);yt=yy.loc[ti,'is_fraud'].to_numpy(np.uint8);yv=yy.loc[vi,'is_fraud'].to_numpy(np.uint8) if phase=='inner' else None
    return a,b,yt,yv,ti,vi

def encode_tree(folder,fold,phase):
    a,b,yt,yv,ti,vi=populations(fold,phase)
    tx,vx,enc,diag,proof,assign=prepare(a,yt,b,ti,vi,'C0',reference_indices=ti)
    for c in CATEGORICAL:tx[c]=a[c].to_numpy();vx[c]=b[c].to_numpy()
    assert tx.columns.tolist()==vx.columns.tolist()==FEATURES
    atomic_obj(folder/'data.joblib',(tx,vx,yt,yv));atomic_obj(folder/'encoder.joblib',enc);atomic_obj(folder/'raw_probe.joblib',b.iloc[:1000].copy());atomic_json(folder/'schema.json',enc.schema);atomic_json(folder/'integrity.json',dict(proof,outer_validation_labels_stored=False));atomic_array(folder/'encoding_folds.npy',assign);atomic_csv(folder/'diagnostics.csv',pd.DataFrame(diag))
    return dict(estimator_fits=0,features=FEATURES,training_rows=len(a),validation_rows=len(b),validation_labels_available=phase=='inner',self_label_excluded=True)

def encode_wide(folder,fold,phase):
    a,b,yt,yv,ti,vi=populations(fold,phase);ta,tb,enc,diag,proof,assign=crossfit(a,yt,b,ti,vi,50,reference_indices=ti)
    atomic_obj(folder/'data.joblib',(a,b,yt,yv,ta,tb));atomic_obj(folder/'encoder.joblib',enc);atomic_obj(folder/'raw_probe.joblib',b.iloc[:1000].copy());atomic_json(folder/'integrity.json',dict(proof,outer_validation_labels_stored=False));atomic_array(folder/'encoding_folds.npy',assign);atomic_csv(folder/'diagnostics.csv',pd.DataFrame(diag))
    return dict(estimator_fits=0,keys=NAMES,smoothing=50,training_rows=len(a),validation_rows=len(b),validation_labels_available=phase=='inner',self_label_excluded=True)

def glm_fit(folder,model,cache):
    if model=='GB':
        raw,valid,yt,yv,ta,tb=joblib.load(cache/'data.joblib',mmap_mode='r');d=SparseDesign('G5').fit(raw,ta);a=d.transform(raw,ta);b=d.transform(valid,tb);params=model_parameters('G5')
    else:
        raw,valid,yt,yv=joblib.load(cache/'data.joblib',mmap_mode='r');d=Design('B2').fit(raw);a=d.transform(raw);b=d.transform(valid);params=GLM_CONFIGS['B2']
    atomic_json(folder/'preprocessing.json',d.metadata());atomic_json(folder/'matrices.json',dict(training=matrix_info(a),validation=matrix_info(b)));atomic_json(folder/'fit_started.json',dict(estimator='LogisticRegression',time_unix=time.time(),parameters=params))
    fitted,fit=fit_glm(a,yt,params);za=fitted.decision_function(a);zb=fitted.decision_function(b)
    np.testing.assert_allclose(expit(zb),fitted.predict_proba(b)[:,1],rtol=0,atol=1e-15)
    atomic_obj(folder/'glm.joblib',(d,fitted));atomic_array(folder/'train_margin.npy',za);atomic_array(folder/'valid_margin.npy',zb)
    dd,mm=joblib.load(folder/'glm.joblib');probe=joblib.load(cache/'raw_probe.joblib');enc=joblib.load(cache/'encoder.joblib')
    def transformed(x):
        if model=='GB':return dd.transform(x,enc.transform(x))
        fresh=enc.transform(x)
        for c in CATEGORICAL:fresh[c]=x[c].to_numpy()
        return dd.transform(fresh)
    p=mm.decision_function(transformed(probe));batch=np.concatenate([mm.decision_function(transformed(probe.iloc[i:i+137])) for i in range(0,len(probe),137)])
    parity=dict(save_load_margin_error=float(np.max(np.abs(p-zb[:len(p)]))),chunk_margin_error=float(np.max(np.abs(batch-p))),shape=list(za.shape),dtype=str(za.dtype),train_margin_kind='in-sample permitted I/T, cross-fitted TE')
    assert parity['save_load_margin_error']<=1e-12 and parity['chunk_margin_error']<=1e-12 and za.dtype==np.float64 and np.isfinite(za).all() and np.isfinite(zb).all()
    diag=dict(training=distribution(za,yt),validation=distribution(zb,yv),train_auc=metrics(yt,za)['roc_auc'],mean_logit_shift=float(zb.mean()-za.mean()),std_ratio=float(zb.std()/za.std()),**fit)
    if yv is not None:diag.update(validation_metrics=metrics(yv,zb),train_validation_auc_gap=diag['train_auc']-metrics(yv,zb)['roc_auc'])
    atomic_json(folder/'diagnostics.json',diag);atomic_json(folder/'parity.json',parity)
    if not fit['converged']:raise RuntimeError('convergence_inconclusive: '+folder.name+'; frozen configuration retained')
    return dict(estimator_fits=1,model=model,fit=fit,parameters=params,parity=parity,training_rows=len(yt),validation_labels_available=yv is not None)

def tree_fit(folder,model,phase,cache,glm,selected):
    p=read(CONFIG);tx,vx,yt,yv=joblib.load(cache/'data.joblib',mmap_mode='r');schema=read(cache/'schema.json');a,b=native_frame(tx,schema),native_frame(vx,schema)
    za=np.load(glm/'train_margin.npy',mmap_mode='r');zb=np.load(glm/'valid_margin.npy',mmap_mode='r');assert za.shape==(len(yt),) and zb.shape==(len(vx),) and za.dtype==zb.dtype==np.float64
    params=dict(p['booster_parameters']);history={};stopping={'at':None};inner=phase=='inner';callbacks=[]
    if inner:
        early=lgb.early_stopping(200,first_metric_only=True,verbose=False)
        def tracked(env):
            try:early(env)
            except lgb.callback.EarlyStopException:stopping['at']=env.iteration+1;raise
        tracked.order=early.order;tracked.before_iteration=early.before_iteration;callbacks=[lgb.record_evaluation(history),tracked]
    else:assert selected is not None;params['n_estimators']=int(selected)
    kwargs=dict(init_score=za,categorical_feature=list(schema['categories']),callbacks=callbacks)
    if inner:kwargs.update(eval_X=b,eval_y=yv,eval_init_score=[zb],eval_metric='auc')
    atomic_json(folder/'fit_started.json',dict(estimator='LGBMClassifier',time_unix=time.time(),parameters=params,eval_set_used=inner))
    started=time.perf_counter();fitted=lgb.LGBMClassifier(**params).fit(a,yt,**kwargs);seconds=time.perf_counter()-started
    rounds=int(fitted.best_iteration_) if inner else int(selected);correction=fitted.booster_.predict(b,raw_score=True,num_threads=2);margin=zb+correction;prediction=expit(margin)
    np.testing.assert_allclose(fitted.booster_.predict(b,num_threads=2),expit(correction),atol=1e-15,rtol=0)
    atomic_array(folder/'correction_margin.npy',correction);atomic_array(folder/'valid_margin.npy',margin);atomic_array(folder/'prediction.npy',prediction)
    temp=folder/'booster.tmp';fitted.booster_.save_model(str(temp));os.replace(temp,folder/'booster.txt');loaded=lgb.Booster(model_file=str(folder/'booster.txt'))
    full_reload=loaded.predict(b,raw_score=True,num_threads=2);np.testing.assert_array_equal(full_reload,correction)
    d,g=joblib.load(glm/'glm.joblib');probe=joblib.load(cache/'raw_probe.joblib');enc=joblib.load(cache/'encoder.joblib');wide=joblib.load(OUT/'checkpoints'/folder.name.replace('tree_'+model,'wide_encoding')/'encoder.joblib') if model=='GB' else None
    def fresh(x):
        f=enc.transform(x)
        for c in CATEGORICAL:f[c]=x[c].to_numpy()
        z=g.decision_function(d.transform(x,wide.transform(x)) if model=='GB' else d.transform(f))
        return z+loaded.predict(native_frame(f,schema),raw_score=True,num_threads=2)
    z=fresh(probe);batched=np.concatenate([fresh(probe.iloc[i:i+137]) for i in range(0,len(probe),137)])
    parity=dict(passed=True,save_load_full_correction_error=float(np.max(np.abs(full_reload-correction))),fresh_pipeline_margin_error=float(np.max(np.abs(z-margin[:len(z)]))),chunked_margin_error=float(np.max(np.abs(z-batched))),init_score_dtype=str(za.dtype),init_score_shape=list(za.shape),GLM_added_once=True,eval_init_score_used=inner,outer_eval_set_used=False,probability_finite=bool(np.isfinite(prediction).all()),probability_bounds=bool(((prediction>=0)&(prediction<=1)).all()))
    assert parity['fresh_pipeline_margin_error']<=1e-12 and parity['chunked_margin_error']<=1e-12 and parity['probability_finite'] and parity['probability_bounds']
    info=inspect_model(fitted);assert info['actual_depth_max']<=2 and info['actual_leaves_max']<=4 and info['tree_count']==rounds
    train_margin=za+fitted.booster_.predict(a,raw_score=True,num_threads=2);diagnostic=dict(training=distribution(train_margin,yt),validation=distribution(margin,yv),train_auc=metrics(yt,train_margin)['roc_auc'])
    conv=dict(converged=True)
    if inner:
        curve=next(iter(history.values()))['auc'];native=float(next(iter(fitted.best_score_.values()))['auc']);explicit=metrics(yv,prediction);error=abs(native-explicit['roc_auc']);assert error<=1e-12
        parity['native_eval_auc_error']=error;atomic_json(folder/'curve.json',curve);conv=convergence(rounds,len(curve),6000,stopping['at']);conv['converged']=conv['early_stopping_triggered'] and not conv['cap_limited'];diagnostic['validation_metrics']=explicit
    atomic_json(folder/'parity.json',parity);atomic_json(folder/'diagnostics.json',diagnostic);atomic_json(folder/'model_info.json',info)
    if not conv['converged']:raise RuntimeError('convergence_inconclusive: '+folder.name+'; no budget rescue')
    return dict(estimator_fits=1,model=model,rounds=rounds,fit=dict(fit_seconds=seconds,**conv),parameters=params,parity=parity,model_info=info,outer_eval_set_used=False,training_rows=len(yt),validation_labels_available=inner)

def historical_parity():
    if (OUT/'historical_parity.json').exists():return read(OUT/'historical_parity.json')
    rows=[]
    for model,base,arm in [('GB',E20,'GB'),('B3',E18,'B3')]:
        entry=next(r for r in read(base/'fit_ledger.json') if r['arm']==arm and r['phase']=='outer' and r['status']=='complete')
        folder=ROOT/entry['folder'];m=read(folder/'complete.json');job=read(folder/'job.json');glm=ROOT/job['glm_folder'];gm=read(glm/'complete.json');cache=ROOT/gm['cache'];treecache=ROOT/(m['tree_cache'] if model=='GB' else m['cache']);probe=joblib.load(cache/'raw_probe.joblib');d,g=joblib.load(glm/'glm.joblib');enc=joblib.load(cache/'encoder.joblib');te=joblib.load(treecache/'encoder.joblib');schema=read(treecache/'schema.json');f=te.transform(probe)
        for c in CATEGORICAL:f[c]=probe[c].to_numpy()
        z=g.decision_function(d.transform(probe,enc.transform(probe)) if model=='GB' else d.transform(f));booster=lgb.Booster(model_file=str(folder/'booster.txt'));q=z+booster.predict(native_frame(f,schema),raw_score=True,num_threads=2);old=np.load(folder/'valid_margin.npy',mmap_mode='r')[:len(q)];err=float(np.max(np.abs(q-old)));assert err<=1e-12
        rows.append(dict(model=model,checkpoint=relative(folder),checkpoint_sha256=sha256(folder/'complete.json'),probe_rows=len(q),margin_error=err,passed=True))
    result=dict(passed=True,original_saved_probes=rows);atomic_json(OUT/'historical_parity.json',result);return result

def run_training():
    p=verify_protocol();historical_parity()
    for fold in [1,2,3]:
        chosen={}
        for phase in ['inner','outer']:
            cache,_=stage('tree_encoding',fold,phase,[],lambda f:encode_tree(f,fold,phase))
            wide,_=stage('wide_encoding',fold,phase,[],lambda f:encode_wide(f,fold,phase))
            for model,encoding in [('GB',wide),('B3',cache)]:
                glm,_=stage('glm_'+model,fold,phase,[encoding],lambda f:glm_fit(f,model,encoding))
                deps=[cache,glm]+([wide] if model=='GB' else [])
                if phase=='outer':deps.append(OUT/'checkpoints'/f'fold{fold}_inner_tree_{model}')
                tree,c=stage('tree_'+model,fold,phase,deps,lambda f:tree_fit(f,model,phase,cache,glm,chosen.get(model)))
                if phase=='inner':chosen[model]=c['metadata']['rounds']
        assemble_fold(fold)
    verify_protocol();evaluate();return p

def assemble_fold(fold):
    s=split_arrays();vi=s[f'outer_valid_{fold}'];truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);parts={};lineage={}
    for model in ['GB','B3']:
        folder=OUT/'checkpoints'/f'fold{fold}_outer_tree_{model}';c=read(folder/'complete.json');verify_files(c['identity']['dependencies']);parts[model]=np.load(folder/'prediction.npy');assert len(parts[model])==len(vi);lineage[model]=dict(checkpoint=relative(folder),sha256=sha256(folder/'complete.json'),training_hash=c['identity']['training_hash'],heldout_hash=index_hash(vi))
    z=score(parts['GB'],parts['B3']);frame=pd.DataFrame(dict(id=truth.id.to_numpy()[vi],fold=fold,target=truth.is_fraud.to_numpy()[vi],GB=parts['GB'],B3=parts['B3'],R21_score=z,R21_probability=expit(z)))
    atomic_csv(OUT/'fold_predictions'/f'fold{fold}.csv',frame);atomic_json(OUT/'fold_predictions'/f'fold{fold}_lineage.json',dict(seed=3407,protocol_sha256=sha256(CONFIG),models=lineage,rows=len(frame),parity_passed=True))
    print('FOLD_COMPLETE',fold,metrics(frame.target,frame.R21_score),flush=True)

def validate_oof(frame,ids,folds):
    if len(frame)!=len(ids) or not frame.id.is_unique or not np.array_equal(frame.id,ids) or not np.array_equal(frame.fold,folds):raise ValueError('OOF ID/fold mismatch')
    if not np.isfinite(frame.prediction).all() or not frame.seed.eq(3407).all():raise ValueError('OOF nonfinite/cross-seed')

def evaluate():
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);s=split_arrays();assignment=np.zeros(len(truth),np.uint8);vectors={m:np.full(len(truth),np.nan) for m in ['GB','B3','R21']};foldrows=[]
    for fold in [1,2,3]:
        vi=s[f'outer_valid_{fold}'];f=pd.read_csv(OUT/'fold_predictions'/f'fold{fold}.csv',float_precision='round_trip');np.testing.assert_array_equal(f.id,truth.id.iloc[vi]);np.testing.assert_array_equal(f.target,truth.is_fraud.iloc[vi]);assert not assignment[vi].any();assignment[vi]=fold
        np.testing.assert_array_equal(f.R21_score,score(f.GB,f.B3))
        for m,col in [('GB','GB'),('B3','B3'),('R21','R21_score')]:vectors[m][vi]=f[col];foldrows.append(dict(model=m,fold=fold,seed=3407,rows=len(vi),**metrics(f.target,f[col])))
    assert (assignment>0).all();atomic_csv(OUT/'fold_metrics.csv',pd.DataFrame(foldrows));summaries={}
    for model,v in vectors.items():
        oof=pd.DataFrame(dict(id=truth.id,seed=3407,fold=assignment,target=truth.is_fraud,prediction=v,protocol_sha256=sha256(CONFIG)))
        if model=='R21':oof['probability']=expit(v)
        validate_oof(oof,truth.id.to_numpy(),assignment);atomic_csv(OUT/f'{model.lower()}_oof_seed3407.csv',oof)
        rows=[r for r in foldrows if r['model']==model];a=np.array([r['roc_auc'] for r in rows]);ap=np.array([r['average_precision'] for r in rows]);summaries[model]=dict(mean_fold_AUC=float(a.mean()),mean_fold_AP=float(ap.mean()),worst_fold_AUC=float(a.min()),fold_AUC_sample_SD=float(a.std(ddof=1)),pooled_OOF_AUC=metrics(truth.is_fraud,v)['roc_auc'],pooled_OOF_AP=metrics(truth.is_fraud,v)['average_precision'])
    old=pd.read_csv(E25/'frozen_ensemble_results.csv');old=old[old.model.eq('R21-01')];comparison=old[['seed','mean_fold_AUC','mean_fold_AP','worst_fold_AUC','fold_AUC_sample_SD','pooled_OOF_AUC','pooled_OOF_AP']].to_dict('records');comparison.append(dict(seed=3407,**summaries['R21']));atomic_csv(OUT/'development_comparison.csv',pd.DataFrame(comparison));delta=summaries['R21']['mean_fold_AUC']-float(old.mean_fold_AUC.mean())
    atomic_json(OUT/'confirmation_metrics.json',dict(finalist='R21-01',seed=3407,rows=699960,models=summaries,confirmation_minus_mean_development_AUC=delta,technical_score_threshold=None,pooled_diagnostic_only=True,independent_datasets=1,no_selection_or_tuning=True))
    atomic_json(OUT/'oof_integrity.json',dict(passed=True,rows=699960,unique_IDs=699960,outer_coverage=699960,each_row_once=True,seed=3407,outer_labels_used_for_fitting=False,finite=True,protocol_sha256=sha256(CONFIG)))

def final_checks():
    p=verify_protocol();splits=split_arrays();truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);validate_splits(splits,truth.is_fraud.to_numpy());ledger=read(OUT/'training_stage_manifest.json');assert len(ledger)==36 and sum(r['metadata'].get('estimator_fits',0) for r in ledger)==24
    parities=[];preprocessing=[];training=[];checkpoint=[]
    for r in ledger:
        folder=OUT/'checkpoints'/r['stage'];c=check_stage(folder,{k:v for k,v in r.items() if k in read(folder/'complete.json')['identity']});assert sha256(folder/'complete.json')==r['complete_sha256'];checkpoint.append(dict(stage=r['stage'],passed=True,sha256=r['complete_sha256']))
        meta=c['metadata'];ident=c['identity'];assert ident['training_hash']==index_hash(splits[f'{ident["phase"]}_train_{ident["fold"]}']) and ident['validation_hash']==index_hash(splits[f'{ident["phase"]}_valid_{ident["fold"]}']);verify_files(ident['dependencies'])
        if 'parity' in meta:parities.append(dict(stage=r['stage'],**meta['parity']))
        if 'encoding' in r['stage']:
            proof=read(folder/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder'];preprocessing.append(dict(stage=r['stage'],training_hash=ident['training_hash'],validation_hash=ident['validation_hash'],encoder_sha256=sha256(folder/'encoder.joblib'),schema_hash=sha256(folder/'schema.json') if (folder/'schema.json').exists() else None,proof_sha256=sha256(folder/'integrity.json'),self_label_excluded=True,validation_labels_available=False))
        if meta.get('estimator_fits'):
            assert meta['fit']['converged'];training.append(dict(stage=r['stage'],model=meta['model'],phase=ident['phase'],fold=ident['fold'],training_rows=meta['training_rows'],rounds=meta.get('rounds'),GLM_iterations=meta['fit'].get('n_iter'),converged=meta['fit']['converged'],fit_seconds=meta['fit']['fit_seconds'],wall_seconds=c['wall_seconds'],learner_seed=42,checkpoint=relative(folder)))
    atomic_json(OUT/'init_score_parity.json',dict(passed=True,historical=read(OUT/'historical_parity.json'),synthetic=read(OUT/'synthetic_init_score_probe.json'),fresh_stage_checks=parities));atomic_json(OUT/'preprocessing_integrity.json',dict(passed=True,checks=preprocessing));atomic_json(OUT/'checkpoint_integrity.json',dict(passed=True,checks=checkpoint));atomic_csv(OUT/'fold_training_summary.csv',pd.DataFrame(training))
    old=read(OUT/'historical_input_manifest.json');verify_files(old);atomic_json(OUT/'historical_integrity.json',dict(passed=True,historical_files_checked=len(old),changed=[]))
    resources=[read(f) for f in sorted((OUT/'resources').glob('*.json'))];atomic_json(OUT/'resource_usage.json',dict(stages=resources,stage_wall_seconds=sum(r['wall_seconds'] for r in resources),CPU_seconds=sum(r['cpu_seconds'] for r in resources),peak_sampled_RSS_bytes=max(r['peak_sampled_rss_bytes'] for r in resources),minimum_available_RAM_bytes=min(r['minimum_available_ram_bytes'] for r in resources),threads_limit=2,sequential=True,no_memory_or_time_veto=True,fit_count=24))
    return dict(passed=True,model_fits=24,GLM_fits=12,LightGBM_fits=12,folds=3,rows=699960,protocol_sha256=sha256(CONFIG),historical_files_checked=len(old),E27_executed=False,submissions_created=0)

def run_tests(final=False):
    import unittest
    from tests.test_glm_initialized_lightgbm import init_score_probe
    modules=['tests.test_glm_initialized_lightgbm','tests.test_plain_joint_glm','tests.test_locked_confirmation']
    if final:modules.append('tests.test_locked_confirmation.RealArtifactTests')
    suite=unittest.TestSuite()
    for name in modules:
        if name=='tests.test_locked_confirmation':suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name+'.ConfirmationTests'))
        else:suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    with (OUT/('final_tests.txt' if final else 'pretraining_tests.txt')).open('w',encoding='utf8') as f:result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
    atomic_json(OUT/('test_results.json' if final else 'pretraining_test_results.json'),dict(passed=result.wasSuccessful(),tests_run=result.testsRun,failures=[str(v) for v in result.failures],errors=[str(v) for v in result.errors],skipped=result.skipped,scope='synthetic and real artifacts' if final else 'synthetic plus frozen protocol'))
    if not result.wasSuccessful():raise RuntimeError('Correctness tests failed: see test log')
    atomic_json(OUT/'synthetic_init_score_probe.json',init_score_probe());return result.testsRun

def manifest():
    files={relative(f):sha256(f) for f in OUT.rglob('*') if f.is_file() and f.name not in ['artifact_manifest.json','execution.stdout.log','execution.stderr.log','runner.lock','runner_owner.json','heartbeat.json'] and not f.name.endswith('.tmp')}
    files[relative(CONFIG)]=sha256(CONFIG);nb=ROOT/'notebooks/26_locked_finalist_confirmation.ipynb'
    if nb.exists():files[relative(nb)]=sha256(nb)
    atomic_json(OUT/'artifact_manifest.json',files);verify_files(files)

def run():
    freeze();run_tests();run_training()
    protected={relative(f):dict(sha256=sha256(f),mtime_ns=f.stat().st_mtime_ns) for f in (OUT/'checkpoints').rglob('*') if f.is_file()}
    run_training()
    assert all(sha256(ROOT/n)==v['sha256'] and (ROOT/n).stat().st_mtime_ns==v['mtime_ns'] for n,v in protected.items())
    atomic_json(OUT/'resume_validation.json',dict(passed=True,actual_completed_pipeline_replay=True,completed_stages_reused=36,protected_checkpoint_files=len(protected),checkpoint_files_unchanged=True,new_model_fits_on_replay=0))
    validation=final_checks();run_tests(final=True)
    from src.locked_confirmation_reporting import report
    report();verify_protocol();verify_files(read(OUT/'historical_input_manifest.json'))
    atomic_json(OUT/'final_validation.json',dict(validation,tests=read(OUT/'test_results.json')['tests_run'],notebook=read(OUT/'notebook_execution.json'),status='confirmation_completed'))
    atomic_json(OUT/'run_state.json',dict(status='confirmation_completed',experiment_complete=True,finalist='R21-01',protocol_sha256=sha256(CONFIG),model_fits=24,GLM_fits=12,LightGBM_fits=12,folds=3,rows=699960,E27_executed=False,submissions_created=0,completed_unix=time.time()))
    manifest();print('CONFIRMATION_COMPLETED',json.dumps(read(OUT/'confirmation_metrics.json')['models']['R21']),flush=True)
