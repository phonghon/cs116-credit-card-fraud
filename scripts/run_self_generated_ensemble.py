"""E21 frozen self-generated OOF ensembles. Zero estimator fits or test inference."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[n]='2'
import sys,json,argparse,time,threading,traceback,gc,tempfile,shutil,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,psutil,joblib
from threadpoolctl import threadpool_limits
from scipy.special import expit
from src.common import ROOT,sha256,load_config
from src.self_generated_ensemble import *
from src.self_generated_ensemble_sources import discover,audit_model,full_model_availability,splits,split_path,CONFIGS,DIRS,checked,load_aligned,completed_folder
from src.xgboost_digit_te import correlation
from src.catboost_digit_te import weighted_rank_auc
from src.public_methods_math import align_oof
from scripts.run_tabm_pilot import supervise_pilot
from scripts.run_classical_ml_benchmark import atomic_model,atomic_csv,worker_watchdog,telemetry_records
from scripts.catboost_process_tree_watchdog import safe_publish_json
OUT=ROOT/'results/evaluations/experiment21_self_generated_ensemble';PROTOCOL=OUT/'frozen_protocol.json'
START=3*1024**3;MIN=2*1024**3;RSS=3*1024**3;BUDGET=10800;_VERIFIED={}


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def publish(p,v):safe_publish_json(p,v)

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
        except OSError:self.f.close();raise RuntimeError('E21 runner/report already running')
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
    publish(OUT/'fit_ledger.json',rows);atomic_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=['stage_id','scope','kind','status']),OUT/'fit_ledger.csv')

def consumed(rows):return sum(r.get('budget_charge_seconds',r.get('wall_seconds') or 0) for r in rows)

def copy_component(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha256(source)==sha256(target);return
    fd,name=tempfile.mkstemp(dir=target.parent,prefix=target.name+'.',suffix='.tmp');os.close(fd)
    try:shutil.copyfile(source,name);os.replace(name,target)
    finally:
        if Path(name).exists():Path(name).unlink()


def state(status,**extra):publish(OUT/'run_state.json',dict(status=status,code_complete=True,estimator_fits=0,test_inference_runs=0,submission_created=False,**extra))


def verify():
    p=read(PROTOCOL);verified_hash(PROTOCOL,read(OUT/'protocol_manifest.json')['sha256']);assert p['recipes']==RECIPES
    assert p['resources']==dict(threads=2,start=START,minimum=MIN,combined_rss=RSS,active_worker_seconds=BUDGET,sequential=True)
    for n,h in p['inputs'].items():verified_hash(ROOT/n,h)
    expected=dict(p['sources'])
    for number in [1,2]:
        path=OUT/f'operational_amendment_{number:02d}.json'
        if not path.exists():continue
        seal=OUT/('operational_amendment_manifest.json' if number==1 else f'operational_amendment_{number:02d}_manifest.json');verified_hash(path,read(seal)['sha256']);amendment=read(path);assert amendment['base_protocol_sha256']==sha256(PROTOCOL)
        for n,entry in amendment['files'].items():
            assert entry['before_sha256']==expected[n];verified_hash(ROOT/entry['archive'],expected[n]);expected[n]=entry['after_sha256']
        for n,h in amendment.get('additional_inputs',{}).items():verified_hash(ROOT/n,h)
    for n,h in expected.items():verified_hash(ROOT/n,h)
    for n,v in p['versions'].items():assert metadata.version(n)==v
    assert read(OUT/'test_results.json')['passed'];return p


def freeze():
    if PROTOCOL.exists():verify();return True
    OUT.mkdir(exist_ok=True);load_config();registry=discover();availability=full_model_availability()
    publish(OUT/'discovered_models.json',registry);publish(OUT/'full_model_availability.json',availability);publish(OUT/'frozen_ensemble_recipes.json',RECIPES)
    if reason(sample()):state('code_ready_analysis_pending',reason='Available RAM below2GiB for synthetic tests');return False
    import unittest
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf8') as log:result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_self_generated_ensemble'))
    publish(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],estimator_fits=0));assert result.wasSuccessful()
    inputs=[ROOT/'data/raw/train.csv',ROOT/'configs/experiment10_digit_te_protocol.json',split_path(42),split_path(2026),OUT/'discovered_models.json',OUT/'full_model_availability.json',OUT/'frozen_ensemble_recipes.json']
    inputs +=[ROOT/r['path'] for r in registry if 'path' in r]+list(CONFIGS.values())
    for d in set(DIRS.values()):inputs +=[d/'artifact_manifest.json']
    inputs +=[ROOT/x['path'] for x in read(OUT/'historical_source_read_audit.json')]
    for seed in [42,2026]:
        inputs +=[DIRS['TAB']/f'oof_d2_learner{l}_seed{seed}.csv' for l in [42,2909]]
        inputs +=[DIRS[m]/f'oof_{arm}_seed{seed}.csv' for m,arm in [('B3','R18'),('X1','R19-A'),('GB','E20-R')]]
    inputs +=[BASE_PATH/n for BASE_PATH,n in [(DIRS['GB'],'cv_summary.csv'),(DIRS['X1'],'cv_summary.csv'),(DIRS['B3'],'cv_summary.csv'),(ROOT/'results/evaluations/experiment16_public_methods_audit','ensemble_comparison.csv'),(ROOT/'results/evaluations/experiment16_public_methods_audit','oof_inventory.csv')]]
    sources=['scripts/run_self_generated_ensemble.py','src/self_generated_ensemble.py','src/self_generated_ensemble_sources.py','src/self_generated_ensemble_reporting.py','tests/test_self_generated_ensemble.py','src/public_methods_math.py','src/catboost_digit_te.py','src/xgboost_digit_te.py','scripts/run_public_methods_audit.py','scripts/run_tabm_pilot.py','scripts/run_classical_ml_benchmark.py','scripts/catboost_process_tree_watchdog.py','src/common.py']
    versions={n:metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','joblib','psutil','threadpoolctl']}
    p=dict(experiment=21,recipes=RECIPES,clip_epsilon=1e-6,metric='Mean of three outer-fold ROC-AUC, separately per seed',seeds=[42,2026],
        selection=dict(criterion='max min(delta42_vsGB,delta2026_vsGB)',tie_tolerance=.0001,tie_comparison='strictly less',tie_order=['fewer members','fewer missing physical full models','lower fixed inference-cost units','better worst-fold delta','recipe ID'],max_finalists=2,inference_cost=INFERENCE_COST,missing_full_models=availability),
        gates=dict(strict_mean_delta_each_seed=.0005,strict_positive_folds_each_seed=2,worst_fold_delta_min=-.001,exploratory='positive primary delta on both seeds; no confirmed-generalization claim'),
        bootstrap=dict(replicates=1000,rng=210731,strata='outer fold x target, same sampled canonical row IDs for candidate/GB',checkpoint_every=50,selection_before_bootstrap=True,selection_bias_corrected=False),
        ranking=dict(pairs_per_fold=200000,rng='21731+seed*10+fold; identical pairs for every model on that fold',chunk=50000),
        historical=dict(R18='expit(.5*logit(clip(A1))+.5*unclipped_B3_raw_final_margin), exact E18 semantics',R19_A='75/25 B3/X1 clipped logit, E19',R20='50/25/25 A1/CAT/TAB clipped logit, E16 recipeR20',E16_R19='50/25/25 A1/CAT/TAB probability, separate historical control only',E20_R='75/25 B3/G5 clipped logit'),
        nesting=dict(executed=False,meta_model='M1 only: L2 LBFGS C=.1, no class weights, intercept, max_iter1000,tol1e-6, raw approved logits; no feature selection',inner_folds=3,inner_seed='21731+outer_seed*10+outer_fold',requires='Base models/preprocessing/TE/selection for each inner-held H use only T\\H; never V labels; full inner coverage; meta fit only on T; eval V',naive_meta_cv_valid=False),
        resources=dict(threads=2,start=START,minimum=MIN,combined_rss=RSS,active_worker_seconds=BUDGET,sequential=True),
        no=['estimator fitting','test inference','submission creation','seed3407','external prediction assets','weight search','E22 execution'],
        versions=versions,inputs={str(n.relative_to(ROOT)):sha256(n) for n in dict.fromkeys(inputs) if n.exists()},sources={n:sha256(ROOT/n) for n in sources})
    publish(OUT/'environment.json',dict(python=sys.executable,versions=versions,resources=sample(),packages_installed=False));publish(PROTOCOL,p);publish(OUT/'protocol_manifest.json',dict(sha256=sha256(PROTOCOL)));save_ledger([]);state('code_ready_analysis_pending',protocol_frozen=True)
    print('Frozen E21',sha256(PROTOCOL),flush=True);return True


def checkpoint(folder):
    verify();m=read(folder/'complete.json');j=read(folder/'job.json');assert m['job_sha256']==sha256(folder/'job.json') and m['protocol_sha256']==sha256(PROTOCOL)
    for k in ['stage_id','kind','seed']:assert m[k]==j[k]
    for n,h in m['files'].items():verified_hash(folder/n,h)
    for n,h in j.get('dependencies',{}).items():verified_hash(ROOT/n,h)
    if j['kind']=='bootstrap':assert j['selection_sha256']==sha256(OUT/'candidate_selection.json')
    assert m['estimator_fits']==0 and m['test_inference_runs']==0
    return m


def ledger():
    rows=read(OUT/'fit_ledger.json');changed=False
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
    assert len({r['stage_id'] for r in rows if r['status']=='complete'})==sum(r['status']=='complete' for r in rows)
    if changed:save_ledger(rows)
    return rows


def execute(kind,seed,**extra):
    verify();rows=ledger();stage=f'{kind}_seed{seed}';done=[r for r in rows if r['stage_id']==stage and r['status']=='complete']
    if done:return ROOT/done[0]['folder']
    remaining=BUDGET-consumed(rows);problem=reason(sample(),True);publish(OUT/f'pre_stage_probe_{stage}.json',dict(resources=sample(),reason=problem,remaining_seconds=remaining))
    if problem or remaining<=0:state('code_ready_analysis_pending',reason=problem or '3h active-worker budget exhausted',pending_stage=stage);return None
    previous=[r for r in rows if r['stage_id']==stage];folder=OUT/'stages'/f'{stage}_attempt{len(previous)+1}';folder.mkdir(parents=True,exist_ok=False)
    deps={str(Path(v).relative_to(ROOT)/'complete.json'):sha256(Path(v)/'complete.json') for k,v in extra.items() if k.endswith('_folder')}
    job=dict(stage_id=stage,kind=kind,seed=seed,scope=f'seed{seed}',folder=str(folder),protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining,dependencies=deps,**{k:str(v) for k,v in extra.items()})
    publish(folder/'job.json',job);rows.append(dict(stage_id=stage,kind=kind,scope=f'seed{seed}',seed=seed,folder=str(folder.relative_to(ROOT)),status='started',estimator_started=False));save_ledger(rows)
    result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining);rows[-1]['wall_seconds']=result['wall_seconds']
    if result['reason'] or result['exit_code']:
        error=read(folder/'worker_failure.json') if (folder/'worker_failure.json').exists() else read(folder/'worker_error.json') if (folder/'worker_error.json').exists() else result
        rows[-1].update(status='interrupted',error=error);save_ledger(rows);blocked=any(s in json.dumps(error) for s in ['RAM','RSS','MemoryError','resource_blocked','allocate']);state('code_ready_analysis_pending' if blocked else 'error_correctness',reason=error,pending_stage=stage);return None
    checkpoint(folder);rows[-1].update(status='complete',checkpoint_sha256=sha256(folder/'complete.json'));save_ledger(rows);print('Sealed',stage,flush=True);return folder


def audit_worker(job,folder,check):
    seed=job['seed'];truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);assert len(truth)==699960 and truth.id.is_unique and set(truth.is_fraud)=={0,1};split=splits(seed);fold=np.zeros(len(truth),np.uint8)
    for f in [1,2,3]:fold[split[f'outer_valid_{f}']]=f
    for name,value in [('ids',truth.id.to_numpy()),('target',truth.is_fraud.to_numpy(np.uint8)),('fold',fold)]:np.save(folder/(name+'.npy'),value)
    records=[]
    for original in read(OUT/'discovered_models.json'):
        if original['seed']!=seed:continue
        check();row=dict(original)
        if 'path' in row:
            try:row,p=audit_model(row,truth,split,check);np.save(folder/(row['model_id']+'.npy'),p);del p
            except FileNotFoundError as exc:row.update(eligible=False,status='ineligible_missing_provenance',reason=repr(exc))
        records.append(row);gc.collect()
    b3=next(r for r in records if r['model_id']=='B3')
    if b3['eligible']:
        z=np.empty(len(truth),np.float64)
        for f in [1,2,3]:stage,m=completed_folder('B3',seed,f);z[split[f'outer_valid_{f}']]=np.load(stage/'valid_margin.npy')
        np.testing.assert_allclose(expit(z),np.load(folder/'B3.npy'),atol=1e-12,rtol=0);np.save(folder/'B3_unclipped_margin.npy',z)
    publish(folder/'registry.json',records);publish(folder/'alignment.json',dict(passed=all(r['eligible'] for r in records),seed=seed,rows=len(truth),canonical_id_sha256=index_hash(truth.id),target_sha256=index_hash(truth.is_fraud),split_hashes=read(CONFIGS['A1'])['split_hashes'][str(seed)],models=records,alignment='Validated ID sets, then canonical IDs; exact targets/outer-fold membership; compared to raw held-out checkpoint predictions'))


def bank(folder):return {m:np.load(folder/(m+'.npy'),mmap_mode='r') for m in MODELS if (folder/(m+'.npy')).exists()}


def historical_predictions(values,folder):
    result={}
    if all(k in values for k in ['A1','B3']):result['R18']=expit(.5*logit(values['A1'])+.5*np.load(folder/'B3_unclipped_margin.npy',mmap_mode='r'))
    if all(k in values for k in ['B3','X1']):result['R19-A']=blend(values,{'B3':.75,'X1':.25})
    if all(k in values for k in ['A1','CAT','TAB']):
        result['R20']=blend(values,{'A1':.5,'CAT':.25,'TAB':.25});result['E16-R19']=.5*values['A1']+.25*values['CAT']+.25*values['TAB']
    if all(k in values for k in ['B3','G5']):result['E20-R']=blend(values,{'B3':.75,'G5':.25})
    return result


def historical_parity(name,seed,summary,pred,truth,split):
    base=ROOT/'results/evaluations';path=None
    if name in ['R18','B3']:d=DIRS['B3'];table=pd.read_csv(d/'cv_summary.csv');row=table[(table.arm==name)&(table.seed==seed)].iloc[0];expected=dict(mean_auc=row.mean_fold_auc,mean_ap=row.mean_ap,pooled_auc=row.pooled_oof_auc);path=d/f'oof_{name}_seed{seed}.csv'
    elif name in ['R19-A','X1']:d=DIRS['X1'];table=pd.read_csv(d/'cv_summary.csv');row=table[(table.arm==name)&(table.seed==seed)].iloc[0];expected={k:row[k] for k in ['mean_auc','mean_ap','pooled_auc']};path=d/f'oof_{name}_seed{seed}.csv'
    elif name in ['R20','E16-R19']:
        table=pd.read_csv(base/'experiment16_public_methods_audit/ensemble_comparison.csv');row=table[(table.recipe_id==('R20' if name=='R20' else 'R19'))&(table.split_seed==seed)].iloc[0];expected={k:row[k] for k in ['mean_auc','mean_ap','pooled_auc']}
    elif name in ['A1','G5','GB','E20-R']:
        table=pd.read_csv(DIRS['GB']/'cv_summary.csv');label='G' if name=='G5' else name;row=table[(table.arm==label)&(table.seed==seed)].iloc[0];expected={k:row[k] for k in ['mean_auc','mean_ap','pooled_auc']}
        if name=='E20-R':path=DIRS['GB']/f'oof_E20-R_seed{seed}.csv'
    else:return None
    differences={k:abs(summary[k]-float(v)) for k,v in expected.items()};assert max(differences.values())<=1e-12,(name,seed,differences)
    error=None
    if path is not None:
        saved=load_aligned(path,truth,split,seed);error=float(np.max(np.abs(saved.prediction.to_numpy()-pred)));assert error<=1e-12,(name,error)
    return dict(arm=name,seed=seed,passed=True,metric_differences=differences,prediction_max_error=error,semantics='E18 R18 uses unclipped B3 final margin; others follow their frozen original probability/logit recipes')


def evaluate_worker(job,folder,check):
    audit=Path(job['audit_folder']);checkpoint(audit);values=bank(audit);seed=job['seed'];truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);y=np.load(audit/'target.npy');fold=np.load(audit/'fold.npy');split=splits(seed)
    assert 'GB' in values and 'B3' in values,'Both mandatory references need verified OOF';hist=historical_predictions(values,audit);summaries=[];foldrows=[];parities=[]
    new={name:blend(values,w) for name,w in RECIPES.items() if all(k in values for k in w)}
    for name,pred in list(values.items())+list(hist.items())+list(new.items()):
        check();summary,foldmetrics=evaluate(y,pred,fold);summary.update(arm=name,seed=seed,eligible=True,kind='fixed_E21' if name in RECIPES else 'historical' if name in hist else 'standalone');summaries.append(summary)
        for r in foldmetrics:foldrows.append(dict(arm=name,seed=seed,**r))
        parity=historical_parity(name,seed,summary,pred,truth,split)
        if parity:parities.append(parity)
        if name in new or name in hist:np.save(folder/(name+'.npy'),pred)
    for name,w in RECIPES.items():
        if name not in new:summaries.append(dict(arm=name,seed=seed,eligible=False,kind='fixed_E21',status='ineligible_missing_provenance',missing_members=','.join(k for k in w if k not in values)))
    for r in summaries:
        if not r['eligible']:continue
        for ref in ['GB','B3']:r['delta_vs_'+ref]=r['mean_auc']-next(x['mean_auc'] for x in summaries if x['arm']==ref)
    deltas=[]
    for r in foldrows:
        for ref in ['GB','B3']:
            baseline=next(x for x in foldrows if x['arm']==ref and x['fold']==r['fold']);deltas.append(dict(arm=r['arm'],seed=seed,fold=r['fold'],reference=ref,delta_auc=r['roc_auc']-baseline['roc_auc'],delta_ap=r['average_precision']-baseline['average_precision']))
    for r in summaries:
        if r['eligible']:
            for ref in ['GB','B3']:
                ds=[x['delta_auc'] for x in deltas if x['arm']==r['arm'] and x['reference']==ref];r['positive_folds_vs_'+ref]=sum(d>0 for d in ds);r['worst_fold_delta_vs_'+ref]=min(ds)
    atomic_csv(pd.DataFrame(summaries),folder/'results.csv');atomic_csv(pd.DataFrame(foldrows),folder/'fold_results.csv');atomic_csv(pd.DataFrame(deltas),folder/'paired_deltas.csv');publish(folder/'historical_parity.json',dict(passed=True,checks=parities))


def diversity_worker(job,folder,check):
    audit=Path(job['audit_folder']);checkpoint(audit);values=bank(audit);y=np.load(audit/'target.npy');fold=np.load(audit/'fold.npy');base=values['GB'];correlations=[];diagnostics=[];pairs=[]
    for f in [0,1,2,3]:
        population=np.ones(len(y),bool) if f==0 else fold==f
        for label in ['all',0,1]:
            mask=population if label=='all' else population&(y==label)
            for model,p in values.items():
                check();q=p[mask];z=logit(q);u,c=np.unique(q,return_counts=True)
                diagnostics.append(dict(model=model,seed=job['seed'],fold='pooled' if f==0 else str(f),target=str(label),rows=len(q),score_mean=float(q.mean()),score_std=float(q.std()),minimum=float(q.min()),p01=float(np.quantile(q,.01)),p10=float(np.quantile(q,.1)),median=float(np.median(q)),p90=float(np.quantile(q,.9)),p99=float(np.quantile(q,.99)),maximum=float(q.max()),logit_mean=float(z.mean()),logit_std=float(z.std()),saturation_ratio=float(((q<=1e-6)|(q>=1-1e-6)).mean()),unique_scores=len(u),tied_rows=int(c[c>1].sum()),tied_row_ratio=float(c[c>1].sum()/len(q))))
                correlations.append(dict(model=model,reference='GB',seed=job['seed'],fold='pooled' if f==0 else str(f),target=str(label),**correlation(base[mask],q)))
        if f:
            for model,p in values.items():
                if model=='GB':continue
                check();pairs.append(dict(model=model,reference='GB',seed=job['seed'],fold=f,**ranking(base,p,y,np.flatnonzero(population),seed=21731+job['seed']*10+f)))
    for i,a in enumerate(values):
        for b in list(values)[i+1:]:
            if 'GB' in [a,b]:continue
            check();correlations.append(dict(model=a,reference=b,seed=job['seed'],fold='pooled',target='all',**correlation(values[a],values[b])))
    for name,records in [('diversity_matrix',correlations),('ranking_disagreement',pairs),('score_diagnostics',diagnostics)]:atomic_csv(pd.DataFrame(records),folder/(name+'.csv'))


def bootstrap_worker(job,folder,check):
    assert job['selection_sha256']==sha256(OUT/'candidate_selection.json');selection=read(OUT/'candidate_selection.json');finalists=[r['recipe_id'] for r in selection['finalists']];assert 0<len(finalists)<=2
    audit=Path(job['audit_folder']);evaluate_folder=Path(job['evaluate_folder']);checkpoint(audit);checkpoint(evaluate_folder)
    y=np.load(audit/'target.npy');fold=np.load(audit/'fold.npy');values={'GB':np.load(audit/'GB.npy',mmap_mode='r'),**{n:np.load(evaluate_folder/(n+'.npy'),mmap_mode='r') for n in finalists}};scopes=[]
    for f in [1,2,3]:
        mask=fold==f;yy=y[mask];codes={}
        for name,p in values.items():check();u,c=np.unique(p[mask],return_inverse=True);codes[name]=(c,len(u))
        scopes.append((np.flatnonzero(yy==1),np.flatnonzero(yy==0),codes))
    identity=dict(protocol=sha256(PROTOCOL),selection=job['selection_sha256'],seed=job['seed'],dependencies=job['dependencies'],replicates=1000,finalists=finalists)
    cp=OUT/f'bootstrap_seed{job["seed"]}_checkpoint.joblib';rng=np.random.default_rng(210731);deltas={n:[] for n in finalists}
    if cp.exists():
        saved=joblib.load(cp);assert saved['identity']==identity;deltas=saved['deltas'];rng.bit_generator.state=saved['rng']
        assert len({len(v) for v in deltas.values()})==1 and set(deltas)==set(finalists)
    for rep in range(len(deltas[finalists[0]]),1000):
        check();auc={n:[] for n in values}
        for pos,neg,codes in scopes:
            # Counts encode exactly the same sampled canonical IDs for every member of the paired comparison.
            pw=np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos));nw=np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg))
            for name,(code,size) in codes.items():auc[name].append(weighted_rank_auc(code,pos,neg,pw,nw,size))
        for name in finalists:deltas[name].append(float(np.mean(np.asarray(auc[name])-auc['GB'])))
        if (rep+1)%50==0:atomic_model(cp,dict(identity=identity,deltas=deltas,rng=rng.bit_generator.state));print('Bootstrap',job['seed'],rep+1,flush=True)
    point=pd.read_csv(evaluate_folder/'results.csv');rows=[]
    for name,d in deltas.items():
        low,high=map(float,np.quantile(d,[.025,.975]));rows.append(dict(candidate=name,seed=job['seed'],reference='GB',replicates=1000,point_estimate=float(point[point.arm==name].iloc[0].delta_vs_GB),bootstrap_mean=float(np.mean(d)),ci_lower=low,ci_upper=high,fraction_positive=float((np.asarray(d)>0).mean()),ci_crosses_zero=bool(low<=0<=high),conditional_on_saved_predictions=True,selection_bias_corrected=False))
        np.save(folder/(name+'_deltas.npy'),np.asarray(d))
    atomic_csv(pd.DataFrame(rows),folder/'bootstrap_intervals.csv');copy_component(cp,folder/'bootstrap_checkpoint.joblib')


def historical_fit_seconds(model):
    values=[]
    if model in ['B3','G5','GB','X1']:
        for seed in [42,2026]:
            for f in [1,2,3]:stage,m=completed_folder(model,seed,f);values.append(m['fit_seconds'])
    elif model=='CAT':
        for p in DIRS[model].glob('fits/*refit_depth*.json'):
            m=read(p)
            # Auxiliary *_before_fit/_job/_curve/_resources JSONs are not completed fits.
            if isinstance(m,dict) and m.get('mode')=='refit' and 'probability_sha256' in m and 'training_seconds' in m:values.append(m['training_seconds'])
    elif model=='TAB':
        for p in DIRS[model].glob('fits/D2_*_outer/complete.json'):values.append(read(p)['worker_active_seconds'])
    else:
        for p in DIRS[model].glob('folds/digit_te_seed*.json'):values.append(read(p)['outer_refit_seconds'])
    return values


def historical_resource_estimates():
    base=ROOT/'results/evaluations';m18=read(base/'milestone18_5_b3_full_refit/training_resource_usage.json');m20=read(base/'milestone20_5_g5_boost_full_refit/training_resource_usage.json')
    a1=read(base/'experiment11/final_training_metrics.json');cat=read(base/'experiment12_catboost/resumed_20261115/recovery_resource_usage.json');tab=read(base/'experiment13_tabm/full_cv/resource_usage.json');xgb=read(base/'experiment19_xgboost_digit_te/resource_usage.json')
    full_peak=lambda record:max(s['peak_combined_rss_bytes'] for s in record['stages'] if s['scope']=='full')
    observed={'A1':a1['approx_peak_rss_mib']*1024**2,'B3':full_peak(m18),'G5':full_peak(m20),'GB':full_peak(m20),'CAT':cat['peak_tree_rss_mib']*1024**2,'TAB':tab['peak_combined_rss_bytes'],'X1':xgb['peak_combined_rss_bytes']}
    availability=read(OUT/'full_model_availability.json');rows=[]
    for model in MODELS:
        infer=[s for s in (m18 if model in ['A1','B3'] else m20)['stages'] if s['kind']==('a1' if model=='A1' else 'infer')] if model in ['A1','B3','G5','GB'] else []
        missing=not availability[model]['available'];times=historical_fit_seconds(model);typical=float(np.median(times)) if times else None;physical=2 if model=='TAB' else 1
        rows.append(dict(model=model,full_bundle_available=not missing,historical_measured_peak_rss_gib=observed[model]/1024**3,measurement_scope='historical full-data stages' if not missing else 'historical development session; not full-data',missing_full_fit_estimated_peak_low_gib=observed[model]/1024**3*1.5 if missing else None,missing_full_fit_estimated_peak_high_gib=observed[model]/1024**3*2 if missing else None,full_fit_estimate_only=missing,missing_full_refit_training_seconds_estimate=typical*1.5*physical if missing and typical is not None else 0.,excludes_calibration_and_preprocessing=True,observed_full_test_inference_worker_seconds=None if not infer else infer[0]['wall_seconds'],observed_full_test_inference_peak_rss_gib=None if not infer else infer[0]['peak_combined_rss_bytes']/1024**3,measured_device_vram_gib=tab['peak_sampled_gpu_used_bytes']/1024**3 if model=='TAB' else None,TAB_full_fit_vram_unmeasured=model=='TAB',future_RAM_hard_minimum_gib=2,future_RSS_cap_gib=3))
    return rows


def feasibility_worker(job,folder,check):
    y=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud']).is_fraud.to_numpy();records=[]
    for seed in [42,2026]:
        s=splits(seed)
        for f in [1,2,3]:
            check();T,V=s[f'outer_train_{f}'],s[f'outer_valid_{f}'];plan=nested_plan(y,T,V,21731+seed*10+f)
            for r in plan:records.append(dict(seed=seed,outer_fold=f,inner_fold=r['inner_fold'],training_rows=len(r['train']),held_rows=len(r['held']),train_sha256=index_hash(r['train']),held_sha256=index_hash(r['held']),outer_validation_sha256=index_hash(V),no_forbidden_rows=validate_nested_origin(r['train'],r['held'],T,V)))
    publish(folder/'nested_split_audit.json',dict(passed=True,records=records,estimator_fits=0,meta_performance_claimed=False))
    # Conditional estimates from already measured outer stages, never new training measurements.
    estimates=[]
    for model in MODELS:
        fit_seconds=historical_fit_seconds(model)
        typical=float(np.median(fit_seconds)) if fit_seconds else None
        estimates.append(dict(model=model,observations=len(fit_seconds),median_observed_outer_seconds=typical,full_fit_row_scaled_seconds=None if typical is None else typical*1.5,nested_inner_base_fits=18,estimated_inner_refit_seconds=None if typical is None else typical*18*(2/3),estimate_only=True,excludes_selection_preprocessing_startup=True,neural_two_learners=model=='TAB'))
    atomic_csv(pd.DataFrame(estimates),folder/'compute_estimates.csv')
    resources=historical_resource_estimates();atomic_csv(pd.DataFrame(resources),folder/'full_data_resource_estimates.csv');costs=[];availability=read(OUT/'full_model_availability.json')
    for name,weights in RECIPES.items():
        members=[r for r in resources if r['model'] in weights];missing=[r['model'] for r in members if not r['full_bundle_available']];seconds=sum(r['missing_full_refit_training_seconds_estimate'] for r in members);peaks=[r['missing_full_fit_estimated_peak_high_gib'] if not r['full_bundle_available'] else r['observed_full_test_inference_peak_rss_gib'] for r in members];peaks=[p for p in peaks if p is not None]
        costs.append(dict(recipe_id=name,missing_full_models=','.join(missing),additional_physical_full_models=sum(availability[m]['physical_models'] for m in missing),all_members_self_generated=True,estimated_missing_full_training_seconds=seconds,training_estimate_excludes_calibration_and_preprocessing=True,planning_peak_rss_gib=None if not peaks else max(peaks),memory_estimate_guaranteed=False,requires_training_resource_probe=bool(missing)))
    atomic_csv(pd.DataFrame(costs),folder/'recipe_full_data_costs.csv')
    selected=read(OUT/'candidate_selection.json');publish(folder/'nested_recommendation.json',dict(prioritize_full_nested_campaign=False,recommendation='Prefer separately approved fixed-finalist inference from existing bundles before a full seven-model nested campaign',reason='Primary gain is exploratory and both finalists use only existing GB/B3 full bundles; a full seven-model nested M1 campaign costs approximately360 new estimator invocations including selection',fixed_finalists=[r['recipe_id'] for r in selected['finalists']],nested_performance_claimed=False))


def worker(path):
    verify();job=read(path);folder=Path(job['folder']);assert folder.parent==OUT/'stages' and job['protocol_sha256']==sha256(PROTOCOL);job['worker_started_unix']=time.time();stop=threading.Event()
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied:pass
    monitor=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);monitor.start()
    def check():
        if not monitor.is_alive():raise RuntimeError('Watchdog died')
        problem=reason(sample())
        if problem:raise MemoryError(problem)
    try:
        with threadpool_limits(limits=2):
            funcs=dict(audit=audit_worker,evaluate=evaluate_worker,diversity=diversity_worker,bootstrap=bootstrap_worker,feasibility=feasibility_worker);check();funcs[job['kind']](job,folder,check);check()
            files=[p for p in folder.iterdir() if p.is_file() and (p.suffix in ['.npy','.csv','.joblib'] or p.name in ['registry.json','alignment.json','historical_parity.json','nested_split_audit.json','nested_recommendation.json'])]
            publish(folder/'complete.json',dict(stage_id=job['stage_id'],kind=job['kind'],seed=job['seed'],protocol_sha256=sha256(PROTOCOL),job_sha256=sha256(path),estimator_fits=0,test_inference_runs=0,files={p.name:sha256(p) for p in files}))
    except BaseException as exc:publish(folder/'worker_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:stop.set();monitor.join(timeout=5)


def audit_stages():
    folders={}
    for seed in [42,2026]:
        folder=execute('audit',seed)
        if folder is None:return None
        folders[seed]=folder
    reports=[read(p/'alignment.json') for p in folders.values()];publish(OUT/'oof_alignment_report.json',dict(all_passed=all(r['passed'] for r in reports),seeds=reports))
    records=[r for p in folders.values() for r in read(p/'registry.json')];flat=[]
    for r in records:
        flat.append({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    atomic_csv(pd.DataFrame(flat),OUT/'model_registry.csv')
    if not all(any(r['model_id']==m and r['seed']==s and r['eligible'] for r in records) for m in ['GB','B3'] for s in [42,2026]):state('incomplete_oof_provenance',reason='GB/B3 reference unavailable');return None
    return folders


def gather(stages,names):
    for source,dest in names:
        frames=[pd.read_csv(p/source) for p in stages.values() if (p/source).exists()]
        if frames:atomic_csv(pd.concat(frames,ignore_index=True),OUT/dest)


def run():
    audits=audit_stages()
    if audits is None:return
    evaluations={}
    for seed in [42,2026]:
        path=execute('evaluate',seed,audit_folder=audits[seed])
        if path is None:return
        evaluations[seed]=path
    gather(evaluations,[('results.csv','ensemble_results.csv'),('fold_results.csv','fold_results.csv'),('paired_deltas.csv','paired_deltas.csv')])
    publish(OUT/'historical_recipe_parity.json',dict(passed=True,seeds=[read(p/'historical_parity.json') for p in evaluations.values()],R18_difference_preserved='Unclipped B3 raw margin, unlike clipped M18.5 submission semantics'))
    summary=pd.read_csv(OUT/'ensemble_results.csv');paired=pd.read_csv(OUT/'paired_deltas.csv');selection=select_finalists(summary.to_dict('records'),paired.to_dict('records'),read(OUT/'full_model_availability.json'));selection['protocol_sha256']=sha256(PROTOCOL)
    if (OUT/'candidate_selection.json').exists():assert read(OUT/'candidate_selection.json')==selection
    else:publish(OUT/'candidate_selection.json',selection)
    diversity={}
    for seed in [42,2026]:
        path=execute('diversity',seed,audit_folder=audits[seed])
        if path is None:return
        diversity[seed]=path
    gather(diversity,[(n+'.csv',n+'.csv') for n in ['diversity_matrix','ranking_disagreement','score_diagnostics']])
    if selection['finalists']:
        boot={}
        for seed in [42,2026]:
            path=execute('bootstrap',seed,audit_folder=audits[seed],evaluate_folder=evaluations[seed],selection_sha256=sha256(OUT/'candidate_selection.json'))
            if path is None:return
            boot[seed]=path
        gather(boot,[('bootstrap_intervals.csv','bootstrap_intervals.csv')])
    feasibility=execute('feasibility',42)
    if feasibility is None:return
    for n in ['nested_split_audit.json','compute_estimates.csv','full_data_resource_estimates.csv','recipe_full_data_costs.csv','nested_recommendation.json']:copy_component(feasibility/n,OUT/n)
    state(selection['status'],stage_A_complete=True,stage_B_feasibility_complete=True,supervised_stack_trained=False,primary=None if selection['primary'] is None else selection['primary']['recipe_id'],secondary=None if selection['secondary'] is None else selection['secondary']['recipe_id'],confirmed_generalization=False)


def report():
    from src.self_generated_ensemble_reporting import generate
    if PROTOCOL.exists():
        verify();rows=ledger();resources=resource_summary(rows);publish(OUT/'resource_usage.json',resources)
        result=dict(state=read(OUT/'run_state.json'),protocol_sha256=sha256(PROTOCOL),analysis_workers=len(rows),completed_workers=sum(r['status']=='complete' for r in rows),estimator_fits=0,resources=resources)
    else:result=dict(state=read(OUT/'run_state.json'),protocol_sha256=None,analysis_workers=0,completed_workers=0,estimator_fits=0,resources=dict(probe=sample()))
    publish(OUT/'experiment_summary.json',result);generate(OUT,result)


def validate():
    verify();rows=ledger()
    for r in rows:
        if r['status']=='complete':checkpoint(ROOT/r['folder'])
    if (OUT/'artifact_manifest.json').exists():
        for n,h in read(OUT/'artifact_manifest.json').items():verified_hash(ROOT/n,h)
    before=read(OUT/'input_manifest.json');changed=[n for n,h in before.items() if not (ROOT/n).exists() or sha256(ROOT/n)!=h];assert not changed,changed
    return dict(passed=True,completed_workers=sum(r['status']=='complete' for r in rows),estimator_fits=0,historical_files=len(before),changed=changed)


def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','run','report','validate']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--worker',type=Path,help=argparse.SUPPRESS);a=parser.parse_args()
    if a.worker:worker(a.worker);return
    with Lock():
        if a.report:report();return
        if a.validate:print(json.dumps(validate()),flush=True);return
        if not freeze():report();return
        try:
            if a.preflight:audit_stages()
            else:run()
        except BaseException as exc:state('error_correctness',reason=repr(exc),traceback=traceback.format_exc());raise
        finally:report()


def resource_summary(rows):
    details=[]
    for r in rows:
        samples=telemetry_records(ROOT/r['folder']/'supervisor_resources.jsonl');details.append(dict(stage_id=r['stage_id'],kind=r['kind'],scope=r['scope'],status=r['status'],wall_seconds=r.get('wall_seconds'),peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples],default=None),minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples],default=None)))
    return dict(stages=details,active_worker_seconds=consumed(rows),peak_combined_rss_bytes=max([r['peak_combined_rss_bytes'] for r in details if r['peak_combined_rss_bytes'] is not None],default=None),minimum_available_ram_bytes=min([r['minimum_available_ram_bytes'] for r in details if r['minimum_available_ram_bytes'] is not None],default=None),threads=2,sequential=True)


if __name__=='__main__':main()
