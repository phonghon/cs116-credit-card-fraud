"""E25 pure frozen-score mathematics, strict alignment, and resumable IO. No fitting."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import json,time,hashlib,threading,math
from pathlib import Path
from dataclasses import dataclass
from contextlib import contextmanager
import numpy as np
import pandas as pd
import psutil
from scipy.special import expit,logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
from src.common import ROOT,sha256

OUT=ROOT/'results/evaluations/experiment25_final_ensemble'
PROTOCOL=ROOT/'configs/experiment25_final_ensemble_protocol.json'
E21=ROOT/'results/evaluations/experiment21_self_generated_ensemble'
E22=ROOT/'results/evaluations/experiment22_shared_digit_cnn'
E24=ROOT/'results/evaluations/experiment24_original_data'
MODELS=['A1','B3','CAT','TAB','X1','G5','GB','CNN']
SEEDS=(42,2026)
EPS=1e-6
REFERENCE={42:.9501737156,2026:.9501590415}

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(t,p)
def csv_save(p,rows,columns=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.csv.tmp');pd.DataFrame(rows,columns=columns).to_csv(t,index=False);os.replace(t,p)
def npy_save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.npy.tmp')
    with t.open('wb') as f:np.save(f,value);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def index_hash(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def seed_guard(seed):
    if seed not in SEEDS:raise ValueError('E25 permits development seeds42/2026 only; confirmation seed is sealed')
def probabilities(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=1 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid positive-class probability vector')
    return p
def r21_score(gb,b3):
    gb,b3=probabilities(gb),probabilities(b3)
    if gb.shape!=b3.shape:raise ValueError('Unaligned members')
    return .75*logit(np.clip(gb,EPS,1-EPS))+.25*logit(np.clip(b3,EPS,1-EPS))
def weighted_logit(bank,weights):
    if not weights or any(w<0 or not np.isfinite(w) for w in weights.values()) or abs(sum(weights.values())-1)>1e-12:raise ValueError('Weights must be fixed nonnegative and sum to one')
    out=np.zeros(len(next(iter(bank.values()))),dtype=np.float64)
    for name,w in weights.items():
        p=probabilities(bank[name])
        if p.shape!=out.shape:raise ValueError('Unaligned recipe members')
        clipped=np.clip(p,EPS,1-EPS)
        # E21 uses log(p)-log1p(-p); retain its exact floating-point operations.
        out+=w*(np.log(clipped)-np.log1p(-clipped))
    return expit(out)
def cnn_blends(reference,cnn,folds):
    reference,cnn=probabilities(reference),probabilities(cnn);r=logit(np.clip(reference,EPS,1-EPS));c=logit(np.clip(cnn,EPS,1-EPS));rank=np.empty(len(reference))
    for f in np.unique(folds):
        m=folds==f;n=int(m.sum());rank[m]=.75*(rankdata(reference[m],method='average')-.5)/n+.25*(rankdata(cnn[m],method='average')-.5)/n
    return {'R22-A':expit(.9*r+.1*c),'R22-B':expit(.75*r+.25*c),'R22-C':rank}

@dataclass
class ScoreBank:
    seed:int
    ids:np.ndarray
    y:np.ndarray
    folds:np.ndarray
    values:dict
    source_seeds:dict
    def validate(self):
        seed_guard(self.seed)
        if any(v!=self.seed for v in self.source_seeds.values()):raise ValueError('Cross-seed bank mixing')
        if len(np.unique(self.ids))!=len(self.ids) or len(self.y)!=len(self.ids) or len(self.folds)!=len(self.ids):raise ValueError('Invalid population')
        if not np.isin(self.y,[0,1]).all() or set(np.unique(self.folds))!={1,2,3}:raise ValueError('Invalid target/folds')
        for p in self.values.values():
            if len(probabilities(p))!=len(self.ids):raise ValueError('Incomplete prediction bank')
        return self

def align_oof(frame,truth,folds,seed):
    seed_guard(seed)
    if not {'id','y_true','fold','prediction'}<=set(frame):raise ValueError('Missing OOF columns')
    if not frame.id.is_unique or len(frame)!=len(truth) or set(frame.id)!=set(truth.id):raise ValueError('Duplicate/missing/extra IDs')
    for name in ('seed','split_seed'):
        if name in frame and set(frame[name])!={seed}:raise ValueError('Cross-seed source')
    frame=frame.set_index('id').loc[truth.id].reset_index()
    if not np.array_equal(frame.y_true.to_numpy(),truth.is_fraud.to_numpy()):raise ValueError('Target mismatch')
    if not np.array_equal(frame.fold.to_numpy(),folds):raise ValueError('Fold mismatch')
    probabilities(frame.prediction.to_numpy());return frame
def replay(bank,recipes):
    bank.validate();out={name:weighted_logit(bank.values,weights) for name,weights in recipes.items()}
    out.update(cnn_blends(out['R21-01'],bank.values['CNN'],bank.folds));return out
def evaluate(y,p,folds,seed):
    seed_guard(seed);y=np.asarray(y);p=np.asarray(p,dtype=np.float64)
    if len(y)!=len(p) or len(y)!=len(folds) or not np.isfinite(p).all():raise ValueError('Invalid evaluation population')
    rows=[]
    for f in (1,2,3):
        m=folds==f
        if set(np.unique(y[m]))!={0,1}:raise ValueError('Each fold must retain both classes')
        rows.append(dict(seed=seed,fold=f,rows=int(m.sum()),roc_auc=float(roc_auc_score(y[m],p[m])),AP=float(average_precision_score(y[m],p[m]))))
    a=np.array([r['roc_auc'] for r in rows]);ap=np.array([r['AP'] for r in rows])
    return dict(seed=seed,mean_fold_AUC=float(a.mean()),mean_fold_AP=float(ap.mean()),pooled_OOF_AUC=float(roc_auc_score(y,p)),pooled_OOF_AP=float(average_precision_score(y,p)),worst_fold_AUC=float(a.min()),fold_AUC_sample_SD=float(a.std(ddof=1)),fold_AP_sample_SD=float(ap.std(ddof=1)),rows=len(y)),rows
def weighted_auc(code,pos,neg,pw,nw,size):
    p=np.bincount(code[pos],weights=pw,minlength=size);n=np.bincount(code[neg],weights=nw,minlength=size)
    return float(np.sum(p*(np.cumsum(n)-.5*n))/(np.sum(pw)*np.sum(nw)))
def draw_weights(pos,neg,rng):
    return (np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos)),np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg)))
def rank_code(values):
    u,c=np.unique(values,return_inverse=True);return c.astype(np.int32),len(u)
def bootstrap_scopes(scores,y,folds):
    scopes=[]
    for f in (1,2,3):
        m=folds==f;yy=y[m];scopes.append((np.flatnonzero(yy==1),np.flatnonzero(yy==0),{name:rank_code(np.asarray(p)[m]) for name,p in scores.items()}))
    return scopes
def bootstrap_rep(scopes,rng):
    auc={n:[] for n in scopes[0][2]}
    for pos,neg,codes in scopes:
        pw,nw=draw_weights(pos,neg,rng)
        for name,(code,size) in codes.items():auc[name].append(weighted_auc(code,pos,neg,pw,nw,size))
    return {n:float(np.mean(np.asarray(v)-auc['R21-01'])) for n,v in auc.items() if n!='R21-01'}
def pair_statistics(reference,other,pos,neg):
    r=np.sign(reference[pos]-reference[neg]);c=np.sign(other[pos]-other[neg]);ties=(r==0)|(c==0);n=len(pos)
    both=int(np.sum((r>0)&(c>0)));correction=int(np.sum((r<0)&(c>0)));reversal=int(np.sum((r>0)&(c<0)));wrong=int(np.sum((r<0)&(c<0)));nties=int(ties.sum())
    assert both+correction+reversal+wrong+nties==n
    credit=((c+1)/2)-((r+1)/2);se=float(credit.std(ddof=1)/np.sqrt(n))
    return dict(pairs=n,both_correct=both,R21_correct_other_wrong=reversal,R21_wrong_other_correct=correction,both_wrong=wrong,either_tied=nties,R21_tied=int(np.sum(r==0)),other_tied=int(np.sum(c==0)),complementary_correction_rate=correction/n,harmful_reversal_rate=reversal/n,net_strict_correction=(correction-reversal)/n,R21_error_repair_fraction=correction/max(1,int(np.sum(r<0))),sampled_AUC_credit_difference=float(credit.mean()),Monte_Carlo_SE=se,MC_CI_low=float(credit.mean()-1.96*se),MC_CI_high=float(credit.mean()+1.96*se),statistic='Sampled fixed-bank positive-negative pairs, not exact ROC-AUC/generalization CI')
def classify(deltas,integrity=True,ready=True,reliable=True,promotable=True):
    d=np.asarray(deltas,dtype=np.float64)
    if d.shape!=(2,3) or not np.isfinite(d).all():raise ValueError('Need separate42/2026 x three-fold deltas; no independent repeated-CV pooling')
    means=d.mean(1);positive=(d>0).sum(1);worst=float(d.min());numeric=bool((means>=.0005).all() and (positive>=2).all() and worst>=-.001)
    exploratory=bool((means>0).all() and (d>0).sum()>=4 and d.sum()-d.max()>0 and worst>=-.001)
    strict=bool(numeric and integrity and ready and reliable and promotable)
    return dict(strict_promoted=strict,numeric_strict_gate=numeric,exploratory_numeric=exploratory,status='strict_qualified' if strict else 'exploratory_small_gain_not_promoted' if exploratory and promotable else 'diagnostic_not_promotable' if not promotable else 'not_promoted',delta_seed42=float(means[0]),delta_seed2026=float(means[1]),minimum_seed_gain=float(means.min()),positive_folds_seed42=int(positive[0]),positive_folds_seed2026=int(positive[1]),positive_folds_total=int((d>0).sum()),worst_fold_delta=worst,sum_gains_excluding_best_fold=float(d.sum()-d.max()),integrity_passed=integrity,full_data_ready=ready,convergence_reliable=reliable,promotion_eligible=promotable)
def select_one(rows):
    qualified=[r for r in rows if r['strict_promoted']]
    if not qualified:return 'R21-01'
    ordered=sorted(qualified,key=lambda r:(-r['minimum_seed_gain'],-r['positive_folds_total'],-r['worst_fold_delta'],r['physical_predictors'],not r['existing_full_bundle'],r['recipe']!='R21-01',r['recipe']))
    return ordered[0]['recipe']

@contextmanager
def singleton(path=None):
    import msvcrt
    path=Path(path or OUT/'runner.lock');path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as lock:
        lock.seek(0,2)
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e:raise RuntimeError('Another E25 process owns the exclusive OS lock') from e
        try:
            save(OUT/'runner_owner.json',dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started_unix=time.time()));yield
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
@contextmanager
def measured(stage):
    stop=threading.Event();samples=[];proc=psutil.Process();start=time.perf_counter()
    first=proc.memory_info();samples.append(dict(time=time.time(),RSS=first.rss,private=getattr(first,'private',0),available_RAM=psutil.virtual_memory().available,CPU_seconds=sum(proc.cpu_times()[:2])))
    def sample():
        while not stop.is_set():
            m=proc.memory_info();samples.append(dict(time=time.time(),RSS=m.rss,private=getattr(m,'private',0),available_RAM=psutil.virtual_memory().available,CPU_seconds=sum(proc.cpu_times()[:2])));stop.wait(1)
    t=threading.Thread(target=sample,daemon=True);t.start()
    try:yield
    finally:
        stop.set();t.join(3);last=proc.memory_info();samples.append(dict(time=time.time(),RSS=last.rss,private=getattr(last,'private',0),available_RAM=psutil.virtual_memory().available,CPU_seconds=sum(proc.cpu_times()[:2])));save(OUT/'resources'/f'{stage}.json',dict(stage=stage,seconds=time.perf_counter()-start,peak_RSS=max(r['RSS'] for r in samples),minimum_available_RAM=min(r['available_RAM'] for r in samples),CPU_seconds=samples[-1]['CPU_seconds']-samples[0]['CPU_seconds'],physical_RAM_floor=None,compute_threads=2,measurements=samples))
class StageLedger:
    def __init__(self,path=None):self.path=Path(path or OUT/'stage_ledger.json');self.rows=read(self.path) if self.path.exists() else []
    def execute(self,name,function):
        old=next((r for r in reversed(self.rows) if r['stage']==name and r['status']=='complete'),None)
        if old:
            for p,h in old['outputs'].items():assert sha256(ROOT/p)==h,('Completed stage artifact corrupt',p)
            print('Reusing E25 stage',name,flush=True);return
        self.rows.append(dict(stage=name,status='running',started_unix=time.time()));save(self.path,self.rows);save(OUT/'run_state.json',dict(status='running',stage=name,owner_pid=os.getpid(),model_fits=0))
        start=time.perf_counter()
        try:
            with measured(name):paths=function()
            self.rows[-1].update(status='complete',seconds=time.perf_counter()-start,outputs={str(Path(p).relative_to(ROOT)):sha256(Path(p)) for p in paths});save(self.path,self.rows)
        except BaseException as exc:self.rows[-1].update(status='interrupted',error=repr(exc),seconds=time.perf_counter()-start);save(self.path,self.rows);raise
