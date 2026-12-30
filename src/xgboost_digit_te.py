"""E19: exact E15 raw-design prefix plus18 numerical legacy TE columns; fixed recipes."""
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss,log_loss
from src.per_value_hierarchical_te import ORIGINAL,validate_frame
from src.digit_key_target_encoder import FEATURE_NAMES
from src.classical_ml_preprocessing import preprocessor,preprocessing_metadata
from src.glm_initialized_lightgbm import te_logit

FEATURES=ORIGINAL+FEATURE_NAMES
RECIPES={'R19-A':.25,'R19-B':.5}


class XGBDesign:
    def __init__(self,schema,arm='X1'):
        if arm not in ['X0','X1']:raise ValueError('Unknown arm')
        self.schema=schema;self.arm=arm
    def validate(self,x):
        if x.columns.tolist()!=(ORIGINAL if self.arm=='X0' else FEATURES):raise ValueError('Feature order/schema mismatch')
        validate_frame(x[ORIGINAL])
        if self.arm=='X1':
            a=x[FEATURE_NAMES].to_numpy(dtype=np.float64)
            if not np.isfinite(a).all() or not ((a>=0)&(a<=1)).all():raise ValueError('Invalid TE values')
    def fit(self,x):
        self.validate(x);self.raw=preprocessor('xgboost',self.schema).fit(x[ORIGINAL]);self.raw_metadata=preprocessing_metadata(self.raw)
        self.names=self.raw_metadata['encoded_feature_names']+(FEATURE_NAMES if self.arm=='X1' else []);return self
    def transform(self,x):
        self.validate(x);raw=self.raw.transform(x[ORIGINAL]);assert raw.dtype==np.float32 and raw.ndim==2
        if self.arm=='X0':return raw
        # Append TE after E15's entire raw54 prefix; explicit zeros stay dense, not implicit-missing.
        a=np.empty((len(x),raw.shape[1]+18),dtype=np.float32);a[:,:raw.shape[1]]=raw;a[:,raw.shape[1]:]=x[FEATURE_NAMES].to_numpy(dtype=np.float32)
        return a
    def metadata(self):return dict(arm=self.arm,names=self.names,raw=self.raw_metadata,encoded_columns=len(self.names),matrix_dtype='float32',matrix_sparse=False,TE_key_precision='float64 before model conversion',column_order='unchanged E15 raw prefix then18 numerical TE')


def selection(model,cap=1500,patience=100):
    curve=model.evals_result()['validation_0']['auc'];best=int(model.best_iteration);rounds=best+1;evaluated=len(curve)
    converged=evaluated-rounds>=patience
    return dict(best_iteration_zero_based=best,selected_rounds=rounds,evaluated_rounds=evaluated,cap=cap,patience=patience,converged=converged,cap_limited=not converged,convergence_status='early_stopped' if converged else 'cap_hit_inconclusive')


def logit_blend(b3,x1,weight):
    if weight not in [.25,.5]:raise ValueError('Unregistered ensemble weight')
    a,b=np.asarray(b3),np.asarray(x1)
    if a.shape!=b.shape:raise ValueError('Unaligned prediction vectors')
    return expit((1-weight)*te_logit(a)+weight*te_logit(b))


def gate(deltas,valid=True,strict=True):
    a=np.asarray(deltas,dtype=np.float64)
    return bool(valid and len(a)==3 and ((a.mean()>=.0005) if strict else (a.mean()>0)) and (a>0).sum()>=2 and a.min()>=-.001)


def decision(gates):
    strict=[];weak=[]
    for candidate in ['X1','R19-A','R19-B']:
        rows=[g for g in gates if g['candidate']==candidate]
        if len(rows)!=2 or {r['seed'] for r in rows}!={42,2026}:continue
        if all(r['strict_gate'] for r in rows):strict.append(candidate)
        elif candidate!='X1' and all(r['weak_gate'] for r in rows):weak.append(candidate)
    if strict:
        minima={c:min(r['mean_delta_auc'] for r in gates if r['candidate']==c) for c in strict};best=max(minima.values());winner=next(c for c in ['X1','R19-A','R19-B'] if c in minima and best-minima[c]<=1e-4)
        return dict(status='xgb_candidate_found' if winner=='X1' else 'ensemble_candidate_found',selected=winner,strict_candidates=strict,exploratory_candidates=weak)
    return dict(status='exploratory_competition_candidate' if weak else 'full_cv_no_material_gain',selected=None,strict_candidates=[],exploratory_candidates=weak)


def pair_disagreements(b3,x1,y,indices,n=200000,rng_seed=19731,chunk=50000):
    ids=np.asarray(indices);y=np.asarray(y);rng=np.random.default_rng(rng_seed);pos=ids[y[ids]==1];neg=ids[y[ids]==0]
    if not len(pos) or not len(neg):raise ValueError('Both target classes required')
    positive=pos[rng.integers(len(pos),size=n)];negative=neg[rng.integers(len(neg),size=n)];counts=dict(both_correct=0,b3_correct_x1_wrong=0,b3_wrong_x1_correct=0,both_wrong=0,any_ties=0)
    for start in range(0,n,chunk):
        a,b=positive[start:start+chunk],negative[start:start+chunk];sa=np.sign(b3[a]-b3[b]);sb=np.sign(x1[a]-x1[b]);counts['both_correct']+=int(((sa>0)&(sb>0)).sum());counts['b3_correct_x1_wrong']+=int(((sa>0)&(sb<0)).sum());counts['b3_wrong_x1_correct']+=int(((sa<0)&(sb>0)).sum());counts['both_wrong']+=int(((sa<0)&(sb<0)).sum());counts['any_ties']+=int(((sa==0)|(sb==0)).sum())
    import hashlib
    assert sum(counts.values())==n
    return dict(counts,pairs=n,rng_seed=rng_seed,chunk=chunk,pair_indices_sha256=hashlib.sha256(np.column_stack([positive,negative]).astype('<i8').tobytes()).hexdigest(),exact_auc=False)


def correlation(a,b):
    if len(a)<2 or np.std(a)==0 or np.std(b)==0:return dict(pearson=None,spearman=None)
    return dict(pearson=float(np.corrcoef(a,b)[0,1]),spearman=float(spearmanr(a,b).statistic))


def scores(p,y):
    p=np.asarray(p,dtype=np.float64);z=te_logit(p)
    return dict(rows=len(p),probability_mean=float(p.mean()),probability_std=float(p.std()),p01=float(np.quantile(p,.01)),median=float(np.median(p)),p99=float(np.quantile(p,.99)),minimum=float(p.min()),maximum=float(p.max()),logit_mean=float(z.mean()),logit_std=float(z.std()),saturation_ratio=float(((p<=1e-6)|(p>=1-1e-6)).mean()),unique_scores=int(np.unique(p).size),brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,p,labels=[0,1])),prevalence=float(np.mean(y)))
