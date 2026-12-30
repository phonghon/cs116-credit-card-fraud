"""E18: train-local sparse additive GLM and explicit external-margin composition."""
import time,warnings
import numpy as np,pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from src.per_value_hierarchical_te import ORIGINAL,NUMERIC,CATEGORICAL,BOOLEAN
from src.digit_key_target_encoder import FEATURE_NAMES

FEATURES=ORIGINAL+FEATURE_NAMES
GLM_CONFIGS=dict(B1=dict(C=1.,solver='lbfgs',max_iter=500,tol=1e-4,fit_intercept=True,class_weight=None,random_state=42),
    B2=dict(C=.3,solver='lbfgs',max_iter=1000,tol=1e-6,fit_intercept=True,class_weight=None,random_state=42))
EPS=1e-6


def te_logit(p):
    p=np.asarray(p,dtype=np.float64)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('TE must be finite probabilities')
    q=np.clip(p,EPS,1-EPS);return np.log(q)-np.log1p(-q)


def probability(z):
    z=np.asarray(z,dtype=np.float64)
    if not np.isfinite(z).all():raise ValueError('Nonfinite margin')
    return expit(z)


def blend(a1_probability,b3_margin):
    a=np.asarray(a1_probability);b=np.asarray(b3_margin)
    if a.shape!=b.shape:raise ValueError('Unaligned vectors')
    return probability(.5*te_logit(a)+.5*b)


def reconstruct(glm_margin,correction):
    z,d=np.asarray(glm_margin),np.asarray(correction)
    if z.shape!=d.shape:raise ValueError('Unaligned margins')
    f=z+d;return f,probability(f)


class Design:
    """No validation-label input; raw numeric scaling, flags0/1, categorical OHE, optional scaled TE logits."""
    def __init__(self,arm):
        if arm not in ['B1','B2']:raise ValueError('Unknown GLM arm')
        self.arm=arm
    def _validate(self,x):
        expected=ORIGINAL if self.arm=='B1' else FEATURES
        if x.columns.tolist()!=expected:raise ValueError('Exact feature schema/order required')
        if x.isna().any().any():raise ValueError('Missing raw/TE values')
        if not np.isfinite(x[NUMERIC].to_numpy(dtype=np.float64)).all():raise ValueError('Nonfinite numeric')
        if not x[BOOLEAN].isin([0,1,False,True]).all().all():raise ValueError('Boolean0/1 required')
    def fit(self,x):
        self._validate(x);self.numeric=StandardScaler().fit(x[NUMERIC].to_numpy(dtype=np.float64))
        self.ohe=OneHotEncoder(handle_unknown='ignore',sparse_output=True,dtype=np.float64).fit(x[CATEGORICAL].astype(str))
        self.te=StandardScaler().fit(te_logit(x[FEATURE_NAMES])) if self.arm=='B2' else None
        self.names=[f'numeric__{c}' for c in NUMERIC]+[f'boolean__{c}' for c in BOOLEAN]+self.ohe.get_feature_names_out(CATEGORICAL).tolist()+([f'logit__{c}' for c in FEATURE_NAMES] if self.te is not None else [])
        self.training_rows=len(x);return self
    def transform(self,x):
        self._validate(x);blocks=[sparse.csr_matrix(self.numeric.transform(x[NUMERIC].to_numpy(dtype=np.float64))),sparse.csr_matrix(x[BOOLEAN].to_numpy(dtype=np.float64)),self.ohe.transform(x[CATEGORICAL].astype(str))]
        if self.te is not None:blocks.append(sparse.csr_matrix(self.te.transform(te_logit(x[FEATURE_NAMES]))))
        result=sparse.hstack(blocks,format='csr',dtype=np.float64)
        if not np.isfinite(result.data).all():raise ValueError('Nonfinite design matrix')
        return result
    def metadata(self):
        return dict(arm=self.arm,training_rows=self.training_rows,names=self.names,numeric_mean=self.numeric.mean_.tolist(),numeric_scale=self.numeric.scale_.tolist(),
            categories=[a.tolist() for a in self.ohe.categories_],te_mean=self.te.mean_.tolist() if self.te else None,te_scale=self.te.scale_.tolist() if self.te else None,
            raw_numeric_transform='StandardScaler only; no log1p',te_transform='clip1e-6 then logit then StandardScaler' if self.te else None)


def matrix_info(x):return dict(rows=x.shape[0],columns=x.shape[1],nnz=x.nnz,bytes=x.data.nbytes+x.indices.nbytes+x.indptr.nbytes,dtype=str(x.dtype),format=x.format)


def fit_glm(x,y,params):
    started=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model=LogisticRegression(**params).fit(x,y)
    messages=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
    converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught) and int(model.n_iter_.max())<params['max_iter']
    return model,dict(fit_seconds=time.perf_counter()-started,converged=converged,status='converged' if converged else 'convergence_inconclusive',n_iter=int(model.n_iter_.max()),warnings=messages,penalty='L2 default',parameters=params)


def distribution(z,y=None):
    z=np.asarray(z,dtype=float)
    if not np.isfinite(z).all():raise ValueError('Nonfinite diagnostic margin')
    r=dict(rows=len(z),mean=float(z.mean()),std=float(z.std()),minimum=float(z.min()),p01=float(np.quantile(z,.01)),p10=float(np.quantile(z,.1)),median=float(np.median(z)),p90=float(np.quantile(z,.9)),p99=float(np.quantile(z,.99)),maximum=float(z.max()))
    if y is not None:r['by_class']={str(c):distribution(z[np.asarray(y)==c]) for c in [0,1]}
    return r


def correction_diagnostics(z,d,y=None):
    r=dict(glm=distribution(z,y),correction=distribution(d,y),final=distribution(np.asarray(z)+np.asarray(d),y),
        pearson_glm_correction=float(np.corrcoef(z,d)[0,1]) if np.std(z)>0 and np.std(d)>0 else None,
        spearman_glm_correction=float(spearmanr(z,d).statistic) if np.std(z)>0 and np.std(d)>0 else None)
    if y is not None:
        from sklearn.metrics import roc_auc_score
        r.update(correction_only_auc=float(roc_auc_score(y,d)),glm_auc=float(roc_auc_score(y,z)),final_margin_auc=float(roc_auc_score(y,np.asarray(z)+np.asarray(d))))
    return r


def coefficient_diagnostics(model,design,x):
    names=design.names;coef=model.coef_[0];assert len(names)==len(coef)==x.shape[1]
    groups={}
    for block,mask in [('numeric',[n.startswith('numeric__') for n in names]),('boolean',[n.startswith('boolean__') for n in names]),('te_logit',[n.startswith('logit__') for n in names]),('categorical',[not n.startswith(('numeric__','boolean__','logit__')) for n in names])]:
        idx=np.flatnonzero(mask)
        if len(idx):groups[block]=distribution(np.asarray(x[:,idx]@coef[idx]).ravel())
    return dict(coefficients=[dict(feature=n,coefficient=float(v),absolute=float(abs(v))) for n,v in zip(names,coef)],intercept=float(model.intercept_[0]),training_block_contributions=groups,
        te_correlation='In-scope scaled logit TE correlation; no feature pruning based on diagnostic')
