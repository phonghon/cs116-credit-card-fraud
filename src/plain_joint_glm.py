"""E20 wide60 key registry, complement-only m20/m50 TE and train-local sparse GLM."""
import numpy as np,pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from src.per_value_hierarchical_te import ORIGINAL,NUMERIC,CATEGORICAL,BOOLEAN,validate_frame,exact_keys,multiscale_keys
from src.digit_key_target_encoder import SOURCE_COLUMNS,make_keys,validate_y,index_hash
from src.glm_initialized_lightgbm import te_logit,GLM_CONFIGS

LOG_COLUMNS=['amount_usd','account_balance_usd','hours_since_last_txn']
REGISTRY=[dict(name=f'value__{c}',source=c,kind='exact_value',formula='exact numeric identity' if c in NUMERIC else 'string category identity' if c in CATEGORICAL else '0/1 boolean identity') for c in ORIGINAL]
for c in SOURCE_COLUMNS:
    for kind,formula in [('integer','floor(float64(x)+1e-9)'),('tenths','floor(10*float64(x)+1e-6)'),('cents','rint(100*float64(x))%100'),('coarse','floor(float64(x)/10)'),('leading1','(sign,length,first1) of epsilon-adjusted integer'),('leading2','(sign,length,first2) of epsilon-adjusted integer')]:REGISTRY.append(dict(name=f'digit__{c}__{kind}',source=c,kind=kind,formula=formula))
# Structural identity deduplication only: never merge independent source columns because their
# observed keys happen to coincide. Registry is label-free and fixed across all I/T populations.
REGISTRY=list({(r['source'],r['kind']):r for r in REGISTRY}.values());NAMES=[r['name'] for r in REGISTRY];TE_NAMES=[f'wide_te__{n}' for n in NAMES]
JOINT_NAMES=[r['name'] for r in REGISTRY if r['source'] in NUMERIC]
ARMS={f'G{i}':dict(smoothing=20 if i==1 else 50,log1p=i>=3,C=.01 if i>=4 else .3,joint=i==5,solver='lbfgs',max_iter=3000,tol=1e-6,fit_intercept=True,class_weight=None,random_state=42) for i in range(1,6)}


def model_parameters(arm):
    a=ARMS[arm];return {k:a[k] for k in ['C','solver','max_iter','tol','fit_intercept','class_weight','random_state']}


def keys(raw):
    validate_frame(raw);exact=exact_keys(raw);legacy=make_keys(raw);multi=multiscale_keys(raw);out={}
    for r in REGISTRY:
        c,k=r['source'],r['kind'];out[r['name']]=exact[c] if k=='exact_value' else legacy[f'{c}__{k}'] if k in ['integer','tenths','cents'] else multi[f'{c}__{k}']
    return pd.DataFrame(out,index=raw.index)[NAMES]


class WideEncoder:
    def __init__(self,smoothing):
        if smoothing not in [20,50]:raise ValueError('Unregistered smoothing')
        self.smoothing=smoothing
    def fit_keys(self,k,y):
        y=validate_y(y,len(k));assert k.columns.tolist()==NAMES;self.prior=float(y.mean());self.tables={}
        for name in NAMES:
            code,unique=pd.factorize(k[name],sort=False);assert (code>=0).all();count=np.bincount(code);positive=np.bincount(code,weights=y);rate=(positive+self.smoothing*self.prior)/(count+self.smoothing)
            self.tables[name]=pd.DataFrame(dict(count=count,positive=positive,rate=rate),index=pd.Index(unique))
        return self
    def transform_keys(self,k,diagnostics=False):
        if k.columns.tolist()!=NAMES:raise ValueError('Key registry mismatch')
        a=np.empty((len(k),len(NAMES)),np.float64);diag=[]
        for j,name in enumerate(NAMES):
            t=self.tables[name];s=k[name].map(t.rate);a[:,j]=s.fillna(self.prior).to_numpy(np.float64)
            if diagnostics:
                support=k[name].map(t['count']).fillna(0).to_numpy();diag.append(dict(key=name,smoothing=self.smoothing,training_prior=self.prior,training_categories=len(t),validation_unseen_ratio=float(s.isna().mean()),validation_support_median=float(np.median(support)),support_lt5_ratio=float((support<5).mean())))
        assert np.isfinite(a).all() and ((a>=0)&(a<=1)).all();return (a,diag) if diagnostics else a
    def transform(self,raw):return self.transform_keys(keys(raw))


def crossfit(raw,y,valid,ti,vi,smoothing,check=lambda:None,reference_indices=None,folds=None):
    validate_frame(raw);validate_frame(valid);y=validate_y(y,len(raw));ti,vi=np.asarray(ti),np.asarray(vi)
    if len(raw)!=len(ti) or len(valid)!=len(vi) or len(np.unique(ti))!=len(ti) or len(np.unique(vi))!=len(vi) or np.intersect1d(ti,vi).size:raise ValueError('Invalid/overlapping row scopes')
    reference=np.sort(ti) if reference_indices is None else np.asarray(reference_indices)
    if not np.array_equal(np.sort(reference),np.sort(ti)):raise ValueError('Wrong reference population')
    order=pd.Index(ti).get_indexer(reference);inverse=np.argsort(order);ys=y[order];check();kt=keys(raw.iloc[order]);check();kv=keys(valid)
    folds=list(StratifiedKFold(5,shuffle=True,random_state=731).split(np.zeros(len(ys)),ys)) if folds is None else folds
    a=np.full((len(raw),len(NAMES)),np.nan);assignment=np.zeros(len(raw),np.uint8);proof=[]
    for f,(fit,held) in enumerate(folds,1):
        check();assert not np.intersect1d(fit,held).size and not assignment[held].any();assignment[held]=f;prior=float(ys[fit].mean());proof.append(dict(fold=f,fit_hash=index_hash(reference[fit]),held_hash=index_hash(reference[held]),fit_rows=len(fit),held_rows=len(held),prior=prior,positives=int(ys[fit].sum())))
    if not assignment.all():raise ValueError('Incomplete CF folds')
    # One column at a time bounds intermediate allocations; factorization uses training keys only.
    for j,name in enumerate(NAMES):
        check();code,unique=pd.factorize(kt[name],sort=False);size=len(unique)
        for fit,held in folds:
            count=np.bincount(code[fit],minlength=size);positive=np.bincount(code[fit],weights=ys[fit],minlength=size);prior=ys[fit].mean();a[held,j]=((positive+smoothing*prior)/(count+smoothing))[code[held]]
    encoder=WideEncoder(smoothing).fit_keys(kt,ys);b,diag=encoder.transform_keys(kv,True);assert np.isfinite(a).all()
    return a[inverse],b,encoder,diag,dict(training_hash=index_hash(ti),validation_hash=index_hash(vi),reference_hash=index_hash(reference),smoothing=smoothing,encoder_seed=731,folds=proof,self_label_excluded=True,validation_labels_available_to_encoder=False,registry=NAMES),assignment[inverse]


def joint_keys(raw):
    k=keys(raw)[JOINT_NAMES]
    for c in k:
        if c.endswith(('__leading1','__leading2')):k[c]=k[c].map(lambda x:f'{x[0]}|{x[1]}|{x[2]}')
    return k


class SparseDesign:
    def __init__(self,arm):
        if arm not in ARMS:raise ValueError('Unregistered GLM arm')
        self.arm=arm;self.config=ARMS[arm]
    def numeric_values(self,raw):
        validate_frame(raw);x=raw[NUMERIC].to_numpy(np.float64,copy=True)
        if self.config['log1p']:
            for c in LOG_COLUMNS:
                j=NUMERIC.index(c)
                if (x[:,j]<=-1).any():raise ValueError('protocol_conflict: log1p requires x > -1: '+c)
                x[:,j]=np.log1p(x[:,j])
        return x
    def fit(self,raw,te,check=lambda:None):
        if np.asarray(te).shape!=(len(raw),len(NAMES)):raise ValueError('TE dimensions differ from registry')
        check();self.numeric=StandardScaler().fit(self.numeric_values(raw));self.ohe=OneHotEncoder(handle_unknown='ignore',sparse_output=True,dtype=np.float64).fit(raw[CATEGORICAL].astype(str));self.te=StandardScaler().fit(te_logit(te));self.training_rows=len(raw);self.joint=None
        self.names=[f'numeric__{c}' for c in NUMERIC]+[f'boolean__{c}' for c in BOOLEAN]+self.ohe.get_feature_names_out(CATEGORICAL).tolist()+[f'logit__{c}' for c in TE_NAMES]
        if self.config['joint']:
            check();self.joint=OneHotEncoder(handle_unknown='ignore',min_frequency=5,sparse_output=True,dtype=np.float64).fit(joint_keys(raw));self.names+=['joint__'+n for n in self.joint.get_feature_names_out(JOINT_NAMES)]
        return self
    def _transform_chunk(self,raw,te,check=lambda:None):
        if np.asarray(te).shape!=(len(raw),len(NAMES)):raise ValueError('TE registry/rows mismatch')
        check();blocks=[sparse.csr_matrix(self.numeric.transform(self.numeric_values(raw))),sparse.csr_matrix(raw[BOOLEAN].to_numpy(np.float64)),self.ohe.transform(raw[CATEGORICAL].astype(str)),sparse.csr_matrix(self.te.transform(te_logit(te)))];check()
        if self.joint is not None:blocks.append(self.joint.transform(joint_keys(raw)));check()
        x=sparse.hstack(blocks,format='csr',dtype=np.float64);assert np.isfinite(x.data).all() and x.shape[1]==len(self.names);return x
    def transform(self,raw,te,check=lambda:None):
        # Same fitted scalers/vocabulary and exact per-row feature values as _transform_chunk.
        # Allocate one bounded final CSR buffer; do not retain full-size blocks plus hstack copies.
        if np.asarray(te).shape!=(len(raw),len(NAMES)):raise ValueError('TE registry/rows mismatch')
        if not len(raw):raise ValueError('Empty design matrix')
        validate_frame(raw);check();per_row=len(NUMERIC)+len(BOOLEAN)+len(CATEGORICAL)+len(NAMES)+(len(JOINT_NAMES) if self.joint is not None else 0);capacity=len(raw)*per_row
        itype=np.int64 if max(capacity,len(self.names))>np.iinfo(np.int32).max else np.int32
        data=np.empty(capacity,np.float64);indices=np.empty(capacity,itype);indptr=np.empty(len(raw)+1,itype);indptr[0]=0;used=0
        for start in range(0,len(raw),10000):
            check();stop=min(len(raw),start+10000);block=self._transform_chunk(raw.iloc[start:stop],np.asarray(te)[start:stop],check);end=used+block.nnz
            if end>capacity:raise AssertionError('CSR nonzero bound violated')
            data[used:end]=block.data;indices[used:end]=block.indices;indptr[start+1:stop+1]=block.indptr[1:]+used;used=end;del block
        check();x=sparse.csr_matrix((data[:used],indices[:used],indptr),shape=(len(raw),len(self.names)),copy=False);assert x.nnz==used;return x
    def metadata(self):
        joint=None
        if self.joint is not None:joint=dict(input_keys=JOINT_NAMES,unique_category_counts=[len(x) for x in self.joint.categories_],rare_category_counts=[0 if x is None else len(x) for x in self.joint.infrequent_categories_],output_columns=len(self.joint.get_feature_names_out(JOINT_NAMES)),min_frequency=5,handle_unknown='ignore')
        return dict(arm=self.arm,config=self.config,training_rows=self.training_rows,columns=len(self.names),names=self.names,numeric_mean=self.numeric.mean_.tolist(),numeric_scale=self.numeric.scale_.tolist(),te_mean=self.te.mean_.tolist(),te_scale=self.te.scale_.tolist(),categories=[x.tolist() for x in self.ohe.categories_],joint=joint,dtype='float64',format='csr')


def select_glm(rows):
    valid=[r for r in rows if r['arm'] in ARMS and r['converged']]
    if not valid:return None
    best=max(r['roc_auc'] for r in valid);tied=[r for r in valid if best-r['roc_auc']<.0001]
    # Nested recipes in registry order specify increasing conceptual complexity.
    return min(tied,key=lambda r:(int(r['arm'][1:]),r.get('matrix_bytes',0),r.get('fit_seconds',0)))['arm']


def fixed_ensemble(b3,glm):
    if np.asarray(b3).shape!=np.asarray(glm).shape:raise ValueError('Unaligned vectors')
    from scipy.special import expit
    return expit(.75*te_logit(b3)+.25*te_logit(glm))
