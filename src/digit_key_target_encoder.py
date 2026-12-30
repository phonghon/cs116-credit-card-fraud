"""Experiment10: exact key specification và complement-only smoothed target maps."""
import hashlib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype,is_bool_dtype
from sklearn.model_selection import StratifiedKFold

SOURCE_COLUMNS=['amount_usd','hours_since_last_txn','distance_from_home_km','account_balance_usd','velocity_score','merchant_risk_score']
KEY_TYPES=['integer','tenths','cents']
KEY_NAMES=[f'{c}__{k}' for c in SOURCE_COLUMNS for k in KEY_TYPES]
FEATURE_NAMES=[f'digit_te__{name}' for name in KEY_NAMES]
SMOOTHING=20.0
ENCODER_SEED=731
PRIOR_TOLERANCE=1e-5


def index_hash(a):
    return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()


def make_keys(frame):
    values={}
    for col in SOURCE_COLUMNS:
        if col not in frame or not is_numeric_dtype(frame[col]) or is_bool_dtype(frame[col]):
            raise ValueError(f'{col}: cần numeric không bool')
        x=frame[col].to_numpy(dtype='float64')
        if not np.isfinite(x).all() or np.any(np.abs(x)>=np.iinfo('int64').max/101):
            raise ValueError(f'{col}: missing/Inf hoặc int64 overflow')
        values[f'{col}__integer']=np.floor(x+1e-9).astype('int64')
        values[f'{col}__tenths']=np.floor(10*x+1e-6).astype('int64')
        values[f'{col}__cents']=np.rint(100*x).astype('int64') % 100
    return pd.DataFrame(values,index=frame.index)


def validate_y(y,n):
    y=np.asarray(y)
    if y.ndim!=1 or len(y)!=n or not np.isfinite(y).all() or not np.isin(y,[0,1]).all() or n==0:
        raise ValueError('Training labels phải binary finite, đúng số rows')
    return y.astype('float64',copy=False)


class RiskMapping:
    """Không có API nhận validation labels; prior và sum chỉ từ fit population."""
    def fit(self,keys,y):
        if keys.columns.tolist()!=KEY_NAMES:raise ValueError('Key schema khác')
        y=validate_y(y,len(keys));self.prior=float(y.mean());self.n=len(keys)
        self.tables={}
        for name in KEY_NAMES:
            table=pd.DataFrame({'key':keys[name].to_numpy(),'target':y}).groupby('key',sort=False).target.agg(['count','sum'])
            table['rate']=(table['sum']+SMOOTHING*self.prior)/(table['count']+SMOOTHING)
            self.tables[name]=table
        return self

    def transform(self,keys,diagnostics=False):
        if keys.columns.tolist()!=KEY_NAMES or not hasattr(self,'tables'):raise ValueError('Mapping/schema chưa hợp lệ')
        encoded=np.empty((len(keys),len(KEY_NAMES)),dtype='float64');rows=[]
        for j,(name,feature) in enumerate(zip(KEY_NAMES,FEATURE_NAMES)):
            t=self.tables[name];a=keys[name].map(t.rate).fillna(self.prior).to_numpy(dtype='float64');encoded[:,j]=a
            if diagnostics:
                count=t['count'].to_numpy();support=keys[name].map(t['count']).fillna(0).to_numpy(dtype='float64')
                rows.append(dict(source_column=name.rsplit('__',1)[0],key_type=name.rsplit('__',1)[1],encoded_feature=feature,
                    training_rows=self.n,encoded_rows=len(keys),unique_training_keys=len(t),singleton_key_ratio=float((count==1).mean()),
                    singleton_training_row_ratio=float((count==1).sum()/self.n),median_group_count=float(np.median(count)),
                    rare_key_ratio_lt5=float((count<5).mean()),rare_training_sample_ratio_lt5=float(count[count<5].sum()/self.n),
                    support_min=int(count.min()),support_p25=float(np.quantile(count,.25)),support_p75=float(np.quantile(count,.75)),
                    support_p95=float(np.quantile(count,.95)),support_max=int(count.max()),
                    unseen_encoded_rows=int((support==0).sum()),unseen_encoded_ratio=float((support==0).mean()),
                    encoded_support_median=float(np.median(support)),training_prior=self.prior,
                    te_mean=float(a.mean()),te_std=float(a.std()),te_min=float(a.min()),te_max=float(a.max()),
                    fraction_near_prior=float((np.abs(a-self.prior)<=PRIOR_TOLERANCE).mean()),
                    mean_data_weight=float(np.mean(support/(support+SMOOTHING))),nearly_constant=bool(a.std()<1e-8)))
        if not np.isfinite(encoded).all() or not ((encoded>=0)&(encoded<=1)).all():raise ValueError('TE ngoài [0,1]/không finite')
        return encoded,rows


def crossfit_encode(training,training_y,validation,training_indices,validation_indices,folds=None,check=None):
    """Chỉ training_y được truyền vào; mỗi held-out chunk chỉ nhận complement counts/sums/prior."""
    if np.intersect1d(training_indices,validation_indices).size:raise ValueError('Training/validation indices overlap')
    if len(training_indices)!=len(training) or len(validation_indices)!=len(validation):raise ValueError('Index lengths khác')
    y=validate_y(training_y,len(training));unique,count=np.unique(y,return_counts=True)
    if len(unique)!=2 or count.min()<5:raise ValueError('Mỗi training class cần ít nhất5 rows cho encoder Stratified5Fold')
    kt,kv=make_keys(training),make_keys(validation)
    if folds is None:folds=list(StratifiedKFold(5,shuffle=True,random_state=ENCODER_SEED).split(np.zeros(len(y)),y))
    if len(folds)!=5:raise ValueError('Cần đúng5 encoder folds')
    encoded=np.full((len(y),18),np.nan,dtype='float64');seen=np.zeros(len(y),dtype='uint8');assign=np.zeros(len(y),dtype='uint8')
    audit=[];diagnostics=[]
    for j,(fit,hold) in enumerate(folds,1):
        if check:check()
        fit,hold=np.asarray(fit),np.asarray(hold)
        if len(np.unique(fit))!=len(fit) or len(np.unique(hold))!=len(hold) or np.intersect1d(fit,hold).size or not np.array_equal(np.union1d(fit,hold),np.arange(len(y))):
            raise ValueError('Encoder complement/holdout không đúng partition')
        m=RiskMapping().fit(kt.iloc[fit],y[fit]);a,ds=m.transform(kt.iloc[hold],diagnostics=True)
        encoded[hold]=a;seen[hold]+=1;assign[hold]=j
        audit.append(dict(encoding_fold=j,fit_rows=len(fit),held_out_rows=len(hold),fit_global_index_sha256=index_hash(np.asarray(training_indices)[fit]),
                          held_out_global_index_sha256=index_hash(np.asarray(training_indices)[hold]),fit_positive=int(y[fit].sum()),prior=m.prior,overlap=0))
        diagnostics.extend(dict(role='crossfit_training',encoding_fold=j,**d) for d in ds)
    if not np.all(seen==1) or not np.isfinite(encoded).all():raise ValueError('Mỗi training row phải encode đúng một lần')
    full=RiskMapping().fit(kt,y);valid,ds=full.transform(kv,diagnostics=True)
    diagnostics.extend(dict(role='validation',encoding_fold=0,**d) for d in ds)
    integrity=dict(training_rows=len(y),validation_rows=len(validation),training_index_sha256=index_hash(training_indices),
                   validation_index_sha256=index_hash(validation_indices),encoded_once=True,self_label_excluded=True,
                   validation_labels_available_to_encoder=False,full_mapping_prior=full.prior,full_mapping_fit_rows=len(y),
                   encoder_seed=ENCODER_SEED,encoder_folds=audit)
    return encoded,valid,diagnostics,integrity,assign
