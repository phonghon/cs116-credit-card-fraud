"""Experiment14:6 crossed keys +4 modulo keys; reuse nguyên Digit-Key encoder10."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.digit_key_target_encoder import (make_keys,crossfit_encode,validate_y,index_hash,FEATURE_NAMES)
from src.common import fit_schema,transform

PAIRS=[('C1','amount_usd__cents','merchant_category'),
       ('C2','merchant_risk_score__tenths','channel'),
       ('C3','velocity_score__tenths','auth_method'),
       ('C4','hours_since_last_txn__integer','is_new_merchant'),
       ('C5','distance_from_home_km__integer','device_type'),
       ('C6','account_balance_usd__cents','card_type')]
KEY_NAMES=[p[0] for p in PAIRS]+['M1','M2','M3','M4']
NEW_FEATURES=[f'e14_te__{name}' for name in KEY_NAMES]
BUNDLES={'A1':[],'R1':NEW_FEATURES[:6],'R2':NEW_FEATURES[6:],'R3':NEW_FEATURES}


def context_token(value):
    if pd.isna(value):return ('missing','')
    if isinstance(value,(bool,np.bool_)):return ('bool',int(value))
    if isinstance(value,(int,np.integer,float,np.floating)) and value in [0,1]:return ('bool',int(value))
    if not isinstance(value,str):raise ValueError('Context categorical phải string hoặc binary boolean')
    return ('string',value)


def new_keys(frame):
    original=make_keys(frame);out={}
    for name,numeric,context in PAIRS:
        if context not in frame:raise ValueError(f'Missing registered context: {context}')
        tokens=[context_token(v) for v in frame[context]]
        out[name]=pd.Series([(int(n),*c) for n,c in zip(original[numeric].to_numpy(),tokens)],index=frame.index,dtype=object)
    for name,column,modulo in [('M1','amount_usd__integer',10),('M2','amount_usd__integer',100),
        ('M3','account_balance_usd__integer',100),('M4','hours_since_last_txn__tenths',10)]:
        out[name]=original[column].to_numpy()%modulo
    return pd.DataFrame(out,index=frame.index)[KEY_NAMES]


class NewMapping:
    """Fit chỉ nhận permitted training labels; không có validation-label argument."""
    def fit(self,keys,y):
        if keys.columns.tolist()!=KEY_NAMES:raise ValueError('New-key order mismatch')
        y=validate_y(y,len(keys));self.prior=float(y.mean());self.n=len(y);self.tables={}
        for j,name in enumerate(KEY_NAMES):
            table=pd.DataFrame({'key':keys[name].to_numpy(),'target':y}).groupby('key',sort=False).target.agg(['count','sum'])
            smoothing=100. if j<6 else 20.;minimum=20 if j<6 else 1
            table['rate']=(table['sum']+smoothing*self.prior)/(table['count']+smoothing)
            table.loc[table['count']<minimum,'rate']=self.prior
            self.tables[name]=table
        return self

    def transform(self,keys,diagnostics=True):
        if keys.columns.tolist()!=KEY_NAMES:raise ValueError('New-key schema mismatch')
        encoded=np.empty((len(keys),10),dtype=np.float64);rows=[]
        for j,name in enumerate(KEY_NAMES):
            table=self.tables[name];minimum=20 if j<6 else 1
            support=keys[name].map(table['count']).fillna(0).to_numpy(dtype=np.float64)
            values=keys[name].map(table['rate']).fillna(self.prior).to_numpy(dtype=np.float64)
            encoded[:,j]=values
            if diagnostics:
                count=table['count'].to_numpy();positive=table['sum'].to_numpy()
                rows.append(dict(key=name,feature=NEW_FEATURES[j],kind='crossed' if j<6 else 'modulo',
                    smoothing=100 if j<6 else 20,minimum_support=minimum,fit_rows=self.n,encoded_rows=len(keys),training_prior=self.prior,
                    unique_keys=len(table),count_min=int(count.min()),count_p25=float(np.quantile(count,.25)),
                    count_median=float(np.median(count)),count_p95=float(np.quantile(count,.95)),count_max=int(count.max()),
                    fraction_fit_keys_below20=float((count<20).mean()),fraction_fit_rows_below20=float(count[count<20].sum()/self.n),
                    positive_support_median=float(np.median(positive)),positive_support_p95=float(np.quantile(positive,.95)),
                    positive_support_sum=int(positive.sum()),unseen_rate=float((support==0).mean()),
                    fraction_rows_using_group_estimate=float((support>=minimum).mean()),fraction_rows_below_minimum=float((support<minimum).mean()),
                    te_mean=float(values.mean()),te_std=float(values.std()),te_min=float(values.min()),te_max=float(values.max()),
                    fraction_exact_prior=float((values==self.prior).mean()),nearly_constant=bool(values.std()<1e-8),
                    mapping_memory_bytes=int(table.memory_usage(index=True,deep=True).sum())))
        if not np.isfinite(encoded).all() or not ((encoded>=0)&(encoded<=1)).all():raise ValueError('Invalid new TE')
        return encoded,rows


def prepare(training,training_y,validation,ti,vi,check=None,folds=None):
    """Return42+10 features; bundle selection giữ feature order cố định."""
    if np.intersect1d(ti,vi).size:raise ValueError('Training/validation overlap')
    y=validate_y(training_y,len(training))
    if folds is None:folds=list(StratifiedKFold(5,shuffle=True,random_state=731).split(np.zeros(len(y)),y))
    a0,b0,old_diag,old_proof,assigned=crossfit_encode(training,y,validation,ti,vi,folds=folds,check=check)
    kt,kv=new_keys(training),new_keys(validation);a=np.full((len(y),10),np.nan);proofs=[];diagnostics=[]
    for fold,(fit,held) in enumerate(folds,1):
        if check:check()
        assert np.all(assigned[held]==fold)
        mapping=NewMapping().fit(kt.iloc[fit],y[fit]);values,ds=mapping.transform(kt.iloc[held]);a[held]=values
        proofs.append(dict(fold=fold,training_index_sha256=index_hash(np.asarray(ti)[fit]),held_index_sha256=index_hash(np.asarray(ti)[held]),
            fit_rows=len(fit),held_rows=len(held),prior=mapping.prior,fit_positive=int(y[fit].sum())))
        diagnostics.extend(dict(role='crossfit_training',encoding_fold=fold,**d) for d in ds)
    full=NewMapping().fit(kt,y);b,ds=full.transform(kv)
    diagnostics.extend(dict(role='validation_full_map',encoding_fold=0,**d) for d in ds)
    if not np.isfinite(a).all():raise ValueError('Crossfit coverage missing')
    tx=pd.concat([training,pd.DataFrame(a0,index=training.index,columns=FEATURE_NAMES),pd.DataFrame(a,index=training.index,columns=NEW_FEATURES)],axis=1)
    vx=pd.concat([validation,pd.DataFrame(b0,index=validation.index,columns=FEATURE_NAMES),pd.DataFrame(b,index=validation.index,columns=NEW_FEATURES)],axis=1)
    schema=fit_schema(tx);tx,vx=transform(tx,schema),transform(vx,schema)
    proof=dict(original=old_proof,new_encoder_folds=proofs,training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi),
        encoded_once=True,self_label_excluded=True,validation_labels_available_to_encoder=False,encoder_seed=731,
        feature_order=tx.columns.tolist(),feature_dtypes={c:str(tx[c].dtype) for c in FEATURE_NAMES+NEW_FEATURES},
        compound_key='tuple(numeric_int,context_type_tag,context_value); missing separate from string literals',
        smoothing_cross=100,minimum_cross_support=20,smoothing_modulo=20)
    return tx,vx,schema,diagnostics,proof,assigned


def select_screen(rows):
    if {r['variant'] for r in rows}!={'A1','R1','R2','R3'} or len(rows)!=4:raise ValueError('Need exactly4 screening results')
    base=next(r for r in rows if r['variant']=='A1')['roc_auc']
    candidates=[dict(r,delta=r['roc_auc']-base) for r in rows if r['variant']!='A1']
    if any(not r['converged'] for r in rows):return dict(status='runtime_blocked',reason='Screening cap-hit/inconclusive convergence')
    eligible=[r for r in candidates if r['delta']>=.0005]
    if not eligible:return dict(status='screening_not_promising',threshold=.0005,best_delta=max(r['delta'] for r in candidates),selected=None)
    best=max(r['delta'] for r in eligible);frontier=[r for r in eligible if best-r['delta']<=.0001+1e-14]
    selected=min(frontier,key=lambda r:['R2','R1','R3'].index(r['variant']))
    return dict(status='screening_passed',threshold=.0005,tie_tolerance=.0001,selected=selected['variant'],selected_delta=selected['delta'],best_delta=best,
        tie_rule='Among candidates meeting threshold and within1e-4 of best, R2 thenR1 thenR3')
