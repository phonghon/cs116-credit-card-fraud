"""E17 frozen42/66/84 representations. Exact keys, complement-only m20; legacy encoder unchanged."""
import time
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype,is_bool_dtype
from sklearn.model_selection import StratifiedKFold
from src.digit_key_target_encoder import (SOURCE_COLUMNS,FEATURE_NAMES,KEY_NAMES,RiskMapping,make_keys,
    crossfit_encode,validate_y,index_hash)
from src.common import fit_schema

ORIGINAL=['amount_usd','hours_since_last_txn','txn_count_last_24h','distance_from_home_km','card_age_months','customer_age',
    'account_balance_usd','cvv_retry_count','velocity_score','time_of_day_hour','day_of_week','merchant_risk_score','prior_disputes',
    'merchant_category','card_type','auth_method','channel','device_type','is_foreign_transaction','is_new_merchant','used_vpn',
    'ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']
CATEGORICAL=ORIGINAL[13:18];BOOLEAN=ORIGINAL[18:];NUMERIC=ORIGINAL[:13]
PV_FEATURES=[f'pv_te__{c}' for c in ORIGINAL]
MULTI_KEYS=[f'{c}__{key}' for c in SOURCE_COLUMNS for key in ['coarse','leading1','leading2']]
MULTI_FEATURES=[f'multiscale_te__{k}' for k in MULTI_KEYS]
FEATURES=dict(C0=ORIGINAL+FEATURE_NAMES,C1=ORIGINAL+FEATURE_NAMES+PV_FEATURES,C2=ORIGINAL+FEATURE_NAMES+PV_FEATURES+MULTI_FEATURES)


def native_frame(frame,schema):
    """Same native-category semantics as common.transform; CoW avoids duplicating84 float64 columns."""
    if frame.columns.tolist()!=schema['features']:raise ValueError('Feature order mismatch')
    out=frame.copy(deep=False)
    for name,levels in schema['categories'].items():out[name]=pd.Categorical(out[name],categories=levels)
    return out


def validate_frame(frame):
    if frame.columns.tolist()!=ORIGINAL:raise ValueError('Original24 schema/order mismatch; no target/id/extra predictor allowed')
    if frame.isna().any().any():raise ValueError('NaN/missing is not permitted')
    for c in NUMERIC:
        if not is_numeric_dtype(frame[c]) or is_bool_dtype(frame[c]):raise ValueError(f'{c}: numeric dtype required')
        if not np.isfinite(frame[c].to_numpy()).all():raise ValueError(f'{c}: Inf/nonfinite')
    for c in CATEGORICAL:
        if not all(isinstance(x,str) for x in frame[c].unique()):raise ValueError(f'{c}: stable string category identity required')
    for c in BOOLEAN:
        if not (is_bool_dtype(frame[c]) or is_numeric_dtype(frame[c])) or not frame[c].isin([0,1,False,True]).all():raise ValueError(f'{c}: Boolean0/1 required')


def exact_keys(frame):
    validate_frame(frame);keys={}
    for c in ORIGINAL:
        if c in CATEGORICAL:keys[c]=frame[c].astype(object).to_numpy()
        elif c in BOOLEAN:keys[c]=frame[c].to_numpy(dtype=np.int8)
        else:keys[c]=frame[c].to_numpy()  # preserve integer precision; float keys never rounded/cast through strings
    return pd.DataFrame(keys,index=frame.index)


def leading_tokens(integer,digits):
    """Intern tuple identities; don't allocate a distinct Python tuple for every training row."""
    unique,inverse=np.unique(np.asarray(integer,dtype=np.int64),return_inverse=True);intern={};tokens=np.empty(len(unique),dtype=object)
    for j,value in enumerate(unique):
        number=int(value);text=str(abs(number));key=(int(np.sign(number)),len(text),int(text[:digits]))
        tokens[j]=intern.setdefault(key,key)
    return tokens[inverse]


def multiscale_keys(frame):
    validate_frame(frame);legacy=make_keys(frame);keys={}
    for c in SOURCE_COLUMNS:
        keys[f'{c}__coarse']=np.floor(frame[c].to_numpy(dtype=np.float64)/10).astype(np.int64)
        integer=legacy[f'{c}__integer'].to_numpy()
        keys[f'{c}__leading1']=leading_tokens(integer,1)
        keys[f'{c}__leading2']=leading_tokens(integer,2)
    return pd.DataFrame(keys,index=frame.index)[MULTI_KEYS]


class Mapping:
    def fit(self,keys,y):
        y=validate_y(y,len(keys));self.prior=float(y.mean());self.columns=keys.columns.tolist();self.n=len(y);self.tables={};self.build_seconds={}
        for name in self.columns:
            tick=time.perf_counter()
            t=pd.DataFrame({'key':keys[name].to_numpy(),'target':y}).groupby('key',sort=False).target.agg(['count','sum'])
            t['rate']=(t['sum']+20*self.prior)/(t['count']+20)
            self.tables[name]=t;self.build_seconds[name]=time.perf_counter()-tick
        return self
    def transform(self,keys):
        if keys.columns.tolist()!=self.columns:raise ValueError('Mapping key schema mismatch')
        out=np.empty((len(keys),len(self.columns)),dtype=np.float64)
        for j,name in enumerate(self.columns):out[:,j]=keys[name].map(self.tables[name].rate).fillna(self.prior).to_numpy(dtype=np.float64)
        if not np.isfinite(out).all() or not ((out>=0)&(out<=1)).all():raise ValueError('Invalid encoded probabilities')
        return out


def mapping_diagnostics(mapping,keys,cf,valid,features,kind):
    rows=[]
    for j,(name,feature) in enumerate(zip(mapping.columns if hasattr(mapping,'columns') else KEY_NAMES,features)):
        table=mapping.tables[name];counts=table['count'].to_numpy();support=keys[name].map(table['count']).fillna(0).to_numpy()
        a,b=cf[:,j],valid[:,j]
        row=dict(feature=feature,kind=kind,unique_keys=len(table),training_rows=mapping.n,validation_rows=len(keys),
            support_min=int(counts.min()),support_p25=float(np.quantile(counts,.25)),support_median=float(np.median(counts)),support_p75=float(np.quantile(counts,.75)),support_p95=float(np.quantile(counts,.95)),support_max=int(counts.max()),
            validation_unseen_ratio=float((support==0).mean()),validation_prior_fallback_frequency=float((support==0).mean()),
            validation_fraction_exact_prior=float((b==mapping.prior).mean()),training_prior=mapping.prior,
            cf_te_mean=float(a.mean()),cf_te_variance=float(a.var()),cf_te_std=float(a.std()),cf_te_p10=float(np.quantile(a,.1)),cf_te_p50=float(np.median(a)),cf_te_p90=float(np.quantile(a,.9)),
            valid_te_mean=float(b.mean()),valid_te_variance=float(b.var()),valid_te_std=float(b.std()),valid_te_p10=float(np.quantile(b,.1)),valid_te_p50=float(np.median(b)),valid_te_p90=float(np.quantile(b,.9)),
            mapping_memory_bytes=int(table.memory_usage(index=True,deep=True).sum()),mapping_build_seconds=getattr(mapping,'build_seconds',{}).get(name),smoothing=20)
        for label,mask in [('1',counts==1),('2_4',(counts>=2)&(counts<=4)),('5_19',(counts>=5)&(counts<=19)),('ge20',counts>=20)]:
            row[f'key_fraction_support_{label}']=float(mask.mean());row[f'train_row_fraction_support_{label}']=float(counts[mask].sum()/mapping.n)
        rows.append(row)
    return rows


class EncoderBundle:
    """Full permitted-training maps for inference only; CF training construction is separate."""
    def __init__(self,variant,legacy,pv=None,multi=None,schema=None):self.variant=variant;self.legacy=legacy;self.pv=pv;self.multi=multi;self.schema=schema
    def transform(self,raw):
        validate_frame(raw);a,_=self.legacy.transform(make_keys(raw));parts=[raw,pd.DataFrame(a,index=raw.index,columns=FEATURE_NAMES)]
        if self.pv is not None:parts.append(pd.DataFrame(self.pv.transform(exact_keys(raw)),index=raw.index,columns=PV_FEATURES))
        if self.multi is not None:parts.append(pd.DataFrame(self.multi.transform(multiscale_keys(raw)),index=raw.index,columns=MULTI_FEATURES))
        result=pd.concat(parts,axis=1);assert result.columns.tolist()==FEATURES[self.variant]
        return native_frame(result,self.schema) if self.schema else result


def prepare(training,training_y,validation,ti,vi,variant,check=None,folds=None,reference_indices=None):
    """Canonicalize to frozen reference order (saved I/T order), then restore caller row order.

    A1 encoder split731 depends on the saved unsorted inner order. Sorting that order
    before stratification changes legacy features. The optional reference is label-free;
    callers may permute rows while retaining identical frozen fold membership.
    """
    if variant not in FEATURES:raise ValueError('Unknown representation')
    validate_frame(training);validate_frame(validation)
    ti,vi=np.asarray(ti),np.asarray(vi)
    if len(ti)!=len(training) or len(vi)!=len(validation) or len(np.unique(ti))!=len(ti) or len(np.unique(vi))!=len(vi) or np.intersect1d(ti,vi).size:raise ValueError('Invalid/overlapping row populations')
    reference=np.sort(ti) if reference_indices is None else np.asarray(reference_indices)
    if len(reference)!=len(ti) or not np.array_equal(np.sort(reference),np.sort(ti)):raise ValueError('Reference must be exactly the training population')
    y=validate_y(training_y,len(training));order=pd.Index(ti).get_indexer(reference);inverse=np.argsort(order)
    identity=np.array_equal(order,np.arange(len(order)))
    train=training if identity else training.iloc[order];ys=y if identity else y[order];canonical_ti=ti[order]
    if folds is None:folds=list(StratifiedKFold(5,shuffle=True,random_state=731).split(np.zeros(len(ys)),ys))
    tick=time.perf_counter();a0,b0,_,proof,assigned=crossfit_encode(train,ys,validation,canonical_ti,vi,folds=folds,check=check)
    legacy=RiskMapping().fit(make_keys(train),ys)
    verify_b0,_=legacy.transform(make_keys(validation));np.testing.assert_array_equal(b0,verify_b0)
    a_parts=[a0];b_parts=[b0];diag=mapping_diagnostics(legacy,make_keys(validation),a0,b0,FEATURE_NAMES,'legacy_digit')
    fulls={};new_proofs=[];key_build={}
    for kind,build,features in ([('exact_value',exact_keys,PV_FEATURES)] if variant=='C1' else [('exact_value',exact_keys,PV_FEATURES),('multiscale',multiscale_keys,MULTI_FEATURES)] if variant=='C2' else []):
        if check:check()
        start=time.perf_counter();kt,kv=build(train),build(validation);key_build[kind]=time.perf_counter()-start
        a=np.full((len(train),len(features)),np.nan,dtype=np.float64)
        for f,(fit,held) in enumerate(folds,1):
            if check:check()
            assert np.all(assigned[held]==f)
            mapping=Mapping().fit(kt.iloc[fit],ys[fit]);a[held]=mapping.transform(kt.iloc[held])
            new_proofs.append(dict(kind=kind,encoding_fold=f,training_index_sha256=index_hash(canonical_ti[fit]),held_index_sha256=index_hash(canonical_ti[held]),
                fit_rows=len(fit),held_rows=len(held),prior=mapping.prior,fit_positives=int(ys[fit].sum())))
        full=Mapping().fit(kt,ys);b=full.transform(kv);diag.extend(mapping_diagnostics(full,kv,a,b,features,kind));fulls[kind]=full
        assert np.isfinite(a).all();a_parts.append(a);b_parts.append(b)
        del kt,kv,mapping
    names=FEATURES[variant][24:]
    a=np.concatenate(a_parts,axis=1);b=np.concatenate(b_parts,axis=1)
    if not identity:a=a[inverse]
    del a_parts,b_parts,a0,b0,verify_b0
    tx=pd.concat([training,pd.DataFrame(a,index=training.index,columns=names)],axis=1)
    vx=pd.concat([validation,pd.DataFrame(b,index=validation.index,columns=names)],axis=1)
    schema=fit_schema(tx);tx,vx=native_frame(tx,schema),native_frame(vx,schema)
    encoder=EncoderBundle(variant,legacy,fulls.get('exact_value'),fulls.get('multiscale'),schema)
    info=dict(variant=variant,feature_count=len(tx.columns),feature_names=tx.columns.tolist(),training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi),
        canonical_training_index_sha256=index_hash(canonical_ti),legacy=proof,new_encoder_folds=new_proofs,encoder_seed=731,smoothing=20,
        self_label_excluded=True,validation_labels_available_to_encoder=False,parent_shrinkage=False,key_build_seconds=key_build,
        build_seconds=time.perf_counter()-tick,te_dtype='float64')
    assert tx.columns.tolist()==FEATURES[variant] and len(set(tx.columns))==len(tx.columns)
    return tx,vx,encoder,diag,info,assigned[inverse]
