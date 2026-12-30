"""E24: bounded structural audit, provenance gates, and domain-only validation."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='2'
import csv,hashlib,json,math,pickle,sqlite3,time,threading
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal,InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit,urlunsplit
import numpy as np
import pandas as pd
import psutil
from src.common import ROOT,sha256

OUT=ROOT/'results/evaluations/experiment24_original_data'
NUMERIC=['amount_usd','hours_since_last_txn','txn_count_last_24h','distance_from_home_km','card_age_months','customer_age','account_balance_usd','cvv_retry_count','velocity_score','time_of_day_hour','day_of_week','merchant_risk_score','prior_disputes']
CATEGORICAL=['merchant_category','card_type','auth_method','channel','device_type','is_foreign_transaction','is_new_merchant','used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']
FEATURES=NUMERIC+CATEGORICAL
COUNTS={'train':699960,'test':299984}
DOMAIN_PARAMS=dict(objective='binary',metric='auc',learning_rate=.05,num_leaves=7,max_depth=3,min_data_in_leaf=100,max_bin=63,lambda_l2=1.,feature_fraction=1.,bagging_fraction=1.,num_threads=2,device_type='cpu',deterministic=True,force_col_wise=True,verbosity=-1,seed=2401,data_random_seed=2401,feature_fraction_seed=2401,max_cat_to_onehot=32)

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def csv_save(path,rows,columns=None):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.csv.tmp')
    pd.DataFrame(rows,columns=columns).to_csv(tmp,index=False);os.replace(tmp,p)
def canonical_url(url):
    u=urlsplit(url);return urlunsplit((u.scheme.lower(),u.netloc.lower(),u.path.rstrip('/'),u.query,''))
def deduplicate_candidates(rows):
    found={}
    for row in rows:
        k=(canonical_url(row['url']),row.get('version'));found.setdefault(k,row)
    return list(found.values())
def provenance_eligible(record):
    return record.get('tier') in ('A','B') and record.get('exact_asset_confirmed',False) and record.get('version_known',False)
def permission_status(rules,license):
    return bool(rules.get('external_data_conditionally_permitted') and rules.get('source_copy_verified') and license.get('permitted') and license.get('version_known'))
def audit_decision(source,rules,license):
    if not provenance_eligible(source):return 'source_not_verified'
    if not permission_status(rules,license):return 'rules_or_license_blocked'
    if source.get('critical_leakage_unresolved',True):return 'leakage_risk_unresolved'
    if not source.get('mapping_verified') or not source.get('nonredundant_hypothesis'):return 'no_new_information'
    return 'verified_source_experiment_eligible'
def assert_development_seed(seed):
    if seed not in (42,2026):raise ValueError('Only development seeds42/2026; seed3407 forbidden')
def validate_mapping(source_schema,competition_schema,mapping):
    for source,target in mapping.items():
        if source not in source_schema or target not in competition_schema:raise ValueError('Missing schema field')
        if source_schema[source]!=competition_schema[target]:raise ValueError('Incompatible meaning/unit/type')
    return True
def numeric_key(value):
    if value=='':return None
    v=Decimal(value)
    if not v.is_finite():raise ValueError('Nonfinite raw numeric')
    return '0' if v==0 else format(v.normalize(),'f')
def feature_signature(row):
    # Explicit allowlist makes id and fraud target inaccessible to the match key.
    values=[numeric_key(row[c]) if c in NUMERIC else row[c] for c in FEATURES]
    raw=json.dumps(values,ensure_ascii=False,separators=(',',':')).encode('utf8')
    return hashlib.sha256(raw).digest(),raw
def domain_labels(n_train,n_test):
    return np.r_[np.zeros(n_train,dtype=np.uint8),np.ones(n_test,dtype=np.uint8)]
def domain_feature_matrix(rows,category_maps):
    # No target argument; reject unexpected feature columns rather than ignoring labels.
    if set(rows.columns)!=set(FEATURES):raise ValueError('Features only; id/target prohibited')
    out=np.empty((len(rows),len(FEATURES)),dtype=np.float64)
    for j,c in enumerate(NUMERIC):out[:,j]=pd.to_numeric(rows[c],errors='raise')
    for j,c in enumerate(CATEGORICAL,len(NUMERIC)):
        out[:,j]=[category_maps[c].get(str(v),np.nan) for v in rows[c]]
    return out
def validate_splits(split,n):
    seen=np.zeros(n,dtype=np.uint8)
    for f in (1,2,3):
        t,v,i,j=(np.asarray(split[f'{name}_{f}']) for name in ('outer_train','outer_valid','inner_train','inner_valid'))
        assert not np.intersect1d(t,v).size and not np.intersect1d(i,j).size
        assert np.isin(i,t).all() and np.isin(j,t).all()
        assert np.array_equal(np.sort(np.r_[i,j]),np.sort(t))
        assert np.array_equal(np.sort(np.r_[t,v]),np.arange(n));seen[v]+=1
    assert np.all(seen==1);return True
def validate_oof(frame,truth,split):
    assert len(frame)==len(truth) and frame.id.is_unique and np.array_equal(frame.id.to_numpy(),truth.id.to_numpy())
    assert np.array_equal(frame.y_true.to_numpy(),truth.is_fraud.to_numpy())
    expected=np.zeros(len(truth),dtype=np.uint8)
    for f in (1,2,3):expected[split[f'outer_valid_{f}']]=f
    assert np.array_equal(frame.fold.to_numpy(),expected)
    assert np.isfinite(frame.prediction.to_numpy()).all() and frame.prediction.between(0,1).all()
    return True
def fixed_blend(reference,candidate,name):
    from scipy.special import expit,logit
    w={'R24-A':.1,'R24-B':.25}[name]
    return expit((1-w)*logit(np.clip(reference,1e-6,1-1e-6))+w*logit(np.clip(candidate,1e-6,1-1e-6)))
def stratified_bootstrap_indices(fold,y,rng):
    return np.concatenate([rng.choice(ix,len(ix),replace=True) for f in np.unique(fold) for c in (0,1) if len(ix:=np.flatnonzero((fold==f)&(y==c)))])

@contextmanager
def singleton(path=OUT/'runner.lock'):
    import msvcrt
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0,2)
        if handle.tell()==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:raise RuntimeError('An E24 owner still holds the OS lock; do not start a second worker') from exc
        try:
            save(path.with_suffix('.owner.json'),dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started_unix=time.time()))
            yield
        finally:handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)

@contextmanager
def monitored(stage):
    stop=threading.Event();started=time.perf_counter();proc=psutil.Process();samples=[]
    def sample():
        while not stop.is_set():
            m=proc.memory_info();v=psutil.virtual_memory();samples.append(dict(timestamp=time.time(),rss=m.rss,available=v.available,private=getattr(m,'private',0),CPU_seconds=sum(proc.cpu_times()[:2])))
            stop.wait(1)
    thread=threading.Thread(target=sample,daemon=True);thread.start()
    try:yield
    finally:
        stop.set();thread.join(3)
        folder=OUT/'resources';folder.mkdir(exist_ok=True)
        save(folder/(stage+'.json'),dict(stage=stage,seconds=time.perf_counter()-started,peak_RSS=max(s['rss'] for s in samples),minimum_available_RAM=min(s['available'] for s in samples),peak_private=max(s['private'] for s in samples),CPU_seconds=samples[-1]['CPU_seconds']-samples[0]['CPU_seconds'],CPU_compute_threads=2,physical_RAM_floor=None,samples=samples))

def scan_competition(checkpoint_rows=25000):
    OUT.mkdir(parents=True,exist_ok=True);db=sqlite3.connect(OUT/'structural_audit.sqlite')
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA cache_size=-32768');db.execute('PRAGMA temp_store=FILE')
    db.execute('CREATE TABLE IF NOT EXISTS groups (hash BLOB PRIMARY KEY, signature BLOB NOT NULL, ntrain INT NOT NULL, ntest INT NOT NULL, positive INT NOT NULL) WITHOUT ROWID')
    db.execute('CREATE TABLE IF NOT EXISTS checkpoints (name TEXT PRIMARY KEY, payload BLOB)')
    found=db.execute("SELECT payload FROM checkpoints WHERE name='scan'").fetchone()
    state=pickle.loads(found[0]) if found else dict(done={'train':0,'test':0},lexical={d:{c:Counter() for c in FEATURES} for d in COUNTS},categories={c:{} for c in CATEGORICAL},input_sha256={d:sha256(ROOT/f'data/raw/{d}.csv') for d in COUNTS})
    assert state['input_sha256']=={d:sha256(ROOT/f'data/raw/{d}.csv') for d in COUNTS}
    matrix_path=OUT/'domain_features.npy'
    matrix=np.lib.format.open_memmap(matrix_path,mode='r+' if matrix_path.exists() else 'w+',dtype='float64',shape=(sum(COUNTS.values()),24))
    upsert='INSERT INTO groups VALUES (?,?,?,?,?) ON CONFLICT(hash) DO UPDATE SET ntrain=ntrain+excluded.ntrain,ntest=ntest+excluded.ntest,positive=positive+excluded.positive WHERE signature=excluded.signature'
    for domain,n in COUNTS.items():
        offset=0 if domain=='train' else COUNTS['train'];done=state['done'][domain]
        with (ROOT/f'data/raw/{domain}.csv').open(encoding='utf8',newline='') as stream:
            reader=csv.DictReader(stream);assert [c for c in reader.fieldnames if c not in ('id','is_fraud')]==FEATURES
            import itertools
            reader=itertools.islice(reader,done,None)
            while True:
                batch=list(itertools.islice(reader,checkpoint_rows))
                if not batch:break
                grouped={};features=np.empty((len(batch),24),dtype=np.float64)
                for k,row in enumerate(batch):
                    values=[]
                    for j,c in enumerate(FEATURES):
                        value=row[c];state['lexical'][domain][c][value]+=1
                        if c in NUMERIC:key=numeric_key(value);features[k,j]=float(value) if value else np.nan
                        else:
                            key=value;registry=state['categories'][c]
                            if value not in registry:registry[value]=len(registry)
                            features[k,j]=registry[value] if value else np.nan
                        values.append(key)
                    signature=json.dumps(values,ensure_ascii=False,separators=(',',':')).encode('utf8');key=hashlib.sha256(signature).digest()
                    positive=int(Decimal(row['is_fraud'])) if domain=='train' else 0
                    if domain=='train':assert Decimal(row['is_fraud']) in (0,1)
                    if key not in grouped:grouped[key]=[signature,0,0,0]
                    assert grouped[key][0]==signature
                    grouped[key][1 if domain=='train' else 2]+=1;grouped[key][3]+=positive
                matrix[offset+done:offset+done+len(batch)]=features;matrix.flush();done+=len(batch);state['done'][domain]=done
                with db:
                    cursor=db.executemany(upsert,[(h,*v) for h,v in grouped.items()]);assert cursor.rowcount==len(grouped),'Hash collision'
                    db.execute("INSERT OR REPLACE INTO checkpoints VALUES ('scan',?)",(pickle.dumps(state,protocol=5),))
                save(OUT/'scan_progress.json',dict(domain=domain,completed_rows=done,total_rows=n,checkpoint_rows=checkpoint_rows))
                print(f'E24 structural scan {domain}: {done}/{n}',flush=True)
        assert done==n
    del matrix
    duplicate=[]
    for domain,col in [('train','ntrain'),('test','ntest')]:
        unique,groups,rows,extra,maximum=db.execute(f'SELECT SUM({col}>0),SUM({col}>1),SUM(CASE WHEN {col}>1 THEN {col} ELSE 0 END),SUM(CASE WHEN {col}>1 THEN {col}-1 ELSE 0 END),MAX({col}) FROM groups').fetchone()
        duplicate.append(dict(scope='within_'+domain,unique_feature_vectors=unique,duplicate_groups=groups,rows_in_duplicate_groups=rows,extra_duplicate_rows=extra,max_group_size=maximum))
    overlap,rows=db.execute('SELECT COUNT(*),COALESCE(SUM(ntrain+ntest),0) FROM groups WHERE ntrain>0 AND ntest>0').fetchone()
    duplicate.append(dict(scope='train_test_overlap',unique_feature_vectors=overlap,duplicate_groups=overlap,rows_in_duplicate_groups=rows,extra_duplicate_rows=None,max_group_size=None))
    csv_save(OUT/'duplicate_analysis.csv',duplicate)
    conflicts=[dict(feature_sha256=bytes(h).hex(),training_rows=t,fraud_rows=p,legit_rows=t-p,fraud_rate=p/t,contradictory_labels=0<p<t) for h,t,p in db.execute('SELECT hash,ntrain,positive FROM groups WHERE ntrain>1')]
    csv_save(OUT/'label_conflicts.csv',conflicts,['feature_sha256','training_rows','fraud_rows','legit_rows','fraud_rate','contradictory_labels'])
    save(OUT/'duplicate_definition.json',dict(features=FEATURES,excluded=['id','is_fraud'],numeric_equality='Exact Decimal-normalized value, no float rounding',categorical_equality='Exact raw text; empty only missing',collision_verification='Full canonical row bytes compared on every SHA256 match',target_usage='Training duplicate diagnostics only; no supervised lookup features',overlap_groups=overlap))
    save(OUT/'category_storage_codes.json',state['categories']);db.close()
    summarize_distributions(state)
    return ['competition_schema.json','duplicate_analysis.csv','label_conflicts.csv','quantization_report.csv','train_test_shift.csv','domain_features.npy','category_storage_codes.json','duplicate_definition.json']

def summarize_distributions(state):
    from scipy.stats import wasserstein_distance
    quantization=[];shift=[];schema=[]
    for c in FEATURES:
        numeric=c in NUMERIC;counts={}
        for domain,n in COUNTS.items():
            raw=state['lexical'][domain][c];valid=Counter();precision=Counter();grid=Counter();scientific=0
            for value,count in raw.items():
                if not value:continue
                if numeric:
                    number=Decimal(value);key=numeric_key(value);valid[key]+=count
                    mantissa=value.lower().split('e')[0];precision[len(mantissa.split('.')[1]) if '.' in mantissa else 0]+=count
                    scientific+=count*('e' in value.lower())
                    for places in (0,1,2):grid[places]+=count*(number*10**places==(number*10**places).to_integral_value())
                else:valid[value]+=count
            counts[domain]=valid;nv=sum(valid.values());top=valid.most_common(10)
            if numeric:
                support=np.sort(np.array([float(v) for v in valid]));diff=np.diff(support)
                quantization.append(dict(domain=domain,feature=c,rows=n,missing=raw.get('',0),raw_unique=len(raw)-('' in raw),canonical_unique=len(valid),max_raw_decimal_places=max(precision,default=0),raw_precision_histogram=json.dumps(dict(sorted(precision.items()))),scientific_notation_rows=scientific,integer_fraction=grid[0]/nv,tenths_grid_fraction=grid[1]/nv,cents_grid_fraction=grid[2]/nv,top1_fraction=top[0][1]/nv,top10_fraction=sum(v for _,v in top)/nv,repeated_value_row_fraction=sum(v for v in valid.values() if v>1)/nv,minimum_positive_support_gap=float(diff[diff>0].min()) if (diff>0).any() else None,top_values=json.dumps(top)))
            schema.append(dict(domain=domain,column=c,kind='numeric' if numeric else 'categorical_or_boolean',rows=n,missing=raw.get('',0),distinct_values=len(valid)))
        train,test=counts['train'],counts['test'];nt,ns=sum(train.values()),sum(test.values())
        if numeric:
            tc,sc=Counter(),Counter()
            for k,v in train.items():tc[float(k)]+=v
            for k,v in test.items():sc[float(k)]+=v
            ta=np.array(sorted(tc));sa=np.array(sorted(sc))
            support=np.union1d(ta,sa);pt=np.array([tc[v] for v in support],dtype=float)/nt;ps=np.array([sc[v] for v in support],dtype=float)/ns
            ks=float(np.max(np.abs(np.cumsum(pt)-np.cumsum(ps))))
            cum=np.cumsum([tc[v] for v in ta])/nt;cut=ta[np.searchsorted(cum,np.linspace(0,1,11)[1:-1])];cut=np.unique(cut)
            ht=np.bincount(np.searchsorted(cut,support,side='right'),weights=pt,minlength=len(cut)+1);hs=np.bincount(np.searchsorted(cut,support,side='right'),weights=ps,minlength=len(cut)+1)
            wasser=float(wasserstein_distance(support,support,u_weights=pt,v_weights=ps));extra=dict(train_min=float(ta[0]),train_max=float(ta[-1]),test_min=float(sa[0]),test_max=float(sa[-1]),test_outside_train_range_fraction=float(sum(v for k,v in sc.items() if k<ta[0] or k>ta[-1])/ns),KS_statistic=ks,Wasserstein_distance=wasser,unseen_test_values=len(set(test)-set(train)))
        else:
            support=sorted(set(train)|set(test));ht=np.array([train[v]/nt for v in support]);hs=np.array([test[v]/ns for v in support]);extra=dict(KS_statistic=None,Wasserstein_distance=None,unseen_test_values=len(set(test)-set(train)),test_only_categories=json.dumps(sorted(set(test)-set(train))),train_only_categories=json.dumps(sorted(set(train)-set(test))))
        midpoint=(ht+hs)/2
        def kl(a,b):
            keep=a>0;return float(np.sum(a[keep]*np.log2(a[keep]/b[keep])))
        eps=1e-8;psi=float(np.sum((np.maximum(ht,eps)-np.maximum(hs,eps))*np.log(np.maximum(ht,eps)/np.maximum(hs,eps))))
        shift.append(dict(feature=c,kind='numeric' if numeric else 'categorical_or_boolean',train_missing_fraction=state['lexical']['train'][c].get('',0)/COUNTS['train'],test_missing_fraction=state['lexical']['test'][c].get('',0)/COUNTS['test'],Jensen_Shannon_bits=.5*kl(ht,midpoint)+.5*kl(hs,midpoint),PSI=psi,histogram='Train-derived decile bins' if numeric else 'Full categorical support',**extra))
    save(OUT/'competition_schema.json',dict(features=FEATURES,target='is_fraud',id='id',train_rows=COUNTS['train'],test_rows=COUNTS['test'],column_summary=schema,raw_missing_policy='Only empty strings, never coerce category None to missing'))
    csv_save(OUT/'quantization_report.csv',quantization);csv_save(OUT/'train_test_shift.csv',shift)

def adversarial_validation():
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.metrics import roc_auc_score
    x=np.load(OUT/'domain_features.npy',mmap_mode='r');domain=domain_labels(*COUNTS.values())
    ti,vi=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=2401).split(np.zeros(len(domain),dtype=np.uint8),domain))
    save(OUT/'domain_split.json',dict(seed=2401,training_rows=len(ti),validation_rows=len(vi),train_sha256=hashlib.sha256(ti.astype('<i8').tobytes()).hexdigest(),valid_sha256=hashlib.sha256(vi.astype('<i8').tobytes()).hexdigest(),fraud_labels_used=False))
    xt=np.array(x[ti]);xv=np.array(x[vi]);vocab={}
    for j,c in enumerate(CATEGORICAL,len(NUMERIC)):
        support=np.unique(xt[:,j][np.isfinite(xt[:,j])]);vocab[c]=support.tolist();xv[~np.isin(xv[:,j],support),j]=np.nan
    save(OUT/'domain_training_vocabulary.json',dict(fitted_on='Domain training indices only',storage_codes_not_model_fit=True,categories=vocab))
    dataset=lgb.Dataset(xt,label=domain[ti],feature_name=FEATURES,categorical_feature=list(range(len(NUMERIC),24)),free_raw_data=True)
    checkpoint=OUT/'domain_checkpoint.txt';old=None
    if checkpoint.exists():
        manifest=read(OUT/'domain_checkpoint.json')
        assert sha256(checkpoint)==manifest['sha256']
        assert manifest['parameters']==DOMAIN_PARAMS and manifest['domain_split_sha256']==sha256(OUT/'domain_split.json')
        old=lgb.Booster(model_file=str(checkpoint))
    completed=old.current_iteration() if old else 0;assert 0<=completed<=100
    def publish(model):
        tmp=checkpoint.with_suffix('.txt.tmp');model.save_model(str(tmp));os.replace(tmp,checkpoint)
        save(OUT/'domain_checkpoint.json',dict(sha256=sha256(checkpoint),iterations=model.current_iteration(),parameters=DOMAIN_PARAMS,domain_split_sha256=sha256(OUT/'domain_split.json')))
    def callback(env):
        if env.model.current_iteration()%20==0 or env.model.current_iteration()==100:
            publish(env.model);print('E24 domain trees',env.model.current_iteration(),'/100',flush=True)
    if completed<100:model=lgb.train(DOMAIN_PARAMS,dataset,num_boost_round=100-completed,init_model=old,callbacks=[callback],keep_training_booster=True)
    else:model=old
    publish(model);prediction=model.predict(xv,num_threads=2);assert np.isfinite(prediction).all()
    np.savez(OUT/'domain_validation_predictions.npz',row_index=vi,domain=domain[vi],prediction=prediction)
    csv_save(OUT/'domain_feature_importance.csv',[dict(feature=f,gain=float(g),splits=int(s)) for f,g,s in zip(FEATURES,model.feature_importance('gain'),model.feature_importance('split'))])
    save(OUT/'adversarial_validation.json',dict(passed=True,domain_AUC=float(roc_auc_score(domain[vi],prediction)),training_rows=len(ti),validation_rows=len(vi),total_rows=len(domain),sampled=False,domain_labels={'0':'competition train features','1':'competition test features'},excluded=['id','is_fraud'],fraud_labels_used=False,parameters=DOMAIN_PARAMS,iterations=model.current_iteration(),validation_policy='Stratified80/20, seed2401; preprocessing vocabulary fitted only on domain training; no ES/tuning',limitations='A bounded marginal domain classifier cannot prove target/concept shift or identical joint distributions. No fraud-test labels exist here.',checkpoint_sha256=sha256(checkpoint)))
    return ['adversarial_validation.json','domain_validation_predictions.npz','domain_feature_importance.csv','domain_checkpoint.txt','domain_checkpoint.json','domain_split.json','domain_training_vocabulary.json']
