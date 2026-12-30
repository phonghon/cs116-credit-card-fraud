"""E23 bounded CSV ingestion, lossless suffix cache, atomic checkpoint integrity."""
import json,os,hashlib,tempfile,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from src.common import ROOT,sha256
from scripts.catboost_process_tree_watchdog import safe_publish_json
from src.target_first_gpt import *

OUT=ROOT/'results/evaluations/experiment23_target_first_gpt2'

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,value):safe_publish_json(Path(p),value)

def atomic_csv(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.csv.tmp')
    frame.to_csv(tmp,index=False);os.replace(tmp,path)

def checkpoint_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.pt.tmp');torch.save(value,tmp);os.replace(tmp,path)
    save(path.with_suffix('.sha256.json'),dict(sha256=sha256(path)))

def checkpoint_load(path,identity=None):
    path=Path(path)
    if sha256(path)!=read(path.with_suffix('.sha256.json'))['sha256']:raise ValueError('Corrupted checkpoint hash')
    value=torch.load(path,map_location='cpu',weights_only=False)
    if identity is not None and value['identity']!=identity:raise ValueError('Mismatched checkpoint identity')
    return value

def prepare_cache():
    cache=OUT/'tokens';cache.mkdir(parents=True,exist_ok=True)
    if (cache/'complete.json').exists():
        complete=read(cache/'complete.json')
        for name,h in complete['files'].items():assert sha256(cache/name)==h,name
        return complete
    audits=[];maximum=256;source_counts={};samples=[]
    for dataset in ['train','test']:
        lengths=[];class_lengths={0:[],1:[]};numeric_lengths={c:[] for c in NUMERIC};count=0
        with pd.read_csv(ROOT/f'data/raw/{dataset}.csv',dtype=str,keep_default_na=False,chunksize=5000) as reader:
            for chunk in reader:
                expected=set(ORIGINAL)|{'id'}|({'is_fraud'} if dataset=='train' else set())
                if set(chunk)!=expected:raise ValueError('CSV schema mismatch')
                labels=pd.to_numeric(chunk.is_fraud).to_numpy() if dataset=='train' else None
                for j,values in enumerate(chunk[ORIGINAL].itertuples(index=False,name=None)):
                    row=dict(zip(ORIGINAL,values));fields=encode_fields(row);suffix=pack_fields(fields);n=len(suffix)+2
                    lengths.append(n);maximum=max(maximum,n);count+=1
                    for c in NUMERIC:numeric_lengths[c].append(len(row[c]))
                    if labels is not None:
                        if labels[j] not in [0.,1.]:raise ValueError('Nonbinary target')
                        class_lengths[int(labels[j])].append(n)
                    if len(samples)<3:
                        assert decode_suffix(suffix)==row;samples.append(dict(raw=row,canonical_suffix_tokens=suffix.tolist(),decoded=decode_suffix(suffix),length=n))
        source_counts[dataset]=count
        for target,ls in [('all',lengths)]+list(class_lengths.items()):
            if not ls:continue
            audits.append(dict(dataset=dataset,target=target,rows=len(ls),median=float(np.median(ls)),p95=float(np.quantile(ls,.95)),p99=float(np.quantile(ls,.99)),maximum=max(ls),minimum=min(ls)))
        print('E23 lexical audit',dataset,count,'max_tokens',max(lengths),flush=True)
    assert source_counts==dict(train=699960,test=299984)
    atomic_csv(pd.DataFrame(audits),OUT/'token_length_audit.csv');save(OUT/'serialization_examples.json',samples)
    serialization=dict(fields=ORIGINAL,numeric=NUMERIC,categorical=CATEGORICAL,boolean=BOOLEAN,raw_csv_lexemes=True,escape='UTF8 percent-escaping; reserved delimiters always escaped',field_format='FIELD_SEPARATOR, dedicated schema name token, NAME_VALUE_SEPARATOR, value bytes/MISSING',canonical_order=ORIGINAL,conditioning='BOS then one FRAUD/LEGIT token',loss='positions2 onward including EOS; BOS, label and PAD excluded',ranking='SUM logP(features+EOS|FRAUD)-SUM logP(features+EOS|LEGIT)',test_used='Label-free schema and capacity integrity audit only')
    tokenizer=dict(type='deterministic_schema_byte_fallback',fitted=False,scope='No learned vocabulary; same fixed byte registry in all I/T scopes',fallback_reason='No local verifiable GPT/BPE artifact or BPE package installed; no dependency installation',vocab_size=VOCAB_SIZE,special_tokens=SPECIAL,field_token_ids={c:FIELD_START+i for i,c in enumerate(ORIGINAL)},byte_offset=BYTE_START,byte_values=list(range(256)),context=maximum,no_truncation=True,merges=[],length_invariant_to_field_order=True,capacity_resolution='max(engineering target256, maximum lossless serialized row length); before AUC')
    save(OUT/'serialization_protocol.json',serialization);save(OUT/'tokenizer_protocol.json',tokenizer)
    n=699960;tokens=np.lib.format.open_memmap(cache/'tokens.npy',mode='w+',dtype=np.uint16,shape=(n,maximum-2));bounds=np.lib.format.open_memmap(cache/'bounds.npy',mode='w+',dtype=np.uint16,shape=(n,25));tokens[:]=PAD;ids=[];ys=[];start=0
    with pd.read_csv(ROOT/'data/raw/train.csv',dtype=str,keep_default_na=False,chunksize=5000) as reader:
        for frame in reader:
            for j,values in enumerate(frame[ORIGINAL].itertuples(index=False,name=None)):
                fields=encode_fields(dict(zip(ORIGINAL,values)));b=np.r_[0,np.cumsum([len(v) for v in fields])];suffix=pack_fields(fields)
                if len(suffix)+2>maximum:raise ValueError('Lossless capacity violated')
                tokens[start+j,:len(suffix)]=suffix;bounds[start+j]=b
            ids.extend(frame.id.astype(np.int64));ys.extend(pd.to_numeric(frame.is_fraud).astype(np.uint8));start+=len(frame)
            if start%100000==0:print('E23 token cache rows',start,flush=True)
    assert start==n;tokens.flush();bounds.flush();del tokens,bounds;np.save(cache/'ids.npy',np.asarray(ids,dtype=np.int64));np.save(cache/'y.npy',np.asarray(ys,dtype=np.uint8))
    names=['tokens.npy','bounds.npy','ids.npy','y.npy'];complete=dict(rows=n,raw_data_sha256=sha256(ROOT/'data/raw/train.csv'),tokenizer_sha256=sha256(OUT/'tokenizer_protocol.json'),serialization_sha256=sha256(OUT/'serialization_protocol.json'),files={name:sha256(cache/name) for name in names})
    save(cache/'complete.json',complete);return complete

def save_scope(folder,training_indices,role):
    from src.public_methods_math import index_hash
    folder.mkdir(parents=True,exist_ok=True);scope=dict(tokenizer=read(OUT/'tokenizer_protocol.json'),training_index_sha256=index_hash(training_indices),role=role,fitted_on_heldout=False,learned_tokenizer=False,static_tokenizer_sha256=sha256(OUT/'tokenizer_protocol.json'),serialization_sha256=sha256(OUT/'serialization_protocol.json'))
    save(folder/'tokenizer_scope.json',scope);return sha256(folder/'tokenizer_scope.json')
