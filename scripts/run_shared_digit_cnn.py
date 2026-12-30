"""E22 controlled shared digit CNN: lexical cache, guarded CUDA, nested CV and saved reports."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[n]='2'
import sys,json,time,argparse,threading,traceback,random,tempfile,joblib,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,psutil,torch
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
from src.common import ROOT,sha256
from src.shared_digit_cnn import *
from src.public_methods_math import index_hash,verify_splits,logit
from src.self_generated_ensemble_sources import splits,split_path
from src.r21_frozen_inference import verify_e21
from src.shared_digit_resources import supervise_pilot,worker_watchdog,check_memory,POLICY
from scripts.run_classical_ml_benchmark import telemetry_records,atomic_csv,atomic_model
from scripts.catboost_process_tree_watchdog import safe_publish_json
OUT=ROOT/'results/evaluations/experiment22_shared_digit_cnn';P=OUT/'frozen_protocol.json';GIB=1024**3;BUDGET=86400
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,v):safe_publish_json(p,v)
def state(s,**kw):save(OUT/'run_state.json',dict(status=s,**kw))
def guard():
    check_memory()
    if torch.cuda.is_initialized():
        free,total=torch.cuda.mem_get_info()
        if max(torch.cuda.max_memory_reserved(),total-free)>4.5*GIB:raise MemoryError('VRAM4.5GiB hard guard')


def other_training_processes():
    """Observe project training workers; never terminate unrelated applications."""
    own={os.getpid()}|{p.pid for p in psutil.Process().parents()};found=[]
    for process in psutil.process_iter(['name','cmdline']):
        try:
            command=process.info['cmdline'] or [];text=' '.join(command).lower()
            if process.pid not in own and 'python' in (process.info['name'] or '').lower() and str(ROOT).lower() in text and ('--worker' in command or '--run' in command):found.append(dict(pid=process.pid,command=command))
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    return found
def publish_model(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);os.replace(tmp,path);save(path.with_suffix('.sha256.json'),dict(sha256=sha256(path)))
def verify():
    p=read(P);assert sha256(P)==read(OUT/'protocol_manifest.json')['sha256']
    assert all(metadata.version(k)==v for k,v in p['versions'].items()),'Dependency versions changed'
    amendment=read(OUT/'user_authorized_memory_amendment.json') if (OUT/'user_authorized_memory_amendment.json').exists() else None
    for n,h in p['sources'].items():
        if sha256(ROOT/n)!=h:
            assert amendment and amendment['protocol_sha256']==sha256(P)
            change=amendment['source_changes'][n];assert change['before']==h and change['after']==sha256(ROOT/n),n
            archived=ROOT/change['archive'];assert sha256(archived)==h,n
            if n=='scripts/run_shared_digit_cnn.py':
                import ast
                def funcs(path):return {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(path.read_text(encoding='utf8')).body if isinstance(x,ast.FunctionDef)}
                old,new=funcs(archived),funcs(ROOT/n)
                for name in amendment['unchanged_scientific_functions']:assert old[name]==new[name],name
    if amendment:
        for n,h in amendment['extra_sources'].items():assert sha256(ROOT/n)==h,n
    for n,h in p['inputs'].items():assert sha256(ROOT/n)==h,n
    assert sha256(OUT/'tokens/complete.json')==p['cache_sha256']
    for n,h in read(OUT/'tokens/complete.json')['files'].items():assert sha256(OUT/'tokens'/n)==h,n
    return p

def source_audit():
    records=[]
    for path in (ROOT/'references/public_s6e11').glob('*.ipynb'):
        nb=read(path)
        for i,c in enumerate(nb['cells']):
            text=''.join(c.get('source',[]))
            if 'queyrusi' in text.lower() or 'digit cnn' in text.lower():records.append(dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),cell=i,type=c['cell_type'],text=text))
    save(OUT/'public_source_cells.json',records)
    (OUT/'source_audit.md').write_text('''# Shared Digit CNN source audit
Local Alex Chilton and goodpjw2008 notebook JSON inspected, never executed. Relevant cells are archived in public_source_cells.json. Both import cached queyrusi prediction banks/weights rather than expose the original CNN training implementation. Original https://www.kaggle.com/code/queyrusi/fraud-a-shared-digit-cnn was inaccessible through web retrieval; searches did not expose training source.
Verified described components:13 numeric decimal strings, shared filters, DeepSets-style aggregation and categorical embeddings. Exact vocabulary, sign/decimal handling, column-identity dimension, convolution topology, optimizer/loss/schedule are unverified from original code. No claim of exact reproduction. Public cached OOF is reported as .94974; reported90/10 tree blend Public .95132. Part9.4 reports nested .951987->.952055 and Public .95235->.95224; these are external reported results, not locally reproduced and not comparable directly to our splits. Local loader cells consume external predictions; none imported here.
''',encoding='utf8')
    (OUT/'source_adaptation_specification.md').write_text('''# source_inspired_controlled_adaptation
Use user fallback architecture: char16 -> shared Conv32/k3/GELU -> shared Conv64/k3/GELU; zero invalid positions after both layers, masked mean character pooling. Concat learned16-dimensional field identity -> shared80->64 GELU projection -> masked mean13fields. Five train-only categorical embeddings8 each, six boolean0/1 missing->0. Head110->128 GELU dropout.2 ->64 GELU ->1 raw logit. Raw CSV lexemes, fixed vocabulary PAD/UNK/MISSING/digits/./-/+/e/E; capacity initially48, raise structurally before training only if audit requires. Missing numeric fields excluded from aggregation. No numeric scaling/TE or model margins. FP32; no AMP/scaler. One architecture only. AdamW .001/weight_decay.0001, unweighted BCEWithLogits, effective batch1024, cap16/patience3. Microbatch fallback1024/512/256, accumulation1/2/4 selected only by pretraining GPU probe. Learner seed=220000+split_seed*10+fold. Selection earliest maximal J AUC; outer fresh T model fixed selected epochs. 3h active worker budget; full-CV runtime feasibility from actual screen epoch; no repeat seeds/rescue tuning.
''',encoding='utf8')
    (OUT/'scientific_hypotheses.md').write_text('H1 digit patterns; H2 standalone fraud ranking; H3 complementary ranking errors; H4 fixed blends; H5 stability on42/2026. Incumbent R21-01 Public .95098, GB .95075, E20-R .95088 are user-reported on2026-11-18. No new Public score inferred. No E23 execution.',encoding='utf8')

def prepare_cache():
    cache=OUT/'tokens';cache.mkdir(exist_ok=True)
    if (cache/'complete.json').exists():
        m=read(cache/'complete.json')
        for n,h in m['files'].items():assert sha256(cache/n)==h
        return m
    audit=[];maxlen=48;categories=[set() for _ in CATEGORICAL]
    for name in ['train','test']:
        lengths={c:[] for c in NUMERIC};stats={c:dict(count=0,missing=0,sign=0,decimal=0,trailing_zero=0,leading_zero=0,scientific=0,nonfinite=0,integers=0,unique=set()) for c in NUMERIC}
        with pd.read_csv(ROOT/f'data/raw/{name}.csv',dtype=str,keep_default_na=False,chunksize=25000) as reader:
            for frame in reader:
                guard()
                for c in NUMERIC:
                    for value in frame[c]:
                        st=stats[c];st['count']+=1;st['missing']+=value=='';st['sign']+=value.startswith(('-','+'));st['decimal']+='.' in value;st['trailing_zero']+=('.' in value and value.endswith('0'));st['leading_zero']+=(len(value)>1 and value[0]=='0' and value[1].isdigit());st['scientific']+=('e' in value.lower());st['integers']+=value.lstrip('+-').isdigit();st['nonfinite']+=(value.lower() in ['nan','inf','-inf','infinity']);st['unique'].add(value);lengths[c].append(len(value));maxlen=max(maxlen,len(value))
                if name=='train':
                    for i,c in enumerate(CATEGORICAL):categories[i].update(frame[c].replace('',' ').tolist())
        for c in NUMERIC:
            st=stats[c];st['unique_strings']=len(st.pop('unique'));a=lengths[c];audit.append(dict(dataset=name,column=c,min_length=min(a),max_length=max(a),median_length=float(np.median(a)),p95_length=float(np.quantile(a,.95)),p99_length=float(np.quantile(a,.99)),**st));assert not st['nonfinite']
    atomic_csv(pd.DataFrame(audit),OUT/'raw_lexeme_audit.csv');save(OUT/'tokenizer_protocol.json',dict(vocabulary=VOCAB,IDs=IDS,length=maxlen,raw_lexemes=True,no_truncation=True,unlabeled_test_used='Structural length/lexical integrity only',numeric_float32_conversion=False))
    maps=[{v:j for j,v in enumerate(sorted(s))} for s in categories];registry=[sorted(s) for s in categories];np.save(cache/'category_strings.npy',np.array([],np.uint8));save(cache/'category_registry.json',registry)
    n=699960;tokens=np.lib.format.open_memmap(cache/'tokens.npy',mode='w+',dtype=np.uint8,shape=(n,13,maxlen));cats=np.lib.format.open_memmap(cache/'categories.npy',mode='w+',dtype=np.int16,shape=(n,5));flags=np.lib.format.open_memmap(cache/'booleans.npy',mode='w+',dtype=np.uint8,shape=(n,6));ys=[];ids=[];start=0
    with pd.read_csv(ROOT/'data/raw/train.csv',dtype=str,keep_default_na=False,chunksize=10000) as reader:
        for frame in reader:
            guard();end=start+len(frame)
            for i,c in enumerate(NUMERIC):tokens[start:end,i]=np.stack([tokenize(v,maxlen) for v in frame[c]])
            for i,c in enumerate(CATEGORICAL):cats[start:end,i]=[maps[i][v or ' '] for v in frame[c]]
            for i,c in enumerate(BOOLEAN):
                assert set(frame[c].str.lower())<={'true','false','0','1',''};flags[start:end,i]=frame[c].str.lower().isin(['true','1']).to_numpy()
            target=pd.to_numeric(frame.is_fraud);assert set(target)<={0.,1.};ids.extend(frame.id.astype(np.int64));ys.extend(target.astype(np.uint8));start=end
    assert start==n;tokens.flush();cats.flush();flags.flush();del tokens,cats,flags;np.save(cache/'ids.npy',np.array(ids));np.save(cache/'y.npy',np.array(ys,np.uint8))
    names=['tokens.npy','categories.npy','category_registry.json','booleans.npy','ids.npy','y.npy'];m=dict(rows=n,source_sha256=sha256(ROOT/'data/raw/train.csv'),tokenizer_sha256=sha256(OUT/'tokenizer_protocol.json'),files={k:sha256(cache/k) for k in names});save(cache/'complete.json',m);return m

def preflight():
    OUT.mkdir(exist_ok=True);source_audit()
    if P.exists():verify();return True
    prepare_cache();schema=dict(original=ORIGINAL,numeric=NUMERIC,categorical=CATEGORICAL,boolean=BOOLEAN,forbidden_inputs=['id','target','TE','model predictions']);save(OUT/'feature_schema.json',schema);save(OUT/'model_config.json',CONFIG)
    s={str(seed):{k:index_hash(v) for k,v in splits(seed).items()} for seed in [42,2026]};save(OUT/'split_verification.json',dict(passed=True,hashes=s))
    import unittest
    with (OUT/'correctness_tests.txt').open('w') as stream:result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_shared_digit_cnn'))
    save(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun));assert result.wasSuccessful()
    sourcefiles=['scripts/run_shared_digit_cnn.py','src/shared_digit_cnn.py','src/shared_digit_cnn_reporting.py','tests/test_shared_digit_cnn.py'];inputs=['data/raw/train.csv','data/raw/test.csv','configs/experiment10_digit_te_protocol.json']+[str(split_path(s).relative_to(ROOT)) for s in [42,2026]]
    p=dict(experiment=22,fidelity='source_inspired_controlled_adaptation',architecture=CONFIG,tokenizer=read(OUT/'tokenizer_protocol.json'),training=dict(lr=.001,weight_decay=.0001,epochs=16,patience=3,effective_batch=1024,AMP=False,loss='unweighted BCEWithLogits'),promotion_auc=.946,seeds=[42,2026],resources=dict(start_GiB=3,minimum_GiB=2,RSS_GiB=3,VRAM_GiB=4.5,seconds=BUDGET),ensembles={'R22-A':.1,'R22-B':.25,'R22-C':'fold midrank .75/.25 diagnostic only'},bootstrap=dict(replicates=1000,rng=220731,finalists='top2 by min seed delta; tie1e-4 prefer A then B then C'),versions={k:metadata.version(k) for k in ['torch','numpy','pandas','scikit-learn']},sources={n:sha256(ROOT/n) for n in sourcefiles},inputs={n:sha256(ROOT/n) for n in inputs},cache_sha256=sha256(OUT/'tokens/complete.json'))
    save(P,p);save(OUT/'protocol_manifest.json',dict(sha256=sha256(P)));save(OUT/'fit_ledger.json',[]);state('code_ready_training_pending',code_complete=True);return True

def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(s):random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
def load_data():
    c=OUT/'tokens';return np.load(c/'tokens.npy',mmap_mode='r'),np.load(c/'categories.npy',mmap_mode='r'),np.load(c/'booleans.npy',mmap_mode='r'),np.load(c/'y.npy'),np.load(c/'ids.npy')
def maps_for(cats,ti):
    # Global cache codes are lossless raw-string indices, not a fitted model vocabulary.
    mappings=[];local=np.zeros(cats.shape,np.int64);sizes=[]
    for c in range(5):
        observed=np.unique(cats[ti,c]);registry=read(OUT/'tokens/category_registry.json')[c];missing=registry.index(' ') if ' ' in registry else None;mapping={int(v):j+2 for j,v in enumerate(observed) if v!=missing};local[:,c]=[1 if v==missing else mapping.get(int(v),0) for v in cats[:,c]];mappings.append(mapping);sizes.append(max([1]+list(mapping.values()))+1)
    return local,sizes,mappings
def predictions(model,tokens,cats,flags,indices,check):
    model.eval();parts=[];micro=read(OUT/'gpu_probe.json')['microbatch']
    with torch.no_grad():
        for start in range(0,len(indices),micro):check();parts.append(model(*tensor_batch(tokens,cats,flags,indices[start:start+micro],'cuda')).cpu().numpy())
    return np.concatenate(parts)

def training_worker(job,folder,check):
    p=verify();torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(job['learner']);random.seed(job['learner']);np.random.seed(job['learner']);tokens,cats,flags,y,ids=load_data();s=splits(job['seed']);phase=job['phase'];ti,vi=allowed_populations(s,phase,job['fold']);local,sizes,mapping=maps_for(cats,ti);model=SharedDigitCNN(sizes).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);micro=read(OUT/'gpu_probe.json')['microbatch'];history=[];best=-1;best_epoch=0;cp=OUT/'checkpoints'/job['stage'];cp.mkdir(parents=True,exist_ok=True);identity=dict(protocol=sha256(P),cache=read(P)['cache_sha256'],training=index_hash(ti),validation=index_hash(vi),learner=job['learner'],phase=phase)
    latest=cp/'latest.pt';start_epoch=0;cap=16 if phase=='inner' else job['epochs'];stale=0
    if latest.exists():
        assert sha256(latest)==read(latest.with_suffix('.sha256.json'))['sha256']
        old=torch.load(latest,map_location='cpu',weights_only=False);assert old['identity']==identity;model.load_state_dict(old['model']);opt.load_state_dict(old['optimizer']);restore_rng(old['rng']);history=old['history'];start_epoch=old['epoch'];best=old['best'];best_epoch=old['best_epoch'];stale=old['stale']
    for epoch in range(start_epoch,cap if phase!='inner' or stale<3 else start_epoch):
        check();model.train();order=np.random.default_rng(job['learner']+epoch).permutation(ti);started=time.perf_counter();loss_sum=0.
        for pos in range(0,len(order),1024):
            check();batch=order[pos:pos+1024];opt.zero_grad(set_to_none=True)
            for m in range(0,len(batch),micro):
                ix=batch[m:m+micro];z=model(*tensor_batch(tokens,local,flags,ix,'cuda'));loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.as_tensor(y[ix],dtype=torch.float32,device=z.device),reduction='sum');assert torch.isfinite(loss),'Nonfinite loss';(loss/len(batch)).backward();loss_sum+=float(loss.detach())
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),'Nonfinite gradient'
            opt.step()
        torch.cuda.synchronize();train_seconds=time.perf_counter()-started;record=dict(epoch=epoch+1,train_loss=loss_sum/len(ti),train_seconds=train_seconds,throughput=len(ti)/train_seconds)
        if phase=='inner':
            tick=time.perf_counter();z=predictions(model,tokens,local,flags,vi,check);prob=expit(z);auc=float(roc_auc_score(y[vi],prob));record.update(validation_seconds=time.perf_counter()-tick,roc_auc=auc,AP=float(average_precision_score(y[vi],prob)),validation_loss=float(np.mean(np.logaddexp(0,z)-y[vi]*z)))
            if auc>best:best=auc;best_epoch=epoch+1;stale=0;publish_model(cp/'best.pt',dict(model=model.state_dict(),mapping=mapping,sizes=sizes,identity=identity));np.save(cp/'best_logits.npy',z)
            else:stale+=1
        history.append(record);publish_model(latest,dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,best=best,best_epoch=best_epoch,stale=stale,history=history,rng=rng_state(),identity=identity,AMP=False));atomic_csv(pd.DataFrame(history),cp/'history.csv');print(job['stage'],record,flush=True)
        if phase=='inner' and stale>=3:break
    if phase=='inner':
        best_model=torch.load(cp/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(best_model['model']);z=np.load(cp/'best_logits.npy');q=predictions(model,tokens,local,flags,vi[:1000],check);parity=float(np.max(np.abs(q-z[:1000])));assert parity<=1e-6
    else:
        z=predictions(model,tokens,local,flags,vi,check);publish_model(cp/'best.pt',dict(model=model.state_dict(),mapping=mapping,sizes=sizes,identity=identity));clone=SharedDigitCNN(sizes).cuda();clone.load_state_dict(torch.load(cp/'best.pt',map_location='cpu',weights_only=False)['model']);q=predictions(clone,tokens,local,flags,vi[:1000],check);parity=float(np.max(np.abs(q-z[:1000])));assert parity<=1e-6
    assert np.isfinite(z).all(),'Nonfinite predictions'
    # Descriptive diagnostics after epoch selection; never feed them to the gate/optimizer.
    diagnostics={}
    if phase=='inner':
        tz=predictions(model,tokens,local,flags,ti,check)
        for name,idx,scores in [('train',ti,tz),('validation',vi,z)]:
            diagnostics[name]=dict(auc=float(roc_auc_score(y[idx],scores)),AP=float(average_precision_score(y[idx],scores)),loss=float(np.mean(np.logaddexp(0,scores)-y[idx]*scores)),classes={str(target):dict(count=int((y[idx]==target).sum()),mean_logit=float(scores[y[idx]==target].mean()),std_logit=float(scores[y[idx]==target].std()),quantiles=np.quantile(scores[y[idx]==target],[0,.01,.5,.99,1]).tolist()) for target in [0,1]})
        save(folder/'score_distributions.json',diagnostics)
    np.save(folder/'logits.npy',z);np.save(folder/'indices.npy',vi);atomic_csv(pd.DataFrame(history),folder/'history.csv');save(folder/'metrics.json',dict(stage=job['stage'],phase=phase,seed=job['seed'],fold=job['fold'],train_rows=len(ti),valid_rows=len(vi),training_hash=index_hash(ti),validation_hash=index_hash(vi),auc=float(roc_auc_score(y[vi],expit(z))),AP=float(average_precision_score(y[vi],expit(z))),best_epoch=best_epoch if phase=='inner' else cap,cap_hit=phase=='inner' and stale<3,parity=parity,parameters=sum(v.numel() for v in model.parameters()),history=history,diagnostics=diagnostics,checkpoint=str((cp/'best.pt').relative_to(ROOT)),tokenizer_sha256=sha256(OUT/'tokenizer_protocol.json'),checkpoint_sha256=sha256(cp/'best.pt'),category_unknown_validation=float((local[vi]==0).mean()),outer_validation_labels_used_in_fit=False))

def probe_worker(job,folder,check):
    env=dict(cuda_available=torch.cuda.is_available(),torch=torch.__version__,CUDA=torch.version.cuda,host_available_bytes=psutil.virtual_memory().available)
    if not env['cuda_available']:save(OUT/'gpu_probe.json',dict(env,passed=False,reason='CUDA unavailable'));raise MemoryError('CUDA unavailable; no automatic CPU substitution')
    env.update(device=torch.cuda.get_device_name(),free_total=torch.cuda.mem_get_info());save(folder/'gpu_environment.json',env);tokens,cats,flags,y,ids=load_data();ti=splits(42)['inner_train_1'];local,sizes,_=maps_for(cats,ti);chosen=None;trials=[]
    for micro in [1024,512,256]:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();model=SharedDigitCNN(sizes).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);batch=ti[:micro];tick=time.perf_counter()
        try:
            check();torch.cuda.synchronize();forward_tick=time.perf_counter();z=model(*tensor_batch(tokens,local,flags,batch,'cuda'));loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.tensor(y[batch],dtype=torch.float32,device='cuda'));torch.cuda.synchronize();forward_seconds=time.perf_counter()-forward_tick;backward_tick=time.perf_counter();loss.backward();opt.step();torch.cuda.synchronize();backward_seconds=time.perf_counter()-backward_tick;check();assert torch.isfinite(loss);assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            path=folder/'probe.pt';publish_model(path,model.state_dict());clone=SharedDigitCNN(sizes).cuda();clone.load_state_dict(torch.load(path,weights_only=True));model.eval();clone.eval()
            with torch.no_grad():a=model(*tensor_batch(tokens,local,flags,batch[:16],'cuda'));b=clone(*tensor_batch(tokens,local,flags,batch[:16],'cuda'))
            error=float((a-b).abs().max());assert error<=1e-6;chosen=micro;trials.append(dict(microbatch=micro,seconds=time.perf_counter()-tick,forward_seconds=forward_seconds,backward_optimizer_seconds=backward_seconds,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),reload_error=error,checkpoint_bytes=path.stat().st_size,FP32=True,finite_gradients=True));break
        except torch.cuda.OutOfMemoryError:trials.append(dict(microbatch=micro,OOM=True));del model,opt;torch.cuda.empty_cache()
    save(OUT/'gpu_probe.json',dict(env,passed=chosen is not None,microbatch=chosen,effective_batch=1024,accumulation=None if chosen is None else 1024//chosen,trials=trials,AMP=False));assert chosen is not None

def worker(path):
    job=read(path);folder=Path(job['folder']);verify();job['worker_started_unix']=time.time();stop=threading.Event();monitor=threading.Thread(target=worker_watchdog,args=(job,folder,stop),daemon=True);monitor.start()
    def check():
        if not monitor.is_alive():raise RuntimeError('Watchdog stopped')
        guard()
    try:
        if job['kind']=='probe':probe_worker(job,folder,check)
        else:training_worker(job,folder,check)
        names=[p for p in folder.iterdir() if p.suffix in ['.npy','.csv','.pt'] or p.name in ['metrics.json','score_distributions.json','gpu_environment.json']];save(folder/'complete.json',dict(job_sha256=sha256(path),protocol_sha256=sha256(P),files={p.name:sha256(p) for p in names},gpu_probe_sha256=sha256(OUT/'gpu_probe.json') if job['kind']=='probe' else None))
    except BaseException as e:save(folder/'error.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
    finally:stop.set();monitor.join(5)

def execute(stage,**kw):
    verify();ledger=read(OUT/'fit_ledger.json')
    for row in ledger:
        folder=ROOT/row['folder']
        if row['status']=='started':
            if (folder/'complete.json').exists():
                m=read(folder/'complete.json');assert m['protocol_sha256']==sha256(P) and m['job_sha256']==sha256(folder/'job.json')
                for n,h in m['files'].items():assert sha256(folder/n)==h
                row.update(status='complete',checkpoint_sha256=sha256(folder/'complete.json'))
            else:row['status']='interrupted'
            if 'seconds' not in row:row['seconds']=read(folder/'supervisor_result.json')['wall_seconds'] if (folder/'supervisor_result.json').exists() else max([v['elapsed_seconds'] for v in telemetry_records(folder/'supervisor_resources.jsonl')],default=BUDGET)+7
    save(OUT/'fit_ledger.json',ledger);done=[r for r in ledger if r['stage']==stage and r['status']=='complete']
    if done:
        folder=ROOT/done[0]['folder'];m=read(folder/'complete.json');assert sha256(folder/'complete.json')==done[0]['checkpoint_sha256']
        assert m['protocol_sha256']==sha256(P) and m['job_sha256']==sha256(folder/'job.json')
        for n,h in m['files'].items():assert sha256(folder/n)==h
        if kw['kind']=='probe' and m.get('gpu_probe_sha256'):assert sha256(OUT/'gpu_probe.json')==m['gpu_probe_sha256']
        if kw['kind']=='train':v=read(folder/'metrics.json');assert sha256(ROOT/v['checkpoint'])==v['checkpoint_sha256']
        return folder
    remaining=BUDGET-sum(r.get('seconds',0) for r in ledger)
    other=other_training_processes();save(OUT/'last_resource_preflight.json',dict(unix=time.time(),available_bytes=psutil.virtual_memory().available,other_training_processes=other,active_seconds_remaining=remaining))
    if other:state('code_ready_training_pending',code_complete=True,blocker='Another project training process is active',processes=other);return None
    check_memory()
    if remaining<=0:state('code_ready_training_pending',code_complete=True,blocker='User-approved24h worker budget exhausted',pending_stage=stage);return None
    folder=OUT/'fits'/f'{stage}_attempt{sum(r["stage"]==stage for r in ledger)+1}';folder.mkdir(parents=True);job=dict(kw,stage=stage,folder=str(folder),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining);save(folder/'job.json',job);ledger.append(dict(stage=stage,status='started',folder=str(folder.relative_to(ROOT)),kind=kw['kind']));save(OUT/'fit_ledger.json',ledger);state('running',active_stage=stage,resource_policy=POLICY)
    result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining);ledger[-1]['seconds']=result['wall_seconds']
    if result['reason'] or result['exit_code']:
        ledger[-1].update(status='interrupted',result=result);save(OUT/'fit_ledger.json',ledger);atomic_csv(pd.DataFrame(ledger),OUT/'fit_ledger.csv')
        detail=read(folder/'error.json') if (folder/'error.json').exists() else result
        resource_failure=bool(result['reason']) or any(v in str(detail) for v in ['MemoryError','OutOfMemoryError','CUDA unavailable'])
        state('code_ready_training_pending' if resource_failure else 'error_correctness',code_complete=True,blocker=detail);return None
    ledger[-1].update(status='complete',checkpoint_sha256=sha256(folder/'complete.json'));save(OUT/'fit_ledger.json',ledger);atomic_csv(pd.DataFrame(ledger),OUT/'fit_ledger.csv');return folder

def run():
    if execute('GPU_probe',kind='probe') is None:return
    screen=execute('seed42_fold1_inner',kind='train',seed=42,fold=1,phase='inner',learner=220421)
    if screen is None:return
    m=read(screen/'metrics.json');atomic_csv(pd.DataFrame([{k:v for k,v in m.items() if k!='history'}]),OUT/'screening_results.csv');atomic_csv(pd.DataFrame(m['history']),OUT/'epoch_history.csv')
    epoch_seconds=float(np.mean([r['train_seconds'] for r in m['history']]));estimate=epoch_seconds*16*12*1.25;promote=m['auc']>=.946 and np.std(np.load(screen/'logits.npy'))>1e-8
    save(OUT/'screening_decision.json',dict(promote=bool(promote),threshold=.946,observed_auc=m['auc'],projected_full_work_seconds=estimate,measured_first_epoch=m['history'][0],matched_inner_reference='Not used: outer OOF not valid on J; no alternate promotion',epochs_not_extended=True))
    if not promote:state('screening_not_promising',screening_complete=True,full_cv_executed=False);return
    if estimate>BUDGET:state('cnn_screening_candidate',full_cv_complete=False,blocker='Projected full workload exceeds3h frozen budget',estimate_seconds=estimate);return
    records=[]
    for seed in [42,2026]:
        logits=np.full(699960,np.nan);foldids=np.zeros(699960,np.uint8)
        for fold in [1,2,3]:
            learner=220000+seed*10+fold;inner=execute(f'seed{seed}_fold{fold}_inner',kind='train',seed=seed,fold=fold,phase='inner',learner=learner)
            if inner is None:return
            best=read(inner/'metrics.json')['best_epoch'];outer=execute(f'seed{seed}_fold{fold}_outer',kind='train',seed=seed,fold=fold,phase='outer',epochs=best,learner=learner)
            if outer is None:return
            indices=np.load(outer/'indices.npy');assign_oof(logits,foldids,indices,np.load(outer/'logits.npy'),fold);records.append(read(outer/'metrics.json'))
        finalize_oof(logits,foldids);ids=np.load(OUT/'tokens/ids.npy');y=np.load(OUT/'tokens/y.npy');atomic_csv(pd.DataFrame(dict(id=ids,y_true=y,fold=foldids,logit=logits,prediction=expit(logits),protocol_sha256=sha256(P),model_config_sha256=sha256(OUT/'model_config.json'),tokenizer_sha256=sha256(OUT/'tokenizer_protocol.json'),raw_data_sha256=sha256(ROOT/'data/raw/train.csv'))),OUT/f'oof_CNN_seed{seed}.csv')
    atomic_csv(pd.DataFrame([{k:v for k,v in m.items() if k!='history'} for m in records]),OUT/'fold_results.csv');analyze()

def analyze():
    from src.xgboost_digit_te import correlation,pair_disagreements
    from src.catboost_digit_te import weighted_rank_auc
    evidence=verify_e21();summaries=[];foldrows=[];div=[];pairs=[];banks={}
    for seed in [42,2026]:
        source=evidence['OOF_sources'][str(seed)];a=ROOT/source['audit'];e=ROOT/source['evaluate'];frame=pd.read_csv(OUT/f'oof_CNN_seed{seed}.csv');ids=np.load(a/'ids.npy');y=np.load(a/'target.npy');f=np.load(a/'fold.npy');np.testing.assert_array_equal(frame.id,ids);np.testing.assert_array_equal(frame.y_true,y);np.testing.assert_array_equal(frame.fold,f);cnn=frame.prediction.to_numpy();ref=np.load(e/'R21-01.npy');v={'CNN':cnn,'R21-01':ref,**frozen_blends(ref,cnn,f)}
        for column,expected in [('protocol_sha256',sha256(P)),('model_config_sha256',sha256(OUT/'model_config.json')),('tokenizer_sha256',sha256(OUT/'tokenizer_protocol.json')),('raw_data_sha256',sha256(ROOT/'data/raw/train.csv'))]:assert (frame[column]==expected).all(),column
        banks[seed]=(v,y,f)
        for name,p in v.items():
            scores=[];aps=[];deltas=[]
            for fold in [1,2,3]:
                mask=f==fold;auc=float(roc_auc_score(y[mask],p[mask]));ap=float(average_precision_score(y[mask],p[mask]));delta=auc-roc_auc_score(y[mask],ref[mask]);scores.append(auc);aps.append(ap);deltas.append(delta);foldrows.append(dict(seed=seed,fold=fold,arm=name,auc=auc,AP=ap,delta_vs_R21=delta))
            summaries.append(dict(seed=seed,arm=name,mean_auc=float(np.mean(scores)),mean_AP=float(np.mean(aps)),pooled_auc=float(roc_auc_score(y,p)),mean_delta=float(np.mean(deltas)),positive_folds=sum(d>0 for d in deltas),worst_delta=float(min(deltas))))
        for name,p in {'B3':np.load(a/'B3.npy'),'GB':np.load(a/'GB.npy'),'TAB':np.load(a/'TAB.npy'),'R21-01':ref}.items():
            if name in ['B3','GB']:
                scores=[roc_auc_score(y[f==fold],p[f==fold]) for fold in [1,2,3]];aps=[average_precision_score(y[f==fold],p[f==fold]) for fold in [1,2,3]];summaries.append(dict(seed=seed,arm=name,mean_auc=float(np.mean(scores)),mean_AP=float(np.mean(aps)),pooled_auc=float(roc_auc_score(y,p))))
            for fold in [0,1,2,3]:
                mask=np.ones(len(y),bool) if fold==0 else f==fold
                for target in ['all',0,1]:
                    m=mask if target=='all' else mask&(y==target);div.append(dict(seed=seed,reference=name,fold=fold,target=target,**correlation(p[m],cnn[m])))
            if name=='R21-01':
                for fold in [1,2,3]:pairs.append(dict(seed=seed,fold=fold,**pair_disagreements(ref,cnn,y,np.flatnonzero(f==fold),rng_seed=22731+seed*10+fold)))
    for n,rows in [('cv_summary',summaries),('ensemble_results',summaries),('paired_deltas',foldrows),('model_diversity',div),('ranking_disagreement',pairs)]:atomic_csv(pd.DataFrame(rows),OUT/(n+'.csv'))
    remaining=['R22-A','R22-B','R22-C'];selected=[]
    while remaining and len(selected)<2:
        minima={n:min(r['mean_delta'] for r in summaries if r['arm']==n) for n in remaining};best=max(minima.values());winner=next(n for n in remaining if best-minima[n]<.0001);selected.append(winner);remaining.remove(winner)
    save(OUT/'finalists.json',dict(finalists=selected,selected_before_bootstrap=True));intervals=[]
    for seed,(v,y,f) in banks.items():
        scopes=[]
        for fold in [1,2,3]:
            mask=f==fold;yy=y[mask];codes={}
            for name in ['R21-01']+selected:u,c=np.unique(v[name][mask],return_inverse=True);codes[name]=(c,len(u))
            scopes.append((np.flatnonzero(yy==1),np.flatnonzero(yy==0),codes))
        rng=np.random.default_rng(220731);cp=OUT/f'bootstrap{seed}.joblib';values={n:[] for n in selected}
        if cp.exists():old=joblib.load(cp);assert old['protocol']==sha256(P) and old['selected']==selected;values=old['values'];rng.bit_generator.state=old['rng']
        for rep in range(len(values[selected[0]]),1000):
            guard();aucs={n:[] for n in ['R21-01']+selected}
            for pos,neg,codes in scopes:
                pw=np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos));nw=np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg))
                for name,(c,size) in codes.items():aucs[name].append(weighted_rank_auc(c,pos,neg,pw,nw,size))
            for name in selected:values[name].append(float(np.mean(np.array(aucs[name])-aucs['R21-01'])))
            if (rep+1)%50==0:atomic_model(cp,dict(protocol=sha256(P),selected=selected,values=values,rng=rng.bit_generator.state))
        for name,d in values.items():intervals.append(dict(seed=seed,arm=name,replicates=1000,point_estimate=next(r['mean_delta'] for r in summaries if r['seed']==seed and r['arm']==name),ci_lower=float(np.quantile(d,.025)),ci_upper=float(np.quantile(d,.975)),crosses_zero=bool(np.quantile(d,.025)<=0<=np.quantile(d,.975)),positive_fraction=float((np.array(d)>0).mean()),selection_bias_corrected=False))
    atomic_csv(pd.DataFrame(intervals),OUT/'bootstrap_intervals.csv');strict=False;exploratory=False;gates={}
    inner_metrics=[read(ROOT/r['folder']/'metrics.json') for r in read(OUT/'fit_ledger.json') if r['kind']=='train' and r['status']=='complete' and r['stage'].endswith('_inner')]
    all_fits_valid=len(inner_metrics)==6 and all(not m['cap_hit'] and m['parity']<=1e-6 for m in inner_metrics)
    for name in ['R22-A','R22-B','R22-C']:
        deltas=[[r['delta_vs_R21'] for r in foldrows if r['arm']==name and r['seed']==seed] for seed in [42,2026]];gates[name]=scientific_gate(deltas,all_fits_valid);strict |= gates[name]['strict'];exploratory |= gates[name]['exploratory']
    save(OUT/'scientific_gates.json',dict(all_inner_fits_converged=all_fits_valid,cap_hit_policy='Conservative: cap-hit cannot pass scientific gates',candidates=gates))
    state('ensemble_candidate_found' if strict else 'exploratory_diversity_candidate' if exploratory else 'full_cv_no_material_gain' if all_fits_valid else 'cnn_full_cv_complete',full_cv_complete=True,convergence_inconclusive=not all_fits_valid,seed3407_used=False)

def report():
    from src.shared_digit_cnn_reporting import generate
    rows=read(OUT/'fit_ledger.json') if (OUT/'fit_ledger.json').exists() else [];resources=[]
    for r in rows:
        samples=telemetry_records(ROOT/r['folder']/'supervisor_resources.jsonl');resources.append(dict(stage=r['stage'],status=r['status'],seconds=r.get('seconds'),peak_RSS=max([s['rss_bytes'] for s in samples],default=None),min_available=min([s['available_ram_bytes'] for s in samples],default=None)))
    save(OUT/'resource_usage.json',dict(stages=resources,resource_policy=POLICY,user_authorized_override='user_authorized_memory_amendment.json',main_fit_attempts=sum(r['kind']=='train' for r in rows),active_seconds=sum(r.get('seconds',0) for r in rows)));save(OUT/'checkpoint_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in (OUT/'checkpoints').rglob('*') if p.is_file()});generate(OUT)

def _cli():
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for f in ['preflight','run','report','smoke-test']:g.add_argument('--'+f,action='store_true')
    g.add_argument('--worker',type=Path);a=parser.parse_args()
    if a.worker:worker(a.worker);return
    if a.report:report();return
    if a.smoke_test:
        import unittest;result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_shared_digit_cnn','tests.test_shared_digit_resources']));assert result.wasSuccessful();return
    try:
        if preflight() and a.run:run()
    except MemoryError as e:state('code_ready_training_pending',code_complete=True,blocker=repr(e))
    except BaseException as e:state('error_correctness',error=repr(e),traceback=traceback.format_exc());raise
    finally:report()
def main():
    if '--worker' in sys.argv:return _cli()
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT/'runner.lock').open('a+b') as lock:
        lock.seek(0,2)
        if not lock.tell():lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:return _cli()
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
if __name__=='__main__':main()
