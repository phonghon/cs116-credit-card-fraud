"""E23: lossless schema-byte GPT, matched full8 screening, guarded resumable nested CV."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[n]='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,time,math,random,argparse,threading,traceback,copy,gc,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,psutil,torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
from src.common import ROOT,sha256
from src.target_first_gpt import *
from src.target_first_io import OUT,read,save,atomic_csv,checkpoint_save,checkpoint_load,prepare_cache,save_scope
from src.target_first_resources import POLICY,supervise,worker_watchdog,memory_snapshot
from src.public_methods_math import index_hash
from src.self_generated_ensemble_sources import splits,split_path
from src.shared_digit_cnn import allowed_populations,assign_oof,finalize_oof

P=OUT/'frozen_protocol.json'
TRAINING=dict(lr=.0005,weight_decay=.01,betas=[.9,.999],epsilon=1e-8,max_epochs=8,patience=2,effective_batch=64,
    warmup_fraction=.02,schedule='linear warmup then cosine to0; configured total optimizer updates',loss='sum feature-token NLL / actual token count of logical group64',
    screening='T0/T1 exactly8epochs; patience2 diagnostic only, explicit user instruction',outer='fresh model; selected inner best epoch; schedule horizon equals refit budget',
    sampling='all allowed rows exactly once/epoch, original prevalence',checkpoint_every_updates=128,AMP='fp16 GradScaler if GPU probe passes; evaluation FP32 with float64 LL sums',gradient_clipping=None)

def state(status,**kwargs):save(OUT/'run_state.json',dict(status=status,**kwargs))
def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'])
    if s['cuda']:torch.cuda.set_rng_state_all(s['cuda'])

def verify():
    p=read(P);assert sha256(P)==read(OUT/'protocol_manifest.json')['sha256']
    for n,h in p['sources'].items():assert sha256(ROOT/n)==h,n
    for n,h in p['inputs'].items():assert sha256(ROOT/n)==h,n
    assert all(metadata.version(n)==v for n,v in p['versions'].items())
    c=read(OUT/'tokens/complete.json');assert sha256(OUT/'tokens/complete.json')==p['cache_sha256']
    for n,h in c['files'].items():assert sha256(OUT/'tokens'/n)==h,n
    return p

def tests():
    import unittest
    with (OUT/'correctness_tests.txt').open('w',encoding='utf8') as stream:r=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_target_first_gpt'))
    save(OUT/'test_results.json',dict(passed=r.wasSuccessful(),tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),scope='CPU synthetic/model/cache/scoring/operations; CUDA probe separate'))
    assert r.wasSuccessful();return r

def preflight():
    OUT.mkdir(parents=True,exist_ok=True)
    if P.exists():return verify()
    prepare_cache();model_config=dict(MODEL,context=read(OUT/'tokenizer_protocol.json')['context']);model=TargetFirstGPT(model_config)
    save(OUT/'model_config.json',dict(model_config,parameters=sum(p.numel() for p in model.parameters()),family='source_inspired_compact_target_first_gpt',pretrained_weights=False));save(OUT/'training_config.json',TRAINING)
    save(OUT/'split_verification.json',dict(passed=True,hashes={str(seed):{n:index_hash(v) for n,v in splits(seed).items()} for seed in [42,2026]},seed3407_used=False))
    tests()
    sources=['scripts/run_target_first_gpt2.py','src/target_first_gpt.py','src/target_first_io.py','src/target_first_resources.py','src/target_first_reporting.py','src/target_first_analysis.py','tests/test_target_first_gpt.py','src/common.py','src/per_value_hierarchical_te.py','src/public_methods_math.py','src/self_generated_ensemble_sources.py','src/r21_frozen_inference.py','src/shared_digit_cnn.py','src/shared_digit_resources.py','scripts/catboost_process_tree_watchdog.py','src/xgboost_digit_te.py','src/catboost_digit_te.py']
    inputs=['data/raw/train.csv','data/raw/test.csv','configs/experiment10_digit_te_protocol.json']+[str(split_path(seed).relative_to(ROOT)) for seed in [42,2026]]+[str((OUT/n).relative_to(ROOT)) for n in ['serialization_protocol.json','tokenizer_protocol.json','model_config.json','training_config.json','baseline_vs_improvement_specification.md','screening_user_clarification.json','source_fidelity_matrix.csv']]
    p=dict(experiment=23,source_fidelity='source_inspired_compact_target_first_gpt',model=read(OUT/'model_config.json'),training=TRAINING,
        selection=dict(metric='J ROC-AUC',tie_delta=.0003,tie_prefer='T0',promotion=.945,nondegenerate_std=1e-8),seeds=[42,2026],
        learner_seed='230000+10*splitseed+fold; identical T0/T1 model initialization and sampler seed',resource_policy=POLICY,
        ensembles={'R23-A':[.9,.1],'R23-B':[.75,.25]},rank='fold-local (midrank-.5)/n',bootstrap=dict(replicates=1000,RNG=230731,finalists=['R23-A','R23-B']),
        gates=dict(strict_delta_each_seed=.0005,strict_positive_folds_each_seed=2,strict_worst=-.001,exploratory='both seed gains positive; >=4/6positive folds; sum(deltas)-max(delta)>0; valid correctness/provenance',convergence='Flag cap rising, no automatic exclusion beyond specified gates'),
        sources={n:sha256(ROOT/n) for n in sources},inputs={n:sha256(ROOT/n) for n in inputs},versions={n:metadata.version(n) for n in ['torch','numpy','pandas','scikit-learn','scipy','psutil','joblib']},cache_sha256=sha256(OUT/'tokens/complete.json'))
    save(P,p);save(OUT/'protocol_manifest.json',dict(sha256=sha256(P),frozen_before_AUC=True))
    for name in sources:
        copy=OUT/'frozen_sources'/name;copy.parent.mkdir(parents=True,exist_ok=True);copy.write_bytes((ROOT/name).read_bytes())
    save(OUT/'fit_ledger.json',[]);state('code_ready_training_pending',code_complete=True);return p

def evaluate(model,cache,indices,config,micro,device,check):
    ll0,ll1=conditional_scores(model,cache,indices,config['context'],micro,device,check);scores=ll1-ll0;y=np.asarray(cache.y[indices]);counts=cache.token_counts(indices)
    true_ll=np.where(y==1,ll1,ll0);prior=None
    diagnostics={}
    for c in [0,1]:
        mask=y==c;z=scores[mask];diagnostics[str(c)]=dict(rows=int(mask.sum()),mean_NLL_sum=float(-true_ll[mask].mean()),NLL_per_token=float(-true_ll[mask].sum()/counts[mask].sum()),score_mean=float(z.mean()),score_std=float(z.std()),score_quantiles=np.quantile(z,[0,.01,.5,.99,1]).tolist())
    metrics=dict(auc=float(roc_auc_score(y,scores)),AP=float(average_precision_score(y,scores)),NLL_per_token=float(-true_ll.sum()/counts.sum()),positive_mean_NLL=diagnostics['1']['mean_NLL_sum'],negative_mean_NLL=diagnostics['0']['mean_NLL_sum'],score_std=float(scores.std()),unique_scores=int(np.unique(scores).size),classes=diagnostics)
    return metrics,ll0,ll1

def train_worker(job,folder,check,gpu_stats):
    p=verify();device=job.get('device','cuda');torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    learner=job['learner'];random.seed(learner);np.random.seed(learner);torch.manual_seed(learner)
    cache=TokenCache(OUT/'tokens');s=splits(job['seed']);ti,vi=allowed_populations(s,job['phase'],job['fold']);config={k:v for k,v in p['model'].items() if k in MODEL};cap=8 if job['phase']=='inner' else job['epochs'];screening=job.get('screening',False)
    cp=OUT/'checkpoints'/job['stage'];cp.mkdir(parents=True,exist_ok=True);scope_sha=save_scope(cp,ti,job['phase']);total_updates=math.ceil(len(ti)/64)*cap
    identity=dict(protocol=sha256(P),arm=job['arm'],learner=learner,training_hash=index_hash(ti),validation_hash=index_hash(vi),tokenizer_scope_sha256=scope_sha,model_config_sha256=sha256(OUT/'model_config.json'),cache=p['cache_sha256'],epochs=cap,screening=screening,scheduled_total_updates=total_updates)
    model=TargetFirstGPT(config).to(device);model.activation_checkpointing=job.get('activation_checkpointing',False);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    amp=device=='cuda' and job.get('AMP',True);scaler=torch.amp.GradScaler('cuda',enabled=amp);micro=job['microbatch'];epoch=cursor=completed=0;history=[];best=-1.;best_epoch=stale=0;train_sum=0.;token_sum=0;patience_first=None;epoch_elapsed=0.;latest=cp/'latest.pt';overflows=0;lr=.0005;last_norm=0.
    if latest.exists():
        old=checkpoint_load(latest,identity);model.load_state_dict(old['model']);opt.load_state_dict(old['optimizer']);scaler.load_state_dict(old['scaler']);restore_rng(old['rng'])
        epoch,cursor,completed=old['epoch'],old['cursor'],old['completed_optimizer_steps'];history=old['history'];best,best_epoch,stale=old['best'],old['best_epoch'],old['stale'];train_sum,token_sum=old['train_sum'],old['token_sum'];patience_first=old['patience_first'];epoch_elapsed=old['epoch_elapsed'];overflows=old['overflows'];lr=old['last_lr'];last_norm=old['last_gradient_norm']
    def publish_latest():
        checkpoint_save(latest,dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),scheduler=dict(completed_updates=completed,total_updates=total_updates,warmup_updates=math.ceil(.02*total_updates)),epoch=epoch,cursor=cursor,completed_optimizer_steps=completed,gradient_accumulation_boundary=0,best=best,best_epoch=best_epoch,stale=stale,history=history,train_sum=train_sum,token_sum=token_sum,patience_first=patience_first,epoch_elapsed=epoch_elapsed,overflows=overflows,last_lr=lr,last_gradient_norm=last_norm,rng=rng_state(),identity=identity,resource_stats=dict(gpu_stats),sampler=dict(seed=learner,epoch=epoch,cursor=cursor),versions=p['versions']))
    while epoch<cap:
        if job['phase']=='inner' and not screening and stale>=2:break
        check();model.train();order=np.random.default_rng(learner+epoch).permutation(ti);tick=time.perf_counter()
        for position in range(cursor,len(order),64):
            check();ix=order[position:position+64];group_tokens=int(cache.token_counts(ix).sum());orders=field_orders(cache.ids[ix],epoch,learner) if job['arm']=='T1' else None
            before=rng_state();retry=0
            while True:
                opt.zero_grad(set_to_none=True);batch_loss=0.;batch_tokens=0
                for offset in range(0,len(ix),micro):
                    sub=ix[offset:offset+micro];t=cache.batch(sub,cache.y[sub],config['context'],device,None if orders is None else orders[offset:offset+micro])
                    with torch.autocast(device_type='cuda' if device=='cuda' else 'cpu',dtype=torch.float16,enabled=amp):
                        loss,n=feature_loss_sum(model(t),t)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite feature NLL')
                    scaler.scale(loss/group_tokens).backward();batch_loss+=float(loss.detach());batch_tokens+=n
                assert batch_tokens==group_tokens
                scaler.unscale_(opt);grad_norm=torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None]).norm();finite=bool(torch.isfinite(grad_norm))
                if not finite:
                    if not amp:raise FloatingPointError('Nonfinite FP32 gradients')
                    scaler.step(opt);scaler.update();overflows+=1;retry+=1;restore_rng(before)
                    if retry>=8:raise FloatingPointError('Repeated AMP gradient overflow after8scale mitigations')
                    continue
                lr=learning_rate(completed+1,total_updates)
                for group in opt.param_groups:group['lr']=lr
                scaler.step(opt);scaler.update();break
            completed+=1;last_norm=float(grad_norm);cursor=position+len(ix);train_sum+=batch_loss;token_sum+=group_tokens
            if completed%128==0 or cursor==len(order):
                epoch_elapsed+=time.perf_counter()-tick;publish_latest();tick=time.perf_counter()
                print(job['stage'],'epoch',epoch+1,'rows',cursor,'/',len(order),'completed_updates',completed,flush=True)
        if device=='cuda':torch.cuda.synchronize()
        epoch_elapsed+=time.perf_counter()-tick
        record=dict(epoch=epoch+1,train_NLL=train_sum/token_sum,train_seconds=epoch_elapsed,tokens_per_second=token_sum/max(epoch_elapsed,1e-9),rows_per_second=len(ti)/max(epoch_elapsed,1e-9),positive_examples=int(cache.y[ti].sum()),positive_tokens=int(cache.token_counts(ti[np.asarray(cache.y[ti])==1]).sum()),negative_tokens=int(cache.token_counts(ti[np.asarray(cache.y[ti])==0]).sum()),optimizer_steps=completed,learning_rate=lr,gradient_norm=last_norm,AMP_overflows=overflows)
        if job['phase']=='inner':
            tick=time.perf_counter();validation,ll0,ll1=evaluate(model,cache,vi,config,micro,device,check);record.update(validation_seconds=time.perf_counter()-tick,**validation)
            if validation['auc']>best:
                best=validation['auc'];best_epoch=epoch+1;stale=0;checkpoint_save(cp/'best.pt',dict(model=model.state_dict(),identity=identity,prior=float(cache.y[ti].mean()),config=config));np.savez(cp/'best_likelihoods.npz',LL_legit=ll0,LL_fraud=ll1)
            else:stale+=1
            if stale>=2 and patience_first is None:patience_first=epoch+1
        history.append(record);epoch+=1;cursor=0;train_sum=0.;token_sum=0;epoch_elapsed=0.;publish_latest();atomic_csv(pd.DataFrame(history),cp/'history.csv');print(job['stage'],'EPOCH',record,flush=True)
    if job['phase']=='inner':
        saved=checkpoint_load(cp/'best.pt',identity);model.load_state_dict(saved['model']);ll=np.load(cp/'best_likelihoods.npz');ll0,ll1=ll['LL_legit'],ll['LL_fraud'];final_metrics=next({k:v for k,v in h.items() if k in ['auc','AP','NLL_per_token','positive_mean_NLL','negative_mean_NLL','score_std','unique_scores','classes']} for h in history if h['epoch']==best_epoch)
    else:
        best_epoch=cap;checkpoint_save(cp/'best.pt',dict(model=model.state_dict(),identity=identity,prior=float(cache.y[ti].mean()),config=config));final_metrics,ll0,ll1=evaluate(model,cache,vi,config,micro,device,check)
    probe=vi[:micro];saved_rng=rng_state();clone=TargetFirstGPT(config).to(device);clone.load_state_dict(checkpoint_load(cp/'best.pt',identity)['model']);clone.eval()
    q0,q1=conditional_scores(clone,cache,probe,config['context'],micro,device,check);parity=max(float(np.max(np.abs(q0-ll0[:len(probe)]))),float(np.max(np.abs(q1-ll1[:len(probe)]))));restore_rng(saved_rng)
    if parity>1e-4:raise AssertionError(f'Checkpoint feature-LL parity failed: {parity}')
    np.savez(folder/'likelihoods.npz',LL_legit=ll0,LL_fraud=ll1,LLR=ll1-ll0,indices=vi);atomic_csv(pd.DataFrame(history),folder/'history.csv')
    save(folder/'metrics.json',dict(**final_metrics,stage=job['stage'],arm=job['arm'],seed=job['seed'],fold=job['fold'],phase=job['phase'],best_epoch=best_epoch,completed_epochs=epoch,completed_optimizer_steps=completed,scheduled_total_optimizer_steps=total_updates,epoch_cap_reached=epoch==cap,convergence_inconclusive=job['phase']=='inner' and epoch==cap and stale<2,patience_first_trigger_epoch=patience_first,screening_full8=screening,training_rows=len(ti),validation_rows=len(vi),training_hash=index_hash(ti),validation_hash=index_hash(vi),learner=learner,tokenizer_scope_sha256=scope_sha,tokenizer_sha256=sha256(OUT/'tokenizer_protocol.json'),model_config_sha256=sha256(OUT/'model_config.json'),checkpoint=str((cp/'best.pt').relative_to(ROOT)),checkpoint_sha256=sha256(cp/'best.pt'),checkpoint_parity=parity,prior=float(cache.y[ti].mean()),posterior_probability='Uncalibrated diagnostic sigmoid(LLR+training log prior odds), never blended',parameters=sum(p.numel() for p in model.parameters()),history=history,GPU=dict(gpu_stats),device=device,microbatch=micro,AMP=amp,activation_checkpointing=model.activation_checkpointing,outer_validation_labels_used_in_fit=False))

def probe_worker(job,folder,check,gpu_stats):
    p=verify();cache=TokenCache(OUT/'tokens');ti=splits(42)['inner_train_1'];config={k:v for k,v in p['model'].items() if k in MODEL};device=job.get('device','cuda');micro=job['microbatch'];model=TargetFirstGPT(config).to(device);model.activation_checkpointing=job.get('activation_checkpointing',False)
    amp=device=='cuda' and job.get('AMP',True);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',enabled=amp)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    t=cache.batch(ti[:micro],cache.y[ti[:micro]],config['context'],device);started=time.perf_counter();check()
    with torch.autocast(device_type='cuda' if device=='cuda' else 'cpu',dtype=torch.float16,enabled=amp):loss,n=feature_loss_sum(model(t),t)
    if device=='cuda':torch.cuda.synchronize()
    forward=time.perf_counter()-started;tick=time.perf_counter();scaler.scale(loss/n).backward();scaler.unscale_(opt);norm=torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm()
    # Probe FP16 scaler overflow is handled by reducing scale, not changing the objective.
    retries=0
    while not torch.isfinite(norm):
        if not amp or retries>=8:raise FloatingPointError('GPU probe gradient overflow')
        scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.float16):loss,n=feature_loss_sum(model(t),t)
        scaler.scale(loss/n).backward();scaler.unscale_(opt);norm=torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm();retries+=1
    scaler.step(opt);scaler.update()
    if device=='cuda':torch.cuda.synchronize()
    backward=time.perf_counter()-tick;check();model.eval();checkpoint_save(folder/'probe.pt',dict(model=model.state_dict(),config=config));clone=TargetFirstGPT(config).to(device);clone.load_state_dict(checkpoint_load(folder/'probe.pt')['model']);clone.eval()
    with torch.no_grad():
        a0=feature_ll(model(t),t)[0];b0=feature_ll(clone(t),t)[0];parity=float((a0-b0).abs().max())
    saved_rng=rng_state();model.train();model.activation_checkpointing=False;normal=model(t).detach();restore_rng(saved_rng);model.activation_checkpointing=True;recomputed=model(t).detach();cp_error=float((normal-recomputed).abs().max());restore_rng(saved_rng)
    assert parity<=1e-4 and cp_error<=1e-4
    save(folder/'probe.json',dict(passed=True,device=device,microbatch=micro,effective_batch=64,accumulation=64//micro,AMP=amp,activation_checkpointing=job.get('activation_checkpointing',False),context=config['context'],parameters=sum(p.numel() for p in model.parameters()),forward_seconds=forward,backward_optimizer_seconds=backward,tokens=n,tokens_per_second=n/(forward+backward),checkpoint_parity=parity,activation_checkpoint_forward_parity=cp_error,gradient_norm=float(norm),scaler_scale=float(scaler.get_scale()),scaler_overflow_mitigations=retries,checkpoint_bytes=(folder/'probe.pt').stat().st_size,GPU=dict(gpu_stats),available_RAM_measurement=memory_snapshot()))

def worker(path):
    job=read(path);folder=Path(job['folder']);verify();job['worker_started_unix']=time.time();stop=threading.Event();gpu_stats={};monitor=threading.Thread(target=worker_watchdog,args=(job,folder,stop,gpu_stats),daemon=True);monitor.start();last_stats=0.
    def check():
        nonlocal last_stats
        if not monitor.is_alive():raise RuntimeError('Resource watchdog stopped')
        if torch.cuda.is_initialized():
            free,total=torch.cuda.mem_get_info();gpu_stats.update(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),device_used=total-free)
        if time.time()-last_stats>2:save(folder/'GPU_statistics.json',dict(gpu_stats));last_stats=time.time()
    try:
        if job['kind']=='probe':probe_worker(job,folder,check,gpu_stats)
        else:train_worker(job,folder,check,gpu_stats)
        check();names=[p for p in folder.iterdir() if p.name not in ['job.json','complete.json','worker_console.txt'] and p.suffix in ['.npz','.csv','.pt','.json']];save(folder/'complete.json',dict(protocol_sha256=sha256(P),job_sha256=sha256(path),files={p.name:sha256(p) for p in names}))
    except BaseException as exc:
        is_oom=isinstance(exc,torch.cuda.OutOfMemoryError) or 'CUDA out of memory' in str(exc)
        if torch.cuda.is_initialized():
            try:
                free,total=torch.cuda.mem_get_info();gpu_stats.update(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),device_used=total-free,free_bytes=free)
            except RuntimeError:pass
        save(folder/'error.json',dict(error=repr(exc),traceback=traceback.format_exc(),CUDA_OOM=is_oom,GPU=dict(gpu_stats),RAM=memory_snapshot(),mitigation='Next smaller microbatch, then activation checkpointing, then CPU' if is_oom else None));raise
    finally:stop.set();monitor.join(5)

def execute(stage,**kwargs):
    verify();ledger=read(OUT/'fit_ledger.json')
    for r in ledger:
        if r['status']=='started':
            folder=ROOT/r['folder'];r['status']='complete' if (folder/'complete.json').exists() else 'interrupted'
            if r['status']=='complete':r['complete_sha256']=sha256(folder/'complete.json')
            if (folder/'supervisor_result.json').exists():r['seconds']=read(folder/'supervisor_result.json')['wall_seconds']
    save(OUT/'fit_ledger.json',ledger)
    done=[r for r in ledger if r['stage']==stage and r['status']=='complete']
    if done:
        folder=ROOT/done[-1]['folder'];m=read(folder/'complete.json');assert sha256(folder/'complete.json')==done[-1]['complete_sha256'] and m['protocol_sha256']==sha256(P) and m['job_sha256']==sha256(folder/'job.json')
        for n,h in m['files'].items():assert sha256(folder/n)==h,n
        return folder
    operational=read(OUT/'operational_batch.json') if (OUT/'operational_batch.json').exists() else dict(device='cuda' if torch.cuda.is_available() else 'cpu',microbatch=16,AMP=torch.cuda.is_available(),activation_checkpointing=False)
    for mitigation_attempt in range(12):
        attempt=sum(r['stage']==stage for r in ledger)+1;folder=OUT/'fits'/f'{stage}_attempt{attempt}';folder.mkdir(parents=True)
        job=dict(kwargs,**operational,stage=stage,folder=str(folder),parent_pid=os.getpid(),parent_create_time=psutil.Process().create_time());save(folder/'job.json',job)
        ledger.append(dict(stage=stage,kind=kwargs['kind'],status='started',folder=str(folder.relative_to(ROOT)),operational=operational));save(OUT/'fit_ledger.json',ledger);state('running',active_stage=stage,operational_batch=operational,resource_policy=POLICY)
        result=supervise(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')]);ledger[-1]['seconds']=result['wall_seconds']
        if result['exit_code']==0 and not result['reason']:
            ledger[-1].update(status='complete',complete_sha256=sha256(folder/'complete.json'));save(OUT/'fit_ledger.json',ledger);atomic_csv(pd.DataFrame(ledger),OUT/'fit_ledger.csv')
            if kwargs['kind']=='probe':save(OUT/'operational_batch.json',operational);save(OUT/'GPU_probe.json',read(folder/'probe.json'))
            return folder
        error=read(folder/'error.json') if (folder/'error.json').exists() else dict(error=result);ledger[-1].update(status='interrupted',failure=error);save(OUT/'fit_ledger.json',ledger);atomic_csv(pd.DataFrame(ledger),OUT/'fit_ledger.csv')
        if error.get('CUDA_OOM'):
            if operational['microbatch']>1:operational=dict(operational,microbatch=operational['microbatch']//2)
            elif not operational['activation_checkpointing']:operational=dict(operational,activation_checkpointing=True)
            elif operational['device']=='cuda':operational=dict(operational,device='cpu',AMP=False,microbatch=1,activation_checkpointing=True)
            else:break
            save(OUT/'operational_batch.json',operational);continue
        resource_failure=any(s in str(error).lower() for s in ['memoryerror','not enough memory','cannot allocate memory','no space left','disk full','winerror 112','defaultcpuallocator']) or bool(result['reason'])
        status='code_ready_training_pending' if resource_failure else 'error_correctness';state(status,blocker=error,completed_fits_preserved=True);return None
    state('code_ready_training_pending',blocker='Bounded genuine OOM mitigations exhausted',completed_fits_preserved=True);return None

def run():
    if execute('GPU_probe',kind='probe') is None:return
    screens={}
    for arm in ['T0','T1']:
        folder=execute(f'{arm}_seed42_fold1_inner',kind='train',arm=arm,seed=42,fold=1,phase='inner',learner=230421,screening=True)
        if folder is None:return
        screens[arm]=read(folder/'metrics.json')
        atomic_csv(pd.DataFrame([{k:v for k,v in m.items() if k not in ['history','classes','GPU']} for m in screens.values()]),OUT/'screening_results.csv')
        atomic_csv(pd.DataFrame([dict(arm=a,**h) for a,m in screens.items() for h in m['history']]),OUT/'epoch_history.csv')
    a,b=screens['T0'],screens['T1'];assert a['completed_epochs']==b['completed_epochs']==8 and a['completed_optimizer_steps']==b['completed_optimizer_steps'];delta=b['auc']-a['auc'];selected='T0' if abs(delta)<.0003 or delta<0 else 'T1';m=screens[selected]
    promote=m['auc']>=.945 and m['score_std']>1e-8 and m['unique_scores']>2
    save(OUT/'screening_decision.json',dict(selected=selected,promote=bool(promote),delta_AUC_T1_minus_T0=delta,threshold=.945,tie_prefer_T0_delta=.0003,matched_completed_optimizer_steps=a['completed_optimizer_steps'],matched_epochs=8,patience_diagnostic_only=True,matched_J_reference='No trustworthy R21 reference on J; existing outer OOF not used',alternate_arm_full_CV=False))
    if not promote:state('screening_not_promising',screening_complete=True,full_cv_complete=False);return
    from src.target_first_analysis import export_and_analyze
    records=[]
    for seed in [42,2026]:
        for fold in [1,2,3]:
            learner=230000+10*seed+fold;inner=execute(f'{selected}_seed{seed}_fold{fold}_inner',kind='train',arm=selected,seed=seed,fold=fold,phase='inner',learner=learner,screening=seed==42 and fold==1)
            if inner is None:return
            k=read(inner/'metrics.json')['best_epoch'];outer=execute(f'{selected}_seed{seed}_fold{fold}_outer',kind='train',arm=selected,seed=seed,fold=fold,phase='outer',learner=learner,epochs=k,screening=False)
            if outer is None:return
            records.append(read(outer/'metrics.json'))
    atomic_csv(pd.DataFrame([{k:v for k,v in m.items() if k not in ['history','classes','GPU']} for m in records]),OUT/'fold_results.csv');export_and_analyze(selected)

def report():
    from src.target_first_reporting import generate
    generate()

def cli():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for name in ['preflight','run','report','smoke-test']:group.add_argument('--'+name,action='store_true')
    group.add_argument('--worker',type=Path);a=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.worker:return worker(a.worker)
    import msvcrt
    with (OUT/'runner.lock').open('a+b') as lock:
        lock.seek(0,2)
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if a.report:return report()
            if a.smoke_test:return tests()
            try:
                preflight()
                if a.run:run()
                elif a.preflight:execute('GPU_probe',kind='probe')
            except MemoryError as exc:state('code_ready_training_pending',blocker=repr(exc),traceback=traceback.format_exc())
            except BaseException as exc:state('error_correctness',blocker=repr(exc),traceback=traceback.format_exc());raise
            finally:report()
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
if __name__=='__main__':cli()
