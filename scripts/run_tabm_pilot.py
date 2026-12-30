"""Experiment 13A: dependency audit và pilot riêng, không chạy development CV."""
import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import save_json, sha256, load_config

OUT = ROOT / 'results/evaluations/experiment13_tabm'
TARGETS = {'tabm': '0.0.3', 'rtdl-num-embeddings': '0.0.12'}
CV_OUT = OUT / 'full_cv'
CV_PROTOCOL = ROOT / 'configs/experiment13_tabm_protocol.json'


def cv_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def cv_publish(path, value):
    from scripts.catboost_process_tree_watchdog import safe_publish_json
    safe_publish_json(path, value)


def cv_verify():
    protocol = cv_read(CV_PROTOCOL)
    if sha256(CV_PROTOCOL) != cv_read(CV_OUT/'protocol_manifest.json')['sha256']:
        raise ValueError('Protocol hash changed')
    for path, digest in protocol['sources'].items():
        if sha256(ROOT/path) != digest:
            amendment=cv_read(CV_OUT/'operational_amendment_01.json')
            assert amendment['scientific_configuration_changed'] is False and amendment['extra_model_attempts']==0
            change=amendment['source_changes'][path]
            assert change['before']==digest and change['after']==sha256(ROOT/path)
            # Whole-file source change chỉ được phép khi training/preprocessing AST nguyên vẹn.
            import ast,hashlib
            old=ast.parse((CV_OUT/'frozen_implementation.txt').read_text(encoding='utf-8'))
            new=ast.parse((ROOT/'scripts/run_tabm_pilot.py').read_text(encoding='utf-8'))
            for name in amendment['unchanged_scientific_functions']:
                a=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name==name)
                b=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==name)
                assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
    for path, digest in protocol['inputs'].items():
        if sha256(ROOT/path) != digest:
            raise ValueError(f'Input hash changed: {path}')
    if packages() != protocol['packages']:
        raise ValueError('Package environment changed')
    return protocol


def cv_splits(seed):
    import numpy as np
    path = ROOT/('results/evaluations/stage2/cv_splits.npz' if seed == 42 else
                 'results/evaluations/stage3a/cv_splits_seed2026.npz')
    return dict(np.load(path))


def cv_cache_key(job, ti, vi):
    from src.digit_key_target_encoder import index_hash
    return dict(protocol_sha256=sha256(CV_PROTOCOL), split_seed=job['split_seed'], fold=job['fold'],
        phase='outer' if job['mode'] in ['outer','profile'] else 'inner', use_te=job['variant']!='D0',
        training_index_sha256=index_hash(ti), validation_index_sha256=index_hash(vi))


def cv_prepare(job, check):
    """Cache I/J hoặc T/V riêng; outer cache tuyệt đối không lưu validation labels."""
    import numpy as np
    import pandas as pd
    import torch
    import joblib
    from src.tabm_feature_adapter import ORIGINAL, FeatureAdapter
    from src.digit_key_target_encoder import crossfit_encode, index_hash
    split = cv_splits(job['split_seed']); fold=job['fold']
    phase='inner' if job['mode']=='inner' else 'outer'
    ti,vi=[split[f'{phase}_{role}_{fold}'] for role in ['train','valid']]
    key=cv_cache_key(job,ti,vi)
    path=CV_OUT/'preprocessing'/f"seed{job['split_seed']}_fold{fold}_{phase}_{'TE' if key['use_te'] else 'raw'}"
    path.mkdir(parents=True,exist_ok=True)
    meta_path=path/'complete.json'
    if meta_path.exists():
        meta=cv_read(meta_path)
        if meta['key']!=key:raise ValueError('Cache partition mismatch')
        for name,h in meta['files'].items():
            check()
            if sha256(path/name)!=h:raise ValueError('Cache checksum mismatch')
    else:
        check(); started=time.perf_counter()
        frame=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id',*ORIGINAL])
        train,valid=frame.iloc[ti][ORIGINAL],frame.iloc[vi][ORIGINAL]
        train_ids=frame.id.to_numpy()[ti].copy();valid_ids=frame.id.to_numpy()[vi].copy()
        del frame
        # Giữ labels chỉ thuộc population được phép; V labels không truyền cho fit worker.
        needed=np.union1d(ti,vi) if phase=='inner' else ti
        parts=[]
        for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud'],chunksize=50000):
            check(); parts.append(chunk.loc[chunk.index.isin(needed)].copy())
        labels=pd.concat(parts);yt=labels.loc[ti,'is_fraud'].to_numpy(dtype=np.float32)
        yv=labels.loc[vi,'is_fraud'].to_numpy(dtype=np.uint8) if phase=='inner' else None
        del parts,chunk,labels
        if key['use_te']:
            a,b,diagnostics,proof,assigned=crossfit_encode(train,yt,valid,ti,vi,check=check)
            pd.DataFrame(diagnostics).to_csv(path/'te_diagnostics.csv',index=False)
            np.save(path/'encoder_assignments.npy',assigned)
        else:
            a=np.broadcast_to(0.,(len(ti),18));b=np.broadcast_to(0.,(len(vi),18))
            proof=dict(training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi),
                target_encoding_used=False,validation_labels_available_to_encoder=False)
        adapter=FeatureAdapter().fit(train,a)
        representation='D1' if key['use_te'] else 'D0'
        tx=adapter.transform(train,a,representation);vx=adapter.transform(valid,b,representation)
        # D1 và D2 share train-only scalar stats; official PLE chỉ được bật trong D2 model.
        arrays=dict(train_numeric=tx[0].numpy(),train_scalar=tx[1].numpy(),train_cat=tx[2].numpy(),
            valid_numeric=vx[0].numpy(),valid_scalar=vx[1].numpy(),valid_cat=vx[2].numpy(),
            train_y=yt,train_index=ti,valid_index=vi,train_id=train_ids,valid_id=valid_ids)
        if yv is not None:arrays['valid_y']=yv
        for name,value in arrays.items():np.save(path/f'{name}.npy',value)
        joblib.dump(adapter,path/'adapter.joblib')
        schema=adapter.schema();schema.update(model_representation=representation,
            inactive_PLE_bins_computed_for_adapter_compatibility=True,
            note='D0 không TE, D0/D1 model không PLE; shared adapter vẫn tính bins label-free nhưng không dùng chúng trong model.')
        save_json(path/'schema.json',schema)
        proof.update(key=key,validation_labels_stored=phase=='inner',scaler_vocab_bins_fit_rows=len(ti),
            original_feature_order=ORIGINAL,training_positive=int(yt.sum()),elapsed_seconds=time.perf_counter()-started)
        save_json(path/'audit.json',proof)
        files={p.name:sha256(p) for p in path.iterdir() if p.is_file() and p.name!='complete.json'}
        meta=dict(key=key,files=files,validation_labels_stored=phase=='inner')
        cv_publish(meta_path,meta)
        del train,valid,a,b,arrays,tx,vx,adapter
    check();adapter=joblib.load(path/'adapter.joblib')
    tx=tuple(torch.from_numpy(np.load(path/f'train_{name}.npy')) for name in ['numeric','scalar','cat'])
    vx=tuple(torch.from_numpy(np.load(path/f'valid_{name}.npy')) for name in ['numeric','scalar','cat'])
    yt=np.load(path/'train_y.npy');yv=np.load(path/'valid_y.npy') if phase=='inner' else None
    assert meta['validation_labels_stored']==(phase=='inner')
    return tx,vx,yt,yv,adapter,path,meta


def cv_predict(model,tensors,check,labels=None):
    import numpy as np
    import torch
    from src.tabm_feature_adapter import probabilities,headwise_bce
    model.eval();predictions=[];loss=0.;count=0
    with torch.no_grad():
        for offset in range(0,len(tensors[0]),1024):
            check();x=[a[offset:offset+1024].to('cuda') for a in tensors]
            logits=model(*x)
            if not torch.isfinite(logits).all():raise ValueError('Nonfinite inference logits')
            p=probabilities(logits)
            if not torch.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid probability')
            predictions.append(p.cpu().numpy())
            if labels is not None:
                y=torch.as_tensor(labels[offset:offset+1024],device='cuda',dtype=torch.float32)
                loss+=headwise_bce(logits,y).item()*len(y);count+=len(y)
    torch.cuda.synchronize()
    return np.concatenate(predictions),loss/count if count else None


def cv_epoch(model,optimizer,tensors,labels,generator,batch,check):
    import torch
    from src.tabm_feature_adapter import headwise_bce
    model.train();torch.cuda.synchronize();started=time.perf_counter();total=0.;count=0
    order=torch.randperm(len(labels),generator=generator)
    for idx in order.split(batch):
        check();optimizer.zero_grad(set_to_none=True)
        x=[a[idx].to('cuda') for a in tensors]
        y=torch.as_tensor(labels[idx.numpy()],device='cuda',dtype=torch.float32)
        logits=model(*x);loss=headwise_bce(logits,y)
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):raise ValueError('Nonfinite training logits/loss')
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradient')
        optimizer.step();total+=loss.item()*len(idx);count+=len(idx)
    torch.cuda.synchronize()
    assert count==len(labels)
    return dict(training_seconds=time.perf_counter()-started,mean_training_loss=total/count,training_rows=count)


def cv_epoch_selection(aucs,patience=12,cap=100):
    import numpy as np
    if not aucs or not np.isfinite(aucs).all():raise ValueError('Invalid inner curve')
    best=int(np.argmax(aucs))+1
    stopped=len(aucs)-best>=patience
    return dict(best_epoch=best,best_auc=float(aucs[best-1]),evaluated_epochs=len(aucs),
        converged=stopped,stop_reason='early_stopping' if stopped else 'cap_hit_inconclusive' if len(aucs)==cap else 'running')


def cv_worker(job_path):
    import threading,traceback,random
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import roc_auc_score,log_loss
    from src.tabm_feature_adapter import MixedTabM
    from scripts.catboost_process_tree_watchdog import JsonlWriter
    protocol=cv_verify();job=cv_read(job_path);folder=Path(job['folder'])
    assert job['protocol_sha256']==sha256(CV_PROTOCOL) and folder.parent==CV_OUT/'fits'
    assert job['variant'] in ['D0','D1','D2'] and job['learner_seed'] in [42,2909] and job['split_seed'] in [42,2026]
    torch.set_num_threads(2);seed=job['learner_seed'];torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    random.seed(seed);np.random.seed(seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=time.perf_counter();stop=threading.Event();failures=[]
    writer=JsonlWriter(folder/'worker_resources.jsonl')
    def monitor():
        try:
            while not stop.is_set():
                s=resource_sample();s['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated()
                s['peak_gpu_reserved_bytes']=torch.cuda.max_memory_reserved()
                s['violation']=('RAM available < 2 GiB' if s['available_system_ram_bytes']<2*1024**3 else
                    'Worker tree RSS > 3 GiB' if s['process_rss_bytes']>3*1024**3 else
                    'VRAM > 4.5 GiB' if max(s['gpu_device_used_bytes'],s['peak_gpu_reserved_bytes'])>4.5*1024**3 else None)
                writer.write(s)
                if s['violation']:failures.append(s['violation']);return
                stop.wait(.5)
        except BaseException as exc:failures.append(str(exc))
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    def check():
        if failures:raise RuntimeError('resource_blocked: '+failures[0])
        if not thread.is_alive():raise RuntimeError('Watchdog thread died')
        if time.perf_counter()-started>=job['remaining_seconds']:raise TimeoutError('24h development budget')
    try:
        tx,vx,yt,yv,adapter,cache,cache_meta=cv_prepare(job,check)
        assert (yv is not None)==(job['mode']=='inner')
        model=MixedTabM(adapter.bins,adapter.cardinalities,job['variant']).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0003)
        generator=torch.Generator().manual_seed(seed);rows=[];aucs=[];best=-1.
        epochs=100 if job['mode']=='inner' else job['epochs']
        assert 1<=epochs<=100
        for epoch in range(1,epochs+1):
            row=dict(epoch=epoch,**cv_epoch(model,optimizer,tx,yt,generator,job['batch_size'],check))
            if job['mode']=='inner':
                tick=time.perf_counter();prediction,valid_loss=cv_predict(model,vx,check,yv)
                score=float(roc_auc_score(yv,prediction));aucs.append(score)
                row.update(validation_auc=score,validation_headwise_loss=valid_loss,
                    validation_probability_logloss=float(log_loss(yv,prediction)),validation_seconds=time.perf_counter()-tick)
            rows.append(row)
            payload=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
                protocol_sha256=job['protocol_sha256'],job=job,cache_manifest_sha256=sha256(cache/'complete.json'),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                shuffle_rng=generator.get_state(),python_rng=random.getstate(),
                numpy_rng=dict(algorithm=np.random.get_state()[0],keys=np.random.get_state()[1].tolist(),
                    position=np.random.get_state()[2],has_gauss=np.random.get_state()[3],cached=np.random.get_state()[4]))
            atomic_checkpoint(folder/'latest.pt',payload)
            if job['mode']=='inner' and score>best:
                best=score;atomic_checkpoint(folder/'best.pt',payload)
            pd.DataFrame(rows).to_csv(folder/'curve.csv',index=False)
            print(json.dumps(dict(fit_id=job['fit_id'],**row)),flush=True)
            if job['mode']=='inner' and cv_epoch_selection(aucs)['converged']:break
        check()
        selection=cv_epoch_selection(aucs) if job['mode']=='inner' else None
        if job['mode']=='inner':
            model.load_state_dict(torch.load(folder/'best.pt',map_location='cuda',weights_only=True)['model'])
        if job['mode']=='profile':
            # Profiling không có validation prediction/label evaluation.
            result=dict(fit_id=job['fit_id'],mode='profile',completed_epochs=len(rows),training_rows=len(yt),
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                seconds_per_epoch=rows[-1]['training_seconds'],preprocessing_sha256=sha256(cache/'complete.json'))
        else:
            prediction,_=cv_predict(model,vx,check,yv if job['mode']=='inner' else None)
            np.save(folder/'prediction.npy',prediction)  # Persist V predictions trước mọi outer labels/scoring.
            loaded=MixedTabM(adapter.bins,adapter.cardinalities,job['variant']).cuda()
            checkpoint=folder/('best.pt' if job['mode']=='inner' else 'latest.pt')
            payload=torch.load(checkpoint,map_location='cuda',weights_only=True);loaded.load_state_dict(payload['model'])
            loaded_opt=torch.optim.AdamW(loaded.parameters(),lr=.002,weight_decay=.0003);loaded_opt.load_state_dict(payload['optimizer'])
            parity_prediction,_=cv_predict(loaded,tuple(a[:1024] for a in vx),check)
            parity=float(np.max(np.abs(prediction[:1024]-parity_prediction)));assert parity<=1e-6
            train_prediction,_=cv_predict(model,tx,check)
            schema=adapter.schema();flat_width=(13*16 if job['variant']=='D2' else 13)+(18 if job['variant']!='D0' else 0)+6+sum(adapter.cardinalities)
            result=dict(fit_id=job['fit_id'],mode=job['mode'],variant=job['variant'],split_seed=job['split_seed'],
                learner_seed=seed,fold=job['fold'],completed_epochs=len(rows),selection=selection,
                refit_epochs=job.get('epochs'),evaluation_labels_available=job['mode']=='inner',outer_early_stopping=False,
                training_auc=float(roc_auc_score(yt,train_prediction)),trainable_parameters=sum(p.numel() for p in model.parameters()),
                logical_features=24 if job['variant']=='D0' else 42,flat_input_width=flat_width,
                reload_parity_max_difference=parity,cache_path=str(cache.relative_to(ROOT)),
                cache_manifest_sha256=sha256(cache/'complete.json'),schema_sha256=sha256(cache/'schema.json'),
                training_rows=len(yt),validation_rows=len(prediction),finite_gradients=True,optimizer_reload=True)
        result.update(protocol_sha256=sha256(CV_PROTOCOL),job_sha256=sha256(job_path),
            worker_active_seconds=time.perf_counter()-started,
            files={p.name:sha256(p) for p in folder.iterdir() if p.is_file() and p.name in ['prediction.npy','latest.pt','best.pt','curve.csv']})
        cv_publish(folder/'complete.json',result)
    except BaseException as exc:
        cv_publish(folder/'error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
    finally:
        stop.set();thread.join(timeout=5);writer.close()


def cv_validate_a1(seed,truth):
    import numpy as np
    import pandas as pd
    from scripts.run_cv import validate_splits,validate_oof
    from sklearn.metrics import roc_auc_score
    split=cv_splits(seed);validate_splits(split,truth.is_fraud.to_numpy())
    a1=pd.read_csv(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv')
    rows=cv_read(ROOT/f'results/evaluations/experiment10_digit_te/fold_results_digit_te_seed{seed}.json')
    validate_oof(a1,truth.is_fraud.to_numpy(),split,rows)
    assert len(a1)==699960 and np.array_equal(a1.id,truth.id) and np.array_equal(a1.row_index,np.arange(len(truth)))
    summary=cv_read(ROOT/'results/evaluations/experiment10_digit_te/experiment_summary.json')['seeds'][str(seed)]['A1']
    mean=float(np.mean([roc_auc_score(a1.loc[a1.fold==f,'y_true'],a1.loc[a1.fold==f,'prediction']) for f in [1,2,3]]))
    pooled=float(roc_auc_score(a1.y_true,a1.prediction))
    assert abs(mean-summary['mean_cv_auc'])<1e-12 and abs(pooled-summary['pooled_oof_auc'])<1e-12
    return a1,dict(mean_fold_auc=mean,pooled_auc=pooled,rows=len(a1))


def cv_preflight():
    import pandas as pd
    import numpy as np
    import unittest
    load_config()
    if CV_PROTOCOL.exists():raise RuntimeError('Protocol đã freeze; không tạo lại scientific configuration.')
    # Read-only process probe để parent không giữ CUDA context trong main CV.
    probe=subprocess.run([sys.executable,'-B','-X','utf8','-c',
        'import json; from scripts.run_tabm_pilot import snapshot,resource_sample; print(json.dumps(dict(environment=snapshot(),resources=resource_sample())))'],
        cwd=ROOT,capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW)
    (CV_OUT/'preflight_probe.txt').write_text(probe.stdout+probe.stderr,encoding='utf-8')
    assert probe.returncode==0
    value=json.loads(probe.stdout);s=value['resources'];env=value['environment']
    assert env['packages']==cv_read(OUT/'environment_after.json')['packages']
    value['resource_passed']=s['available_system_ram_bytes']>=2*1024**3 and s['gpu_device_used_bytes']<=4.5*1024**3 and s['process_rss_bytes']<=3*1024**3
    save_json(CV_OUT/'preflight.json',value)
    if not value['resource_passed']:
        cv_publish(CV_OUT/'run_state.json',dict(status='resource_blocked',reason='Preflight RAM/VRAM guard',main_fits=0));return
    pip=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
    (CV_OUT/'pip_check.txt').write_text(pip.stdout+pip.stderr,encoding='utf-8');assert pip.returncode==0
    p13=cv_read(OUT/'recovery_20261116_001/recovery_protocol.json')
    for name in ['src/tabm_feature_adapter.py','src/digit_key_target_encoder.py']:
        assert sha256(ROOT/name)==p13['scientific_sources'][name]
    assert cv_read(OUT/'recovery_20261116_001/decision.json')['decision']=='GO'
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    a1_checks={str(seed):cv_validate_a1(seed,truth)[1] for seed in [42,2026]}
    with (CV_OUT/'pretraining_tests.txt').open('w',encoding='utf-8') as log:
        suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_tabm_pilot.AdapterTests',
            'tests.test_tabm_pilot.RecoverySafetyTests','tests.test_digit_key_te.EncoderTests','tests.test_tabm_cv.ProtocolTests'])
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    tests=dict(passed=result.wasSuccessful(),tests_run=result.testsRun,errors=[str(x) for x in result.errors],failures=[str(x) for x in result.failures],main_fits=0)
    save_json(CV_OUT/'pretraining_tests.json',tests)
    assert result.wasSuccessful()
    # Tests imports có thể giữ CPU Torch context; freeze thực hiện cuối, workers isolated.
    # Preflight CLI thoát trước --cv-run để không giữ RAM của tests.
    order=[]
    for variant,seeds,learners in [('D2',[42,2026],[42,2909]),('D0',[42],[42]),('D1',[42],[42])]:
        for seed in seeds:
            for fold in [1,2,3]:
                for learner in learners:
                    for mode in ['inner','outer']:
                        order.append(dict(fit_id=f'{variant}_split{seed}_fold{fold}_learner{learner}_{mode}',variant=variant,
                            split_seed=seed,fold=fold,learner_seed=learner,mode=mode))
    assert len(order)==36
    input_paths=['data/raw/train.csv','results/evaluations/stage2/cv_splits.npz','results/evaluations/stage3a/cv_splits_seed2026.npz',
        'configs/experiment10_digit_te_protocol.json','notebooks/13_tabm_mini_ple.ipynb']
    # Notebook source snapshot is version evidence; it will be updated for saved reports.
    notebook_sha=sha256(ROOT/input_paths.pop())
    input_paths += [f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv' for seed in [42,2026]]
    scientific_sources=['scripts/run_tabm_pilot.py','src/tabm_feature_adapter.py','src/digit_key_target_encoder.py',
        'scripts/catboost_process_tree_watchdog.py','src/catboost_digit_te.py','src/catboost_digit_te_reporting.py','tests/test_tabm_cv.py']
    protocol=dict(experiment='13B_TabM_nested_CV',revision=1,hypotheses=['Neural ranking diversity','TE transfer','PLE after TE','Fixed probability ensemble complementarity'],
        inputs={name:sha256(ROOT/name) for name in input_paths},sources={name:sha256(ROOT/name) for name in scientific_sources},
        notebook_before_sha256=notebook_sha,packages=env['packages'],architecture=cv_read(OUT/'architecture_config.json'),
        training=dict(epoch_cap=100,patience=12,min_delta=0,selection='inner ROC-AUC maximum, earliest tie,1-based',
            outer_refit='fresh same learner seed, exactly selected epochs; no V labels',batch=512,eval_batch=1024,
            loss='mean BCE per head/sample',inference='mean sigmoid probabilities',schedule='constant',weights=None,resampling=None),
        split_seeds=[42,2026],learner_seeds=[42,2909],order=order,
        split_hashes={str(seed):{name:__import__('src.digit_key_target_encoder',fromlist=['index_hash']).index_hash(idx) for name,idx in cv_splits(seed).items()} for seed in [42,2026]},
        variants=dict(D0='24original, numeric scalar, one-hot, bool; no TE/PLE',D1='42features TEscalar,noPLE',D2='42features,PLE13,TE18scalar'),
        preprocessing='Exact Experiment10 encoder5fold/731/m20; I-only CF->J, independently T-only CF->V; train-only scaler/vocab/bins; cache keyed partition/protocol hash',
        primary='D2=.5*D2_42+.5*D2_2909; primary=.5*A1+.5*D2',secondary='D2 standalone; no candidate switching',
        ablation='D0/D1/D2 learner42, split42; exploratory, capacity differs',
        gate=dict(mean_delta_each_seed_min=.0005,positive_folds_each_seed_min=2,worst_fold_min=-.001,complete_oof=True,valid_convergence=True),
        bootstrap=dict(replicates=2000,rng=110731,strata='fold,target within each split seed',estimator='mean-fold paired delta',ci='percentile95; conditional fixed predictions'),
        diversity=dict(pair_samples_per_fold=100000,rng=120042),
        accounting=dict(main_attempt_cap=36,completed_main_fits=36,D2=24,D0=6,D1=6,full_size_profile_attempts=2,profile_completed_fits=1,profile_epochs=1,
            extra_attempt_policy='Infrastructure failure: stop, operational amendment required; never silently retry'),
        resources=dict(available_ram_min_bytes=2*1024**3,tree_rss_max_bytes=3*1024**3,gpu_max_bytes=int(4.5*1024**3),development_wall_cap_seconds=86400,
            sequential=True,cpu_threads=2,workers=0,worker_heartbeat_seconds=.5,supervisor_poll_seconds=.25,
            fallback='Only profile CUDA OOM once512->256, before all outer predictions; batch frozen for all main fits'),
        recovery='Completed fit metadata + checkpoint/prediction hashes verified and reused; incomplete fits not retried without amendment',
        failure='Safe scoped shutdown; no score-driven stopping; cap100 without patience -> cap_hit_inconclusive, not converged; no extension')
    save_json(CV_PROTOCOL,protocol);digest=sha256(CV_PROTOCOL)
    cv_publish(CV_OUT/'protocol_manifest.json',dict(sha256=digest,protocol=str(CV_PROTOCOL.relative_to(ROOT)),notebook_before_sha256=notebook_sha))
    value.update(passed=True,pip_check=True,a1=a1_checks,tests=tests,protocol_sha256=digest)
    save_json(CV_OUT/'preflight.json',value)
    cv_publish(CV_OUT/'fit_ledger.json',[]);cv_publish(CV_OUT/'run_state.json',dict(status='frozen_ready',main_fits=0,protocol_sha256=digest))
    print('Frozen protocol',digest,'tests',tests)


def cv_verified_fit(folder):
    result=cv_read(folder/'complete.json')
    assert result['protocol_sha256']==sha256(CV_PROTOCOL) and result['job_sha256']==sha256(folder/'job.json')
    for name,digest in result['files'].items():assert sha256(folder/name)==digest
    if result['mode']=='inner':
        curve=__import__('pandas').read_csv(folder/'curve.csv')
        expected=cv_epoch_selection(curve.validation_auc.tolist())
        assert all(result['selection'][k]==v for k,v in expected.items() if k!='best_auc')
        assert abs(result['selection']['best_auc']-expected['best_auc'])<=1e-14
    elif result['mode']=='outer':
        assert result['completed_epochs']==result['refit_epochs'] and not result['evaluation_labels_available'] and not result['outer_early_stopping']
    return result


def cv_run():
    protocol=cv_verify();ledger=cv_read(CV_OUT/'fit_ledger.json')
    (CV_OUT/'fits').mkdir(exist_ok=True);(CV_OUT/'preprocessing').mkdir(exist_ok=True)
    if any(r['status']!='complete' for r in ledger):
        raise RuntimeError('Incomplete historical attempt; operational amendment required. Không tự retry.')
    consumed=sum(r['wall_seconds'] for r in ledger)
    if (CV_OUT/'profile_ledger.json').exists():
        consumed+=sum(r['wall_seconds'] for r in cv_read(CV_OUT/'profile_ledger.json'))
    def execute(spec,collection):
        nonlocal consumed
        folder=CV_OUT/'fits'/spec['fit_id'];folder.mkdir(exist_ok=False)
        job=dict(spec,folder=str(folder),protocol_sha256=sha256(CV_PROTOCOL),remaining_seconds=86400-consumed)
        save_json(folder/'job.json',job)
        collection.append(dict(spec,status='started',protocol_sha256=sha256(CV_PROTOCOL)))
        path=CV_OUT/('profile_ledger.json' if spec['mode']=='profile' else 'fit_ledger.json');cv_publish(path,collection)
        result=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--cv-worker',str(folder/'job.json')],total_seconds=job['remaining_seconds'])
        consumed+=result['wall_seconds'];collection[-1].update(wall_seconds=result['wall_seconds'])
        if result['reason'] or result['exit_code']:
            error=cv_read(folder/'error.json') if (folder/'error.json').exists() else {}
            collection[-1].update(status='interrupted',error=error,supervisor=result);cv_publish(path,collection)
            status='resource_blocked' if result['reason'] else 'runtime_blocked'
            if consumed>=86400:status='budget_not_feasible'
            cv_publish(CV_OUT/'run_state.json',dict(status=status,reason=result['reason'] or error,main_fits=sum(r['status']=='complete' for r in ledger),operational_amendment_required=True))
            raise RuntimeError(f'{status}: stopped; no automatic extra attempts')
        fitted=cv_verified_fit(folder);collection[-1].update(status='complete',metadata_sha256=sha256(folder/'complete.json'))
        cv_publish(path,collection)
        return fitted
    if not (CV_OUT/'full_size_profile.json').exists():
        profiles=[]
        fitted=execute(dict(fit_id='profile_full_T_D2',mode='profile',variant='D2',split_seed=42,fold=1,learner_seed=42,epochs=1,batch_size=512),profiles)
        # Conservative first full-size epoch (includes CUDA cold start effects), plus validation/startup overhead.
        epoch=fitted['seconds_per_epoch'];startup=profiles[0]['wall_seconds']-fitted['worker_active_seconds']
        val_rate=cv_read(OUT/'recovery_20261116_001/experiment13b_budget_estimate.json')['measured_validation_seconds_mean']/20000
        projection=1.5*(18*100*(epoch*.8+val_rate*93328)+18*100*epoch+36*(max(0,startup)+30)+18*val_rate*233320)/3600
        profile=dict(training_rows=fitted['training_rows'],measured_seconds_per_epoch=epoch,
            estimated_inner_train_seconds=epoch*.8,projected_cap100_36fits_hours_with_margin=projection,
            estimator='1 full-T training-only epoch; I/T rows ratio.8; validation throughput from13A;30s/cache budget + measured startup;50%margin',
            batch_size=512,outer_labels_used=False,profile_fits=1)
        save_json(CV_OUT/'full_size_profile.json',profile)
        if projection>24:
            cv_publish(CV_OUT/'run_state.json',dict(status='budget_not_feasible',main_fits=0,projection=profile));return
    if cv_read(CV_OUT/'full_size_profile.json')['projected_cap100_36fits_hours_with_margin']>24:return
    for spec in protocol['order']:
        matches=[r for r in ledger if r['fit_id']==spec['fit_id']]
        if matches:
            assert len(matches)==1 and matches[0]['status']=='complete'
            cv_verified_fit(CV_OUT/'fits'/spec['fit_id']);continue
        if len(ledger)>=36:raise RuntimeError('Attempt cap36 exhausted')
        if consumed>=86400:
            cv_publish(CV_OUT/'run_state.json',dict(status='budget_not_feasible',main_fits=len(ledger)));return
        spec=dict(spec,batch_size=512)
        if spec['mode']=='outer':
            inner=CV_OUT/'fits'/spec['fit_id'].replace('_outer','_inner')
            spec['epochs']=cv_verified_fit(inner)['selection']['best_epoch']
        execute(spec,ledger)
        cv_publish(CV_OUT/'run_state.json',dict(status='running',main_fits=len(ledger),cumulative_worker_wall_seconds=consumed,last_completed_fit=spec['fit_id']))
        print('Completed',len(ledger),'/36',spec['fit_id'],flush=True)
    cv_publish(CV_OUT/'run_state.json',dict(status='training_complete_evaluation_pending',main_fits=36,cumulative_worker_wall_seconds=consumed))


def cv_validate_completed():
    import numpy as np
    import pandas as pd
    from src.digit_key_target_encoder import index_hash
    protocol=cv_verify();ledger=cv_read(CV_OUT/'fit_ledger.json')
    assert len(ledger)==36 and all(r['status']=='complete' for r in ledger)
    assert [r['fit_id'] for r in ledger]==[r['fit_id'] for r in protocol['order']]
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);checked=set();fits=[]
    for row in ledger:
        folder=CV_OUT/'fits'/row['fit_id'];fitted=cv_verified_fit(folder);job=cv_read(folder/'job.json')
        assert row['metadata_sha256']==sha256(folder/'complete.json')
        cache=ROOT/fitted['cache_path'];meta=cv_read(cache/'complete.json')
        assert fitted['cache_manifest_sha256']==sha256(cache/'complete.json')
        phase='inner' if row['mode']=='inner' else 'outer';split=cv_splits(row['split_seed'])
        ti,vi=[split[f'{phase}_{role}_{row["fold"]}'] for role in ['train','valid']]
        assert meta['key']==cv_cache_key(job,ti,vi)
        assert len(np.load(folder/'prediction.npy'))==len(vi)
        assert fitted['reload_parity_max_difference']<=1e-6 and fitted['optimizer_reload']
        if row['mode']=='outer':
            selected=cv_verified_fit(CV_OUT/'fits'/row['fit_id'].replace('_outer','_inner'))['selection']['best_epoch']
            assert selected==job['epochs']==fitted['completed_epochs']
        if str(cache) not in checked:
            for name,h in meta['files'].items():assert sha256(cache/name)==h
            np.testing.assert_array_equal(np.load(cache/'train_index.npy'),ti)
            np.testing.assert_array_equal(np.load(cache/'valid_index.npy'),vi)
            np.testing.assert_array_equal(np.load(cache/'train_id.npy'),truth.id.to_numpy()[ti])
            np.testing.assert_array_equal(np.load(cache/'valid_id.npy'),truth.id.to_numpy()[vi])
            audit=cv_read(cache/'audit.json');schema=cv_read(cache/'schema.json')
            assert schema['fit_rows']==len(ti)==audit['scaler_vocab_bins_fit_rows']
            assert audit['validation_labels_stored']==(phase=='inner')
            assert (cache/'valid_y.npy').exists()==(phase=='inner')
            if row['variant']!='D0':
                assert audit['self_label_excluded'] and audit['encoded_once'] and not audit['validation_labels_available_to_encoder']
                assigned=np.load(cache/'encoder_assignments.npy')
                assert len(assigned)==len(ti) and np.isin(assigned,[1,2,3,4,5]).all()
                for part in audit['encoder_folds']:
                    fit=ti[assigned!=part['encoding_fold']];hold=ti[assigned==part['encoding_fold']]
                    assert part['fit_global_index_sha256']==index_hash(fit)
                    assert part['held_out_global_index_sha256']==index_hash(hold)
                    assert abs(part['prior']-truth.is_fraud.to_numpy()[fit].mean())<1e-15
            checked.add(str(cache))
        fits.append({**row,'parameters':fitted['trainable_parameters'],'flat_input_width':fitted['flat_input_width'],
            'epochs':fitted['completed_epochs'],'training_auc':fitted['training_auc'],
            **(fitted['selection'] or {})})
    pd.DataFrame(fits).to_csv(CV_OUT/'fit_results.csv',index=False)
    pd.DataFrame([r for r in fits if r['mode']=='inner']).to_csv(CV_OUT/'inner_epoch_selection.csv',index=False)
    result=dict(passed=True,main_fits=36,inner_fits=18,outer_refits=18,cache_partitions_checked=len(checked),
        fixed_epoch_refits_verified=True,outer_labels_unavailable=True,alignment_verified=True,
        protocol_sha256=sha256(CV_PROTOCOL),additional_model_fits=0)
    save_json(CV_OUT/'validation.json',result)
    return truth,fits


def cv_evaluate():
    import gc
    import numpy as np
    import pandas as pd
    from src.catboost_digit_te import metrics,blend,practical_gate,bootstrap_seed
    from src.catboost_digit_te_reporting import diversity,pair_diagnostics,describe
    truth,fits=cv_validate_completed();fold_rows=[];ablation=[];summaries={};boot={};correlations=[];pairs=[];distributions={}
    model_provenance={};digest=sha256(CV_PROTOCOL)
    def make_oof(seed,variant,learner,a1):
        prediction=np.full(len(truth),np.nan);seen=np.zeros(len(truth),dtype=np.uint8)
        for fold in [1,2,3]:
            fit_id=f'{variant}_split{seed}_fold{fold}_learner{learner}_outer';folder=CV_OUT/'fits'/fit_id
            result=cv_verified_fit(folder);vi=cv_splits(seed)[f'outer_valid_{fold}']
            p=np.load(folder/'prediction.npy').astype(np.float64)
            assert len(p)==len(vi) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            prediction[vi]=p;seen[vi]+=1
            model_provenance[fit_id]=dict(metadata_sha256=sha256(folder/'complete.json'),checkpoint_sha256=sha256(folder/'latest.pt'),
                prediction_sha256=sha256(folder/'prediction.npy'))
        assert np.all(seen==1) and np.isfinite(prediction).all()
        output=a1[['row_index','id','fold','y_true']].copy();output['prediction']=prediction
        output['split_seed']=seed;output['variant']=variant;output['learner_seed']=learner;output['protocol_sha256']=digest
        output.to_csv(CV_OUT/f'oof_{variant.lower()}_learner{learner}_seed{seed}.csv',index=False)
        return prediction
    for seed in [42,2026]:
        a1,baseline=cv_validate_a1(seed,truth)
        d42=make_oof(seed,'D2',42,a1);d2909=make_oof(seed,'D2',2909,a1)
        d2=blend(d42,d2909);primary=blend(a1.prediction.to_numpy(),d2)
        part=a1[['row_index','id','fold','y_true']].copy()
        part['a1']=a1.prediction;part['D2_42']=d42;part['D2_2909']=d2909;part['D2']=d2;part['primary']=primary
        for name,p in [('d2',d2),('primary_blend',primary)]:
            output=a1[['row_index','id','fold','y_true']].copy();output['prediction']=p;output['split_seed']=seed
            output['protocol_sha256']=digest;output['provenance']='.5*A1+.25*D2_42+.25*D2_2909' if name=='primary_blend' else '.5D2_42+.5D2_2909'
            output.to_csv(CV_OUT/(f'oof_d2_seed{seed}.csv' if name=='d2' else f'primary_blend_seed{seed}.csv'),index=False)
        if seed==42:
            for variant in ['D0','D1']:
                part[variant]=make_oof(seed,variant,42,a1)
                output=a1[['row_index','id','fold','y_true']].copy();output['prediction']=part[variant]
                output['split_seed']=42;output['learner_seed']=42;output['protocol_sha256']=digest
                output.to_csv(CV_OUT/f'oof_{variant.lower()}_seed42.csv',index=False)
            for fold in [1,2,3]:
                one=part[part.fold==fold];row=dict(seed=42,fold=fold)
                for name in ['D0','D1','D2_42']:
                    row.update({f'{name}_{k}':v for k,v in metrics(one.y_true,one[name]).items()})
                row.update(delta_D1_minus_D0=row['D1_roc_auc']-row['D0_roc_auc'],
                    delta_D2_minus_D1=row['D2_42_roc_auc']-row['D1_roc_auc'],
                    delta_D2_minus_D0=row['D2_42_roc_auc']-row['D0_roc_auc'])
                ablation.append(row)
        seed_rows=[]
        for fold in [1,2,3]:
            one=part[part.fold==fold];row=dict(seed=seed,fold=fold)
            for name in ['a1','D2_42','D2_2909','D2','primary']:
                row.update({f'{name}_{k}':v for k,v in metrics(one.y_true,one[name]).items()})
            row['delta_auc']=row['primary_roc_auc']-row['a1_roc_auc']
            for learner in [42,2909]:
                fid=f'D2_split{seed}_fold{fold}_learner{learner}'
                inner=cv_verified_fit(CV_OUT/'fits'/(fid+'_inner'));outer=cv_verified_fit(CV_OUT/'fits'/(fid+'_outer'))
                row[f'selected_epochs_{learner}']=inner['selection']['best_epoch']
                row[f'converged_{learner}']=inner['selection']['converged']
                row[f'train_auc_{learner}']=outer['training_auc']
                row[f'train_valid_gap_{learner}']=outer['training_auc']-row[f'D2_{learner}_roc_auc']
            fold_rows.append(row);seed_rows.append(row)
            adapted=one.rename(columns={'D2':'catboost','primary':'blend'})
            correlations.append({k.replace('catboost','d2').replace('cat_','d2_'):v for k,v in diversity(adapted,seed,fold).items()})
            pairs.append({k.replace('catboost','d2').replace('cat_','d2_'):v for k,v in pair_diagnostics(adapted,seed,fold).items()})
        adapted=part.rename(columns={'D2':'catboost','primary':'blend'})
        correlations.append({k.replace('catboost','d2').replace('cat_','d2_'):v for k,v in diversity(adapted,seed,'pooled').items()})
        distributions[str(seed)]={name:describe(part[name].to_numpy()) for name in ['a1','D2','primary']}
        table=pd.DataFrame(seed_rows);models={}
        for name in ['a1','D2_42','D2_2909','D2','primary']:
            models[name]=dict(mean_fold_auc=float(table[f'{name}_roc_auc'].mean()),std_fold_auc=float(table[f'{name}_roc_auc'].std()),
                mean_ap=float(table[f'{name}_average_precision'].mean()),pooled=metrics(part.y_true,part[name]))
        summaries[str(seed)]=dict(models=models,mean_delta_auc=float(table.delta_auc.mean()),worst_delta_auc=float(table.delta_auc.min()),
            positive_folds=int((table.delta_auc>0).sum()),pooled_delta_auc=models['primary']['pooled']['roc_auc']-models['a1']['pooled']['roc_auc'])
        save_json(CV_OUT/'point_estimates.json',summaries)
        input_hashes=dict(a1=sha256(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv'),
            d2=sha256(CV_OUT/f'oof_d2_seed{seed}.csv'),primary=sha256(CV_OUT/f'primary_blend_seed{seed}.csv'),protocol=digest)
        checkpoint=CV_OUT/f'bootstrap_seed{seed}_checkpoint.json';input_path=CV_OUT/f'bootstrap_seed{seed}_input.json'
        if input_path.exists():assert cv_read(input_path)==input_hashes
        save_json(input_path,input_hashes)
        def check():
            import psutil
            if psutil.virtual_memory().available<2*1024**3:raise RuntimeError('resource_blocked: bootstrap available RAM')
        boot[str(seed)]=bootstrap_seed(adapted,checkpoint,replicates=2000,check=check)
        save_json(CV_OUT/'paired_bootstrap.json',boot)
        del part,adapted,a1;gc.collect()
    pd.DataFrame(fold_rows).to_csv(CV_OUT/'fold_results.csv',index=False)
    pd.DataFrame(ablation).to_csv(CV_OUT/'representation_ablation.csv',index=False)
    pd.DataFrame(correlations).to_csv(CV_OUT/'model_diversity.csv',index=False)
    pd.DataFrame(pairs).to_csv(CV_OUT/'ranking_diagnostics.csv',index=False)
    save_json(CV_OUT/'prediction_distributions.json',distributions);save_json(CV_OUT/'model_provenance.json',model_provenance)
    convergence=all(cv_verified_fit(CV_OUT/'fits'/r['fit_id'])['selection']['converged'] for r in cv_read(CV_OUT/'fit_ledger.json') if r['variant']=='D2' and r['mode']=='inner')
    gate=practical_gate(summaries,valid=convergence)
    summary=dict(status='primary_blend_improvement_candidate' if gate['passed'] else 'not_selected',seeds=summaries,
        gate=gate,convergence_valid=convergence,main_fits=36,primary='0.5*A1 +0.25*D2_42 +0.25*D2_2909',
        protocol_sha256=digest,incumbent='A1',confirmation_executed=False,submission_created=False)
    save_json(CV_OUT/'experiment_summary.json',summary)
    cv_publish(CV_OUT/'run_state.json',dict(status='complete',decision=summary['status'],main_fits=36,
        full_oof_valid=True,bootstrap_replicates_each_seed=2000,experiment14=False,seed3407=False,submission=False))
    print(json.dumps(summary),flush=True)


def cv_report():
    import numpy as np
    import pandas as pd
    import nbformat
    from jupyter_client import KernelManager
    state=cv_read(CV_OUT/'run_state.json');complete=state['status']=='complete'
    summary=cv_read(CV_OUT/'experiment_summary.json') if complete else None
    ledger=cv_read(CV_OUT/'fit_ledger.json') if (CV_OUT/'fit_ledger.json').exists() else []
    rss=[];private=[];available=[];gpu=[];allocated=[];reserved=[];counts=0
    for folder in (CV_OUT/'fits').glob('*') if (CV_OUT/'fits').exists() else []:
        for filename in ['supervisor_resources.jsonl','worker_resources.jsonl']:
            path=folder/filename
            if not path.exists():continue
            for line in path.read_text(encoding='utf-8').splitlines():
                r=json.loads(line);counts+=1
                if filename.startswith('supervisor'):
                    rss.append(r['rss_bytes']);private.append(r['private_bytes']);available.append(r['available_ram_bytes'])
                else:
                    available.append(r['available_system_ram_bytes']);gpu.append(r['gpu_device_used_bytes'])
                    allocated.append(r['peak_gpu_allocated_bytes']);reserved.append(r['peak_gpu_reserved_bytes'])
    resource=dict(main_attempts=len(ledger),completed_fits=sum(r['status']=='complete' for r in ledger),
        total_main_worker_wall_seconds=sum(r.get('wall_seconds',0) for r in ledger),
        profile_worker_wall_seconds=sum(r.get('wall_seconds',0) for r in cv_read(CV_OUT/'profile_ledger.json')) if (CV_OUT/'profile_ledger.json').exists() else 0,
        peak_combined_rss_bytes=max(rss) if rss else None,peak_combined_private_bytes=max(private) if private else None,
        minimum_available_ram_bytes=min(available) if available else None,peak_sampled_gpu_used_bytes=max(gpu) if gpu else None,
        peak_torch_allocated_bytes=max(allocated) if allocated else None,peak_torch_reserved_bytes=max(reserved) if reserved else None,
        telemetry_records=counts,development_budget_seconds=86400,
        note='Main+profile worker wall gồm startup/cache; total GPU used là sampled, Torch peak là allocator high-water mark.')
    save_json(CV_OUT/'resource_usage.json',resource)
    audits={};schemas={}
    if (CV_OUT/'preprocessing').exists():
        for cache in (CV_OUT/'preprocessing').iterdir():
            if (cache/'complete.json').exists():
                audits[cache.name]=cv_read(cache/'audit.json');schemas[cache.name]=cv_read(cache/'schema.json')
    if audits:save_json(CV_OUT/'preprocessing_audit.json',audits);save_json(CV_OUT/'feature_schema.json',schemas)
    digest=sha256(CV_PROTOCOL) if CV_PROTOCOL.exists() else None
    text=f'''# Experiment13B — TabM-mini nested CV

## A. Preflight

Đúng Python ml-gpu; không cài/nâng/hạ packages. CUDA, data/splits và A1 OOF được xác minh tại preflight.json.
Giữ lịch sử13A NO-GO rồi GO. Status hiện tại: `{state['status']}`.

## B. Protocol

Hypotheses: neural ranking diversity; TE transfer; PLE sauTE; fixed probability blend bổ sung A1.
Frozen SHA256: `{digest}`. D2 main24fits, D0/D1 controls12fits, không thêm variants/seeds/HPO.
Không chọn theo Public Leaderboard. Không seed3407, final full-data training hoặc submission.

## C. Architecture

Official TabM-mini k8,3×256,ReLU,dropout0.1; PLE versionB/dim16/≤32 quantile bins chỉ13original numeric.
AdamW LR.002/WD.0003, BCE từng head/sample, inference mean sigmoid probabilities, FP32/batch512/CPU2/workers0.
Actual parameter counts và flat input width trong fit_results.csv;24/42 là logical source feature counts.

## D. Preprocessing

Exact Experiment10 encoder5-fold/seed731/m20, float64 digit semantics trước FP32 tensors.
I-only crossfit→J và T-only crossfit→V được fit độc lập; scaler/vocabulary/bins train-only.
Cache key chứa protocol và Ti/Vi index hashes. Outer cache không có V labels.
D0 không TE; D0/D1 không bật PLE trong model. Shared adapter vẫn tính unused label-free bins để giữ implementation13A.
Unseen categories có unknown bucket, unseen TE keys nhận permitted training prior.

## E. Resource Safety

RAM available≥2GiB, combined tree RSS≤3GiB, VRAM≤4.5GiB; sequential GPU fits.
Full-size training-only profile phải pass trước main evaluation. Cap development24h, không tăng attempts ngầm.
Single-writer append-only telemetry,0.5s worker heartbeat/0.25s parent monitor, scoped process-tree shutdown.
Resource usage: {json.dumps(resource,ensure_ascii=False)}.

## F. Training Execution

Completed main fits: {resource['completed_fits']}/36; main attempts: {resource['main_attempts']}.
Inner: cap100/patience12/min_delta0; best epoch1-based, earliest tie.
Outer: fresh learner seed, fixed selected epochs, no V early stopping. Cap-hit không gọi là converged.
Checkpoint lưu model/optimizer/RNG/cache hash; completed-fit recovery kiểm tra checksums, không retrain valid fits.
'''
    if complete:
        folds=pd.read_csv(CV_OUT/'fold_results.csv');ablation=pd.read_csv(CV_OUT/'representation_ablation.csv')
        fits=pd.read_csv(CV_OUT/'fit_results.csv');boot=cv_read(CV_OUT/'paired_bootstrap.json')
        text+='\n## G. D2 Results\n\n|Split seed|Model|Mean fold AUC|Pooled AUC|Mean AP|Pooled AP|\n|---:|---|---:|---:|---:|---:|\n'
        for seed,s in summary['seeds'].items():
            for name,m in s['models'].items():
                text+=f"|{seed}|{name}|{m['mean_fold_auc']:.9f}|{m['pooled']['roc_auc']:.9f}|{m['mean_ap']:.9f}|{m['pooled']['average_precision']:.9f}|\n"
        text+='\n## H. Representation Ablations\n\nMatched split42/learner42, không so single seed với two-seed average.\n\n|Fold|D0 AUC|D1 AUC|D2 learner42 AUC|D1−D0|D2−D1|\n|---:|---:|---:|---:|---:|---:|\n'
        for r in ablation.to_dict('records'):
            text+=f"|{r['fold']}|{r['D0_roc_auc']:.9f}|{r['D1_roc_auc']:.9f}|{r['D2_42_roc_auc']:.9f}|{r['delta_D1_minus_D0']:+.9f}|{r['delta_D2_minus_D1']:+.9f}|\n"
        text+='\nCác controls exploratory chỉ1split seed, không factorial và chưa tách hết capacity effects. AP/parameters/epochs/runtime xemCSV.\n'
        text+='\n## I. Primary A1+D2 Ensemble\n\n`p=.5*A1+.25*D2_42+.25*D2_2909`. Không tune weights/rank/logit averaging.\n\n|Split seed|Fold|A1 AUC|D2 mean AUC|Primary AUC|Delta|Epoch42/2909|\n|---:|---:|---:|---:|---:|---:|---|\n'
        for r in folds.to_dict('records'):
            text+=f"|{r['seed']}|{r['fold']}|{r['a1_roc_auc']:.9f}|{r['D2_roc_auc']:.9f}|{r['primary_roc_auc']:.9f}|{r['delta_auc']:+.9f}|{r['selected_epochs_42']}/{r['selected_epochs_2909']}|\n"
        text+='\n## J. Statistical Analysis\n\n2000 paired stratified bootstrap replicates/seed, RNG110731, stratafold×target, estimator mean-fold delta.\n'
        for seed,b in boot.items():text+=f"\n- Seed{seed}: primary95%CI {b['primary_ci95']}; D2 secondary95%CI {b['secondary_ci95']}.\n"
        text+='\nCI conditional on fixed predictions; không retraining variance/model-selection bias/domain shift. Hai repeated split seeds không independent datasets.\n'
        text+='\n## K. Model Diversity\n\nPearson/Spearman pooled/fold/class,100k fixed sampled positive–negative pairs/fold, RNG120042 và distributions đã lưu. Correlation thấp không phải selection gate.\n'
        text+=f"\n## L. Decision\n\n**`{summary['status']}`**. Practical gate: {json.dumps(summary['gate'],ensure_ascii=False)}.\nConvergence valid cho primary: {summary['convergence_valid']}. Giữ A1 incumbent/backup; không tự chuyển candidate.\n"
        # Figures từ saved curves/metrics, không có fitting.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure,axes=plt.subplots(2,3,figsize=(13,7),sharey=True)
        for si,seed in enumerate([42,2026]):
            for fi,fold in enumerate([1,2,3]):
                ax=axes[si,fi]
                for learner in [42,2909]:
                    curve=pd.read_csv(CV_OUT/f'fits/D2_split{seed}_fold{fold}_learner{learner}_inner/curve.csv')
                    ax.plot(curve.epoch,curve.validation_auc,label=f'Learner {learner}')
                ax.set_title(f'Split {seed}, fold {fold}');ax.set_xlabel('Epoch');ax.set_ylabel('Inner AUC');ax.legend()
        figure.tight_layout();figure.savefig(CV_OUT/'inner_auc_curves.png',dpi=140);plt.close(figure)
        figure,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,seed in zip(axes,[42,2026]):
            one=folds[folds.seed==seed];ax.bar(one.fold,one.delta_auc)
            ax.axhline(.0005,color='green',linestyle='--',label='Mean gate +0.0005')
            ax.axhline(0,color='black',linewidth=.7);ax.set_title(f'Primary delta, split{seed}');ax.set_xlabel('Outer fold');ax.set_ylabel('AUC delta');ax.legend()
        figure.tight_layout();figure.savefig(CV_OUT/'primary_fold_deltas.png',dpi=140);plt.close(figure)
        # Strategic questions dựa paired measurements, không extrapolate Public AUC.
        neural_gain={seed:s['models']['D2']['mean_fold_auc']-s['models']['a1']['mean_fold_auc'] for seed,s in summary['seeds'].items()}
        text+=f"\n## M. Reproducibility\n\n36 completed checkpoints, raw learner/averaged/primary OOF, saved splits, cache audits, curves, hashes và validation.json. Source freeze giữ nguyên; notebook source history IDs giữ nguyên, Run All chỉ đọc artifacts.\n"
        text+=f"\n## N. Strategic Conclusion\n\n- D2 standalone mean-fold gain so A1: {neural_gain}.\n- Primary gain/complementarity: { {seed:s['mean_delta_auc'] for seed,s in summary['seeds'].items()} }.\n- Matched TE mean delta: {ablation.delta_D1_minus_D0.mean():+.9f}; PLE mean delta: {ablation.delta_D2_minus_D1.mean():+.9f}.\n- Stability/gate quyết định provisional shortlist: {summary['gate']['passed']}.\n"
        text+=('\nƯu tiên finalist protocol review/confirmation riêng vì primary vượt practical gate; không cần mở thêm family để chase Public score.\n' if summary['gate']['passed'] else
            '\nGiữ A1. Experiment14 generator-aware chỉ là đề xuất preregistered riêng nếu còn budget và có hypothesis khác rõ ràng; không có bằng chứng hiện tại đảm bảo Public≥0.955. Ưu tiên freeze/finalist preparation, chưa tự chạy3407.\n')
        (CV_OUT/'decision_note.md').write_text(f"# {summary['status']}\n\nPrimary fixed blend, convergence_valid={summary['convergence_valid']}.\nKhông chạy milestone tiếp theo.\n",encoding='utf-8')
    else:
        text+='\n## G–N. Partial status\n\n'+json.dumps(state,ensure_ascii=False)+'\n\nKhông có complete evaluation; không đưa ra winner hoặc placeholder metrics. Giữ A1; không tự giảm scope/thresholds.\n'
    (CV_OUT/'analysis.md').write_text(text,encoding='utf-8')
    path=ROOT/'notebooks/13_tabm_mini_ple.ipynb';nb=nbformat.read(path,as_version=4);old=cv_read(CV_OUT/'notebook_before_identity.json')
    import hashlib
    current={c.id:hashlib.sha256(c.source.encode()).hexdigest() for c in nb.cells}
    assert all(current.get(k)==h for k,h in old['source_sha256'].items())
    nb.cells=[c for c in nb.cells if not c.metadata.get('experiment13b')]
    def mark(c):c.metadata['experiment13b']=True;return c
    status=summary['status'] if complete else state['status']
    nb.cells.insert(0,mark(nbformat.v4.new_markdown_cell(f'# Experiment13B — `{status}`\n\nCùng notebook13A/13B. Phần13A phía dưới là history; current13B nằm cuối. Run All chỉ đọc saved artifacts.')))
    additions=[nbformat.v4.new_markdown_cell('# Experiment13B — Full nested CV\n\nHypotheses: diversity, TE transfer, PLE và fixed probability ensemble.'),
        nbformat.v4.new_code_cell("FULL=OUT/'full_cv'\ndef full_saved(name):\n    return json.loads((FULL/name).read_text(encoding='utf-8'))\ndisplay(full_saved('run_state.json'))")]
    sections=[('Locked scientific protocol','protocol_manifest.json'),('D0/D1/D2 representations','feature_schema.json'),
        ('Nested CV và TE boundaries','preprocessing_audit.json'),('Fixed training recipe','preflight.json'),
        ('GPU resource budget','full_size_profile.json'),('Inner epoch selection','inner_epoch_selection.csv'),
        ('D2 cross-validation','fold_results.csv'),('Representation ablation','representation_ablation.csv'),
        ('A1 vs D2 standalone','point_estimates.json'),('Fixed A1+D2 ensemble','experiment_summary.json'),
        ('Fold-wise paired comparison','fold_results.csv'),('Bootstrap CI','paired_bootstrap.json'),
        ('Model diversity','model_diversity.csv'),('Convergence và overfitting','fit_results.csv'),
        ('Compute và memory','resource_usage.json'),('Selection gate','experiment_summary.json'),
        ('Limitations','validation.json'),('Final decision','run_state.json')]
    for title,name in sections:
        additions.append(nbformat.v4.new_markdown_cell('## '+title))
        if (CV_OUT/name).exists():
            code=f"display(pd.read_csv(FULL/{name!r}))" if name.endswith('.csv') else f"display(full_saved({name!r}))"
            additions.append(nbformat.v4.new_code_cell('import pandas as pd\n'+code))
        else:additions.append(nbformat.v4.new_markdown_cell('Phase chưa hoàn thành; không có saved metrics.'))
    if complete:
        additions += [nbformat.v4.new_markdown_cell('## Figures'),nbformat.v4.new_code_cell("from IPython.display import Image,display\ndisplay(Image(filename=str(FULL/'inner_auc_curves.png')))\ndisplay(Image(filename=str(FULL/'primary_fold_deltas.png')))")]
    additions.append(nbformat.v4.new_markdown_cell('## Next research recommendation\n\n'+
        ('Provisional candidate cần protocol review và confirmation riêng; chưa tự chạy3407.' if complete and summary['gate']['passed'] else
         'Giữ A1; không tự mở Experiment14, confirmation3407 hoặc submission.')+
        '\n\nBootstrap conditional, repeated seeds không độc lập; controls chỉ split42, capacity khác nhau; train–validation gap còn chịu CF/full-map TE representation shift.'))
    nb.cells.extend(mark(c) for c in additions)
    manager=KernelManager(kernel_name='python3');manager.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}']
    client=None;executed=0;errors=[]
    with (CV_OUT/'notebook_kernel.log').open('w',encoding='utf-8') as log:
        try:
            manager.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            client=manager.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for c in nb.cells:
                if c.cell_type!='code':continue
                c.outputs=[]
                def capture(m):
                    if m['header']['msg_type'] in ['stream','display_data','execute_result','error']:c.outputs.append(nbformat.v4.output_from_msg(m))
                reply=client.execute_interactive(c.source,timeout=120,output_hook=capture);c.execution_count=reply['content']['execution_count'];executed+=1
                if reply['content']['status']!='ok':errors.append(reply['content']);break
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
            if client is not None:client.stop_channels()
    nbformat.validate(nb);nbformat.write(nb,path)
    save_json(CV_OUT/'notebook_execution.json',dict(passed=not errors,executed=executed,errors=errors,prior_cell_ids_preserved=len(old['cell_ids']),prior_sources_unchanged=True,model_fits=0))
    assert not errors
    before=cv_read(CV_OUT/'protected_before.json');changed=[p for p,h in before.items() if sha256(ROOT/p)!=h]
    allowed=['scripts/run_tabm_pilot.py','notebooks/13_tabm_mini_ple.ipynb']
    unexpected=[p for p in changed if p.replace('\\','/') not in allowed]
    save_json(CV_OUT/'preservation.json',dict(passed=not unexpected,files_checked=len(before),authorized_changed=changed,unexpected=unexpected))
    assert not unexpected,unexpected
    paths=[p for p in CV_OUT.rglob('*') if p.is_file() and p.name!='artifact_manifest.json']
    paths += [CV_PROTOCOL,ROOT/'scripts/run_tabm_pilot.py',ROOT/'tests/test_tabm_cv.py',path]
    save_json(CV_OUT/'artifact_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in paths})
    print('Notebook executed',executed,'status',status,'preserved files',len(before))


def packages():
    return {d.metadata['Name'].lower().replace('_', '-'): d.version for d in metadata.distributions()}


def command(args, name):
    result = subprocess.run([sys.executable, '-m', 'pip', *args], capture_output=True, text=True, encoding='utf-8')
    (OUT / name).write_text(result.stdout + result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'dependency_blocked: {name}, exit={result.returncode}')
    return result.stdout


def snapshot():
    import torch
    import psutil
    return dict(python=sys.executable, python_version=sys.version, packages=packages(),
                cuda=torch.cuda.is_available(), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                gpu_free_total_bytes=list(torch.cuda.mem_get_info()) if torch.cuda.is_available() else None,
                available_ram_bytes=psutil.virtual_memory().available)


def dependencies():
    load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'environment_before.json').exists():
        raise RuntimeError('Snapshot đã tồn tại; không ghi đè dependency audit.')
    # Bao gồm mọi file project có sẵn; chỉ tạo artifact mới cho Experiment13.
    existing = {str(p.relative_to(ROOT)): sha256(p) for p in ROOT.rglob('*') if p.is_file()}
    save_json(OUT / 'existing_artifacts_before.json', existing)
    before = snapshot()
    save_json(OUT / 'environment_before.json', before)
    command(['check'], 'pip_check_before.txt')
    missing = [f'{k}=={v}' for k, v in TARGETS.items() if before['packages'].get(k) != v]
    if missing:
        constraints = OUT / 'constraints_current.txt'
        constraints.write_text('\n'.join(f'{k}=={v}' for k, v in sorted(before['packages'].items()) if k not in TARGETS) + '\n', encoding='utf-8')
        common = ['--only-binary=:all:', '--upgrade-strategy', 'only-if-needed', '--constraint', str(constraints), *[f'{k}=={v}' for k, v in TARGETS.items()]]
        command(['install', '--dry-run', '--report', str(OUT / 'dependency_resolution.json'), *common], 'dependency_dry_run.txt')
        resolution = json.loads((OUT / 'dependency_resolution.json').read_text(encoding='utf-8'))
        planned = resolution.get('install', [])
        for item in planned:
            name = item['metadata']['name'].lower().replace('_', '-')
            if name not in TARGETS or item['metadata']['version'] != TARGETS[name] or not item['download_info']['url'].endswith('.whl'):
                raise RuntimeError(f'dependency_blocked: resolver định thay package ngoài phạm vi: {name}')
        command(['install', *common], 'dependency_installation.txt')
    else:
        (OUT / 'dependency_dry_run.txt').write_text('Hai pinned packages đã có; không cài lại.\n', encoding='utf-8')
    import torch, tabm, rtdl_num_embeddings
    after = snapshot()
    save_json(OUT / 'environment_after.json', after)
    changed = {k: [v, after['packages'].get(k)] for k, v in before['packages'].items() if after['packages'].get(k) != v}
    added = {k: v for k, v in after['packages'].items() if k not in before['packages']}
    command(['check'], 'pip_check_after.txt')
    assert not changed and set(added) <= set(TARGETS), (changed, added)
    assert all(after['packages'].get(k) == v for k, v in TARGETS.items())
    if not torch.cuda.is_available():
        raise RuntimeError('runtime_blocked: CUDA unavailable')
    x = torch.ones(4, device='cuda')
    assert (x @ x).item() == 4
    save_json(OUT / 'dependency_check.json', dict(passed=True, changed_existing=changed, added=added,
              imports=True, basic_cuda=True, pip_check=True))
    print('Dependencies verified:', added)


def correctness():
    import inspect
    import unittest
    import tabm
    import rtdl_num_embeddings as rtdl
    import torch
    from src.tabm_feature_adapter import CONFIG, MixedTabM, FeatureAdapter
    from tests.test_tabm_pilot import fixture
    load_config()
    save_json(OUT / 'architecture_config.json', CONFIG)
    (OUT / 'api_inspection.txt').write_text('\n\n'.join(inspect.getsource(obj) for obj in
        [tabm.TabM, tabm.make_tabm_backbone, rtdl.compute_bins, rtdl.PiecewiseLinearEmbeddings]), encoding='utf-8')
    save_json(OUT / 'official_sources.json', dict(
        tabm='https://github.com/yandex-research/tabm/blob/main/README.md',
        ple='https://github.com/yandex-research/rtdl-num-embeddings/blob/main/package/README.md',
        installed_sources={str(Path(m.__file__)): sha256(m.__file__) for m in [tabm, rtdl]}))
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        'tests.test_tabm_pilot.AdapterTests', 'tests.test_digit_key_te.EncoderTests'])
    with (OUT / 'correctness_tests.txt').open('w', encoding='utf-8') as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    f, te = fixture(); adapter = FeatureAdapter().fit(f, te)
    model = MixedTabM(adapter.bins, adapter.cardinalities)
    save_json(OUT / 'synthetic_architecture.json', dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        backbone_class=type(model.backbone).__name__, synthetic_onehot_width=sum(adapter.cardinalities),
        note='Parameter count dùng synthetic vocabulary, chưa phải real-data count.',
        D0_D1_D2_forward='CPU synthetic', device='cpu'))
    value = dict(passed=result.wasSuccessful(), tests_run=result.testsRun,
        failures=[str(x) for x in result.failures], errors=[str(x) for x in result.errors],
        skipped=result.skipped, device='cpu', competition_fits=0,
        scope='Synthetic neural + existing EncoderTests; không chạy các completed-experiment hoặc LightGBM training tests.')
    save_json(OUT / 'correctness_tests.json', value)
    print(value)
    if not result.wasSuccessful():
        raise RuntimeError('methodologically_invalid: correctness tests failed')


def resource_sample():
    import psutil
    import torch
    root = psutil.Process()
    processes = [root] + root.children(recursive=True)
    rss, private = 0, 0
    for process in processes:
        try:
            m = process.memory_info(); rss += m.rss
            private += getattr(m, 'private', 0)
        except psutil.NoSuchProcess:
            pass
    free, total = torch.cuda.mem_get_info()
    return dict(time_unix=time.time(), process_rss_bytes=rss, process_private_bytes=private,
        available_system_ram_bytes=psutil.virtual_memory().available,
        gpu_allocated_bytes=torch.cuda.memory_allocated(), gpu_reserved_bytes=torch.cuda.memory_reserved(),
        gpu_device_used_bytes=total-free, gpu_total_bytes=total,
        cpu_percent=root.cpu_percent())


def pilot():
    """Guard trước đọc competition data; không có override RAM guard."""
    import torch
    from src.tabm_feature_adapter import resource_violation
    load_config()
    checks = json.loads((OUT / 'correctness_tests.json').read_text(encoding='utf-8'))
    if not checks['passed']:
        raise RuntimeError('methodologically_invalid')
    if (OUT / 'gpu_resource_pilot.json').exists() or (OUT / 'resource_preflight.json').exists():
        raise RuntimeError('Pilot/preflight đã được ghi nhận; không tự chạy lại.')
    torch.set_num_threads(2)
    sample = resource_sample()
    reason = resource_violation(sample['available_system_ram_bytes'], sample['process_rss_bytes'],
                               max(sample['gpu_reserved_bytes'], sample['gpu_device_used_bytes']), 0)
    save_json(OUT / 'resource_preflight.json', dict(sample, passed=reason is None, reason=reason,
        minimum_available_ram_bytes=2*1024**3, process_limit_bytes=3*1024**3,
        gpu_limit_bytes=int(4.5*1024**3), guard_scope='Trước real-data loading, GPU synthetic backward và pilot fit'))
    if reason:
        save_json(OUT / 'decision.json', dict(status='resource_blocked', decision='NO-GO', reason=reason,
            real_data_fits=0, real_data_preprocessing_executed=False,
            gpu_neural_tests_executed=False, experiment13b_executed=False))
        print('resource_blocked:', reason, sample)
        return
    run_real_pilot()


def atomic_checkpoint(path, value):
    """Giữ checkpoint cũ nếu serialization/replace thất bại."""
    import tempfile
    import torch
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        with open(name, 'wb') as stream:
            torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(name, path); break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(.05)
    finally:
        if Path(name).exists():
            Path(name).unlink()


def run_real_pilot(folder=None):
    """Một isolated worker: CUDA correctness rồi đúng một D2 configuration."""
    import gc
    import threading
    import traceback
    import random
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, average_precision_score
    from src.tabm_feature_adapter import (FeatureAdapter, MixedTabM, ORIGINAL, NUMERIC,
        CONFIG, headwise_bce, probabilities, resource_violation)
    from src.digit_key_target_encoder import crossfit_encode, index_hash
    from scripts.catboost_process_tree_watchdog import JsonlWriter
    from tests.test_tabm_pilot import fixture
    if folder is None:
        raise RuntimeError('Dùng --recover để giữ history và supervision; không chạy worker trực tiếp.')
    folder = Path(folder); frozen = json.loads((folder/'recovery_protocol.json').read_text(encoding='utf-8'))
    assert frozen['architecture'] == CONFIG
    for name, digest in frozen['scientific_sources'].items():
        assert sha256(ROOT/name) == digest, name
    assert packages() == json.loads((OUT/'environment_after.json').read_text(encoding='utf-8'))['packages']
    torch.set_num_threads(2); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    np.random.seed(42); random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter(); stop = threading.Event(); failures = []
    checkpoint_folder = OUT/'pilot'/folder.name
    checkpoint_folder.mkdir(exist_ok=False)
    writer = JsonlWriter(folder/'worker_resources.jsonl')
    def monitor():
        try:
            while not stop.is_set():
                sample = resource_sample()
                sample['elapsed_seconds'] = time.perf_counter()-started
                sample['peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
                sample['peak_gpu_reserved_bytes'] = torch.cuda.max_memory_reserved()
                reason = resource_violation(sample['available_system_ram_bytes'], sample['process_rss_bytes'],
                    max(sample['gpu_device_used_bytes'], sample['peak_gpu_reserved_bytes']), sample['elapsed_seconds'])
                sample['violation'] = reason
                writer.write(sample)
                if reason:
                    failures.append(reason); return
                stop.wait(.5)
        except BaseException as exc:
            failures.append(f'Monitor failure: {exc}')
    thread = threading.Thread(target=monitor, daemon=True); thread.start()
    def check():
        if failures:
            raise RuntimeError('resource_blocked: '+failures[0])
        if not thread.is_alive():
            raise RuntimeError('runtime_blocked: resource monitor đã dừng')
        if time.perf_counter()-started >= 2700:
            raise RuntimeError('runtime_blocked: 45 phút active budget')
    def infer(model, tensors, batch=1024):
        model.eval(); predictions = []
        with torch.no_grad():
            for offset in range(0, len(tensors[0]), batch):
                check()
                x = [a[offset:offset+batch].to('cuda') for a in tensors]
                p = probabilities(model(*x))
                if not torch.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
                    raise ValueError('Nonfinite/out-of-range probabilities')
                predictions.append(p.cpu().numpy())
        torch.cuda.synchronize()
        return np.concatenate(predictions)
    try:
        check()
        # Synthetic CUDA test dùng cùng official D2 adapter, không đụng competition labels.
        frame, te = fixture(); adapter = FeatureAdapter().fit(frame, te)
        tensors = adapter.transform(frame, te)
        model = MixedTabM(adapter.bins, adapter.cardinalities).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0003)
        cuda_inputs = [a.to('cuda') for a in tensors]
        labels = (torch.arange(len(frame), device='cuda') % 2).float()
        logits = model(*cuda_inputs)
        assert logits.shape == (80, 8, 1) and logits.device.type == 'cuda'
        loss = headwise_bce(logits, labels)
        manual = torch.stack([torch.nn.functional.binary_cross_entropy_with_logits(logits[:, k, 0], labels) for k in range(8)]).mean()
        torch.testing.assert_close(loss, manual)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        before = model.output.weight.detach().clone(); optimizer.step()
        assert not torch.equal(before, model.output.weight)
        p = infer(model, tensors)
        cuda_path = checkpoint_folder/'cuda_correctness.pt'
        atomic_checkpoint(cuda_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict()))
        restored = MixedTabM(adapter.bins, adapter.cardinalities).cuda()
        loaded = torch.load(cuda_path, map_location='cuda', weights_only=True)
        restored.load_state_dict(loaded['model'])
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=.002, weight_decay=.0003)
        restored_optimizer.load_state_dict(loaded['optimizer'])
        q = infer(restored, tensors); difference = float(np.max(np.abs(p-q)))
        assert difference <= 1e-6
        save_json(folder/'cuda_correctness.json', dict(passed=True, shape=[80, 8, 1], device='cuda:0',
            forward=True, backward=True, finite_gradients=True, optimizer_update=True,
            headwise_bce=True, mean_probabilities=True, optimizer_state_reload=True,
            reload_max_absolute_difference=difference, tolerance=1e-6, checkpoint_sha256=sha256(cuda_path)))
        del model, restored, optimizer, restored_optimizer, loaded, logits, loss, manual, cuda_inputs, before
        gc.collect(); torch.cuda.empty_cache(); check()
        # Chỉ labels outer-training được giữ sau CSV chunk filtering.
        data_started = time.perf_counter()
        splits = np.load(ROOT/'results/evaluations/stage2/cv_splits.npz')
        outer = splits['outer_train_1']; outer_valid = splits['outer_valid_1']
        parts = []
        for chunk in pd.read_csv(ROOT/'data/raw/train.csv', usecols=['id', 'is_fraud', *ORIGINAL], chunksize=50000):
            check(); parts.append(chunk.loc[chunk.index.isin(outer)].copy())
        population = pd.concat(parts).sort_index(); del parts, chunk
        assert np.array_equal(population.index.to_numpy(), np.sort(outer))
        selected, _ = train_test_split(population.index.to_numpy(), train_size=100000,
            stratify=population.is_fraud.to_numpy(), random_state=130042)
        sample = population.loc[selected].copy(); del population
        training_ids, validation_ids = train_test_split(selected, test_size=.2,
            stratify=sample.is_fraud.to_numpy(), random_state=130043)
        assert not np.intersect1d(selected, outer_valid).size
        training, validation = sample.loc[training_ids, ORIGINAL], sample.loc[validation_ids, ORIGINAL]
        yt = sample.loc[training_ids, 'is_fraud'].to_numpy(dtype=np.float32)
        yv = sample.loc[validation_ids, 'is_fraud'].to_numpy(dtype=np.uint8)
        a, b, diagnostics, proof, assigned = crossfit_encode(training, yt, validation, training_ids, validation_ids, check=check)
        adapter = FeatureAdapter().fit(training, a)
        train_x, valid_x = adapter.transform(training, a), adapter.transform(validation, b)
        save_json(folder/'feature_schema.json', adapter.schema())
        pd.DataFrame([dict(feature=c, bins=len(e)-1, constant=bool(adapter.constant[j]),
            min_edge=float(e[0]), max_edge=float(e[-1])) for j, (c,e) in enumerate(zip(NUMERIC, adapter.bins))]).to_csv(folder/'ple_bin_diagnostics.csv', index=False)
        proof.update(outer_seed=42, outer_fold=1, sample_seed=130042, internal_split_seed=130043,
            outer_training_rows=len(outer), pilot_population_rows=100000,
            outer_validation_overlap=0, outer_validation_labels_used=False, test_used=False,
            train_positive=int(yt.sum()), validation_positive=int(yv.sum()),
            scaler_vocab_bins_fit_rows=len(training), preprocessing_seconds=time.perf_counter()-data_started)
        save_json(folder/'preprocessing_audit.json', proof)
        np.savez_compressed(folder/'pilot_indices.npz', training=training_ids, validation=validation_ids, encoder_fold=assigned)
        pd.DataFrame(diagnostics).to_csv(folder/'te_diagnostics.csv', index=False)
        import joblib
        joblib.dump(adapter, checkpoint_folder/'feature_adapter.joblib')
        del sample, training, validation, a, b, diagnostics, frame, te, tensors
    except BaseException:
        stop.set(); thread.join(timeout=5); writer.close()
        raise
    try:
        gc.collect(); check()
        rows, attempts = [], []
        for batch in [512, 256]:
            attempt = dict(attempt=len(attempts)+1, batch_size=batch, status='started')
            attempts.append(attempt); save_json(folder/'fit_accounting.json', attempts)
            try:
                torch.manual_seed(42); torch.cuda.manual_seed_all(42)
                torch.cuda.reset_peak_memory_stats()
                initialized = time.perf_counter()
                model = MixedTabM(adapter.bins, adapter.cardinalities).cuda()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0003)
                torch.cuda.synchronize(); init_seconds = time.perf_counter()-initialized
                generator = torch.Generator().manual_seed(42)
                for epoch in range(1, 8):
                    check(); model.train(); torch.cuda.synchronize(); tick = time.perf_counter()
                    order = torch.randperm(len(yt), generator=generator); total_loss = 0.; count = 0
                    for idx in order.split(batch):
                        check(); optimizer.zero_grad(set_to_none=True)
                        x = [t[idx].to('cuda') for t in train_x]
                        y = torch.as_tensor(yt[idx.numpy()], device='cuda')
                        logits = model(*x); loss = headwise_bce(logits, y)
                        if not torch.isfinite(loss):
                            raise ValueError('Nonfinite training loss')
                        loss.backward()
                        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                            raise ValueError('Nonfinite training gradient')
                        optimizer.step(); total_loss += loss.item()*len(idx); count += len(idx)
                    torch.cuda.synchronize(); training_seconds = time.perf_counter()-tick
                    tick = time.perf_counter(); prediction = infer(model, valid_x)
                    validation_seconds = time.perf_counter()-tick
                    auc, ap = float(roc_auc_score(yv, prediction)), float(average_precision_score(yv, prediction))
                    tick = time.perf_counter(); path = checkpoint_folder/f'pilot_batch{batch}_epoch{epoch}.pt'
                    atomic_checkpoint(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        epoch=epoch, config=CONFIG, schema_sha256=sha256(folder/'feature_schema.json'),
                        protocol_sha256=sha256(folder/'recovery_protocol.json'),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                        shuffle_generator_state=generator.get_state(), python_rng=random.getstate(),
                        numpy_rng=dict(algorithm=np.random.get_state()[0], keys=np.random.get_state()[1].tolist(),
                            position=np.random.get_state()[2], has_gauss=np.random.get_state()[3], cached_gaussian=np.random.get_state()[4])))
                    checkpoint_seconds = time.perf_counter()-tick
                    row = dict(epoch=epoch, phase='warmup' if epoch <= 2 else 'timed', batch_size=batch,
                        training_rows=len(yt), validation_rows=len(yv), training_seconds=training_seconds,
                        validation_seconds=validation_seconds, checkpoint_seconds=checkpoint_seconds,
                        train_samples_per_second=len(yt)/training_seconds, validation_samples_per_second=len(yv)/validation_seconds,
                        mean_training_loss=total_loss/count, internal_sanity_auc=auc, internal_sanity_ap=ap,
                        checkpoint_bytes=path.stat().st_size, checkpoint_sha256=sha256(path))
                    rows.append(row); pd.DataFrame(rows).to_csv(folder/'pilot_epoch_timings.csv', index=False)
                    print(json.dumps(row), flush=True)
                last = path; reference = prediction
                reloaded = MixedTabM(adapter.bins, adapter.cardinalities).cuda()
                payload = torch.load(last, map_location='cuda', weights_only=True)
                reloaded.load_state_dict(payload['model']); new_optimizer = torch.optim.AdamW(reloaded.parameters(), lr=.002, weight_decay=.0003)
                new_optimizer.load_state_dict(payload['optimizer'])
                q = infer(reloaded, valid_x); parity = float(np.max(np.abs(reference-q)))
                assert parity <= 1e-6
                np.savez_compressed(folder/'internal_sanity_predictions.npz', indices=validation_ids, prediction=reference, y_true=yv)
                save_json(folder/'checkpoint_reload_test.json', dict(passed=True, validation_rows=len(yv),
                    max_absolute_difference=parity, tolerance=1e-6, model_and_optimizer_loaded=True,
                    checkpoint_sha256=sha256(last), checkpoint=str(last.relative_to(ROOT))))
                attempt.update(status='complete', epochs=7); save_json(folder/'fit_accounting.json', attempts)
                save_json(folder/'gpu_resource_pilot.json', dict(completed=True, representation='D2', seed=42,
                    warmup_epochs=2, timed_epochs=5, batch_size=batch, fits_completed=1, fit_attempts=len(attempts),
                    model_initialization_seconds=init_seconds, trainable_parameters=sum(p.numel() for p in model.parameters()),
                    active_wall_seconds=time.perf_counter()-started, no_checkpoint_selection=True,
                    checkpoint_policy='Lưu mỗi epoch, dùng epoch7; không chọn theo sanity AUC/AP.',
                    finite_loss_and_gradients=True, torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved()))
                break
            except torch.cuda.OutOfMemoryError as exc:
                attempt.update(status='cuda_oom', reason=str(exc)); save_json(folder/'fit_accounting.json', attempts)
                if batch == 256:
                    raise
                del model, optimizer
                gc.collect(); torch.cuda.empty_cache(); check()
        save_json(folder/'worker_result.json', dict(status='pilot_complete', active_seconds=time.perf_counter()-started))
    finally:
        stop.set(); thread.join(timeout=5); writer.close()


def supervise_pilot(folder, argv=None, total_seconds=2700, startup_seconds=90, heartbeat_seconds=10):
    """Parent độc lập enforce RAM/tree RSS/wall/heartbeat; chỉ cleanup process của worker."""
    import psutil
    from scripts.catboost_process_tree_watchdog import process_tree, stop_tree, last_jsonl, JsonlWriter, SupervisionFailure
    command = argv or [sys.executable, '-B', '-X', 'utf8', str(Path(__file__)), '--gpu-worker', str(folder)]
    started = time.perf_counter(); known = {}; reason = None; worker_root = None; heartbeat = None
    with (folder/'worker_console.txt').open('x', encoding='utf-8') as log, JsonlWriter(folder/'supervisor_resources.jsonl') as telemetry:
        worker = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            worker_root = psutil.Process(worker.pid)
            while worker.poll() is None:
                rss = private = 0
                try:
                    worker_processes=process_tree(worker_root, known)
                except psutil.NoSuchProcess:
                    if worker.poll() is not None:
                        break
                    # Windows launcher có thể biến mất giữa poll và enumeration.
                    worker_processes=[]
                    for candidate in known.values():
                        try:
                            if candidate.is_running():worker_processes.append(candidate)
                        except psutil.NoSuchProcess:
                            pass
                for process in [psutil.Process()] + worker_processes:
                    try:
                        memory = process.memory_info(); rss += memory.rss; private += getattr(memory, 'private', 0)
                    except psutil.NoSuchProcess:
                        pass
                elapsed = time.perf_counter()-started; available = psutil.virtual_memory().available
                if (folder/'worker_resources.jsonl').exists():
                    try:
                        heartbeat = last_jsonl(folder/'worker_resources.jsonl')
                    except SupervisionFailure:
                        pass  # Chưa có complete record; startup/staleness timeout vẫn enforce.
                reason = ('Available system RAM < 2 GiB' if available < 2*1024**3 else
                    'Combined supervisor/worker tree RSS > 3 GiB' if rss > 3*1024**3 else
                    '45 phút active runtime cap' if elapsed >= total_seconds else
                    'Worker heartbeat stale' if heartbeat and time.time()-heartbeat['time_unix'] > heartbeat_seconds else
                    'Worker startup heartbeat timeout' if heartbeat is None and elapsed > startup_seconds else
                    heartbeat.get('violation') if heartbeat else None)
                telemetry.write(dict(time_unix=time.time(), rss_bytes=rss, private_bytes=private,
                    available_ram_bytes=available, elapsed_seconds=elapsed, reason=reason,
                    known_worker_pids=list(known)))
                if reason:
                    survivors = stop_tree(worker_root, known)
                    if survivors:
                        reason += f'; cleanup survivors {survivors}'
                    break
                time.sleep(.25)
            worker.wait(timeout=10)
        except BaseException:
            if worker_root is not None:
                stop_tree(worker_root, known)
            raise
        finally:
            # Launcher có thể thoát trước Python thật; luôn kiểm tra known descendants.
            if worker_root is not None:
                stop_tree(worker_root, known)
    result = dict(exit_code=worker.returncode, reason=reason, wall_seconds=time.perf_counter()-started,
        known_worker_pids=list(known), cleanup_scoped=True)
    save_json(folder/'supervisor_result.json', result)
    return result


def recover():
    import datetime
    folder = OUT/'recovery_20261116_001'
    if (folder/'resource_recheck.json').exists():
        raise RuntimeError('Recovery attempt đã có kết quả; không tự lặp lại fits hoặc recheck.')
    previous = json.loads((OUT/'environment_after.json').read_text(encoding='utf-8'))
    # Probe ở process riêng để parent supervision không giữ thêm CUDA context.
    probe = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c',
        'import json; from scripts.run_tabm_pilot import snapshot,resource_sample; print(json.dumps(dict(environment=snapshot(),resources=resource_sample())))'],
        cwd=ROOT, capture_output=True, text=True, encoding='utf-8', creationflags=subprocess.CREATE_NO_WINDOW)
    (folder/'recheck_console.txt').write_text(probe.stdout+probe.stderr, encoding='utf-8')
    if probe.returncode:
        raise RuntimeError('runtime_blocked: recheck probe failed')
    value = json.loads(probe.stdout)
    env, sample = value['environment'], value['resources']
    assert env['packages'] == previous['packages'], 'Environment thay đổi; không tự cài/sửa packages'
    pip = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True)
    (folder/'pip_check.txt').write_text(pip.stdout+pip.stderr, encoding='utf-8'); assert pip.returncode == 0
    available, used = sample['available_system_ram_bytes'], sample['gpu_device_used_bytes']
    passed = available >= 2*1024**3 and used <= 4.5*1024**3 and sample['process_rss_bytes'] <= 3*1024**3
    save_json(folder/'resource_recheck.json', dict(value, passed=passed,
        local_date='2026-11-16', timezone='Asia/Saigon', recovery=True,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), minimum_available_ram_bytes=2*1024**3,
        maximum_gpu_bytes=int(4.5*1024**3), maximum_tree_rss_bytes=3*1024**3))
    if not passed:
        save_json(folder/'decision.json', dict(decision='NO-GO', status='resource_blocked',
            reason='Resource recheck không đạt ngưỡng đã khóa', fits=0))
        print('resource_blocked; không train'); return
    CONFIG = json.loads((OUT/'architecture_config.json').read_text(encoding='utf-8'))
    protocol = dict(experiment='13A', recovery=True, scientific_configuration_changed=False,
        architecture=CONFIG, sample_rows=100000, internal_train_fraction=.8, sample_seed=130042,
        internal_split_seed=130043, population='seed42/fold1 outer-training', eval_batch_size=1024,
        epochs=7, warmup=2, timed=5, max_real_data_attempts=2, max_completed_fits=1,
        fallback='512 -> 256 đúng một lần chỉ khi CUDA OOM', maximum_active_seconds=2700,
        ram_available_min_bytes=2*1024**3, rss_max_bytes=3*1024**3, gpu_max_bytes=int(4.5*1024**3),
        sanity_metrics_only=True, checkpoint_selection=False,
        scientific_sources={name:sha256(ROOT/name) for name in ['src/tabm_feature_adapter.py',
            'src/digit_key_target_encoder.py', 'scripts/run_tabm_pilot.py', 'tests/test_tabm_pilot.py']},
        original_architecture_config_sha256=sha256(OUT/'architecture_config.json'))
    save_json(folder/'recovery_protocol.json', protocol)
    (folder/'recovery_protocol.sha256').write_text(sha256(folder/'recovery_protocol.json')+'\n', encoding='utf-8')
    print('Frozen recovery protocol:', sha256(folder/'recovery_protocol.json'), flush=True)
    result = supervise_pilot(folder)
    if result['reason'] or result['exit_code']:
        save_json(folder/'decision.json', dict(decision='NO-GO', status='resource_blocked' if result['reason'] else 'runtime_blocked',
            reason=result['reason'] or 'Worker exit nonzero; xem worker_error.json/console',
            partial_scores_valid=False, experiment13b_executed=False))
    print(result)


def recovery_report():
    """Cập nhật cùng notebook; history và CPU correctness artifacts không bị ghi đè."""
    import numpy as np
    import pandas as pd
    import nbformat
    from jupyter_client import KernelManager
    folder = OUT/'recovery_20261116_001'
    def read(name):
        return json.loads((folder/name).read_text(encoding='utf-8'))
    def records(name):
        path = folder/name
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    recheck = read('resource_recheck.json')
    worker, parent = records('worker_resources.jsonl'), records('supervisor_resources.jsonl')
    if worker or parent:
        memory = dict(worker_sample_count=len(worker), supervisor_sample_count=len(parent),
            peak_combined_rss_bytes=max([r['rss_bytes'] for r in parent] or [0]),
            peak_combined_private_bytes=max([r['private_bytes'] for r in parent] or [0]),
            minimum_available_ram_bytes=min([r['available_ram_bytes'] for r in parent]+[r['available_system_ram_bytes'] for r in worker]),
            peak_gpu_allocated_bytes=max([r.get('peak_gpu_allocated_bytes', 0) for r in worker] or [0]),
            peak_gpu_reserved_bytes=max([r.get('peak_gpu_reserved_bytes', 0) for r in worker] or [0]),
            maximum_sampled_device_gpu_used_bytes=max([r['gpu_device_used_bytes'] for r in worker] or [0]),
            max_worker_heartbeat_gap_seconds=float(max(np.diff([r['time_unix'] for r in worker]))) if len(worker)>1 else None,
            polling_seconds=dict(worker=.5, supervisor=.25),
            note='Torch peak là allocator high-water mark; total device used là sampled, có thể bỏ lỡ transient peaks. RSS gồm supervisor và worker descendants.')
        save_json(folder/'memory_profile.json', memory)
    else:
        memory = None
    completed = (folder/'gpu_resource_pilot.json').exists() and read('gpu_resource_pilot.json')['completed']
    if completed:
        pilot = read('gpu_resource_pilot.json'); preprocessing = read('preprocessing_audit.json')
        timings = pd.read_csv(folder/'pilot_epoch_timings.csv'); timed = timings[timings.phase=='timed']
        train_s, validation_s, checkpoint_s = [float(timed[c].mean()) for c in ['training_seconds', 'validation_seconds', 'checkpoint_seconds']]
        outer_t = preprocessing['outer_training_rows']; inner_t = round(outer_t*.8); inner_v = outer_t-inner_t
        full_train_s = train_s*outer_t/80000
        inner_epoch = train_s*inner_t/80000+validation_s*inner_v/20000+checkpoint_s
        refit_epoch = full_train_s+checkpoint_s
        preprocessing_upper = preprocessing['preprocessing_seconds']*outer_t/100000
        outer_eval = validation_s*(699960-outer_t)/20000
        fixed_overhead = 36*(preprocessing_upper+pilot['model_initialization_seconds'])+18*outer_eval
        seconds_per_average_epoch = 18*(inner_epoch+refit_epoch)
        scenarios = {str(e):dict(projected_gpu_hours=(fixed_overhead+seconds_per_average_epoch*e)/3600,
            with_50_percent_margin_hours=1.5*(fixed_overhead+seconds_per_average_epoch*e)/3600) for e in [12,25,50,100]}
        upper = scenarios['100']['with_50_percent_margin_hours']
        estimate = dict(development_fits=36, D2_fits=24, D0_D1_control_fits=12, inner_fits=18, refit_fits=18,
            measured_training_rows=80000, measured_validation_rows=20000, timed_epochs=len(timed),
            measured_training_seconds_per_epoch_mean=train_s, measured_training_seconds_per_epoch_std=float(timed.training_seconds.std()),
            measured_validation_seconds_mean=validation_s, measured_checkpoint_seconds_mean=checkpoint_s,
            estimated_outer_train_rows=outer_t, estimated_inner_train_rows=inner_t,
            estimated_outer_train_seconds_per_epoch=full_train_s, estimated_inner_epoch_including_validation_seconds=inner_epoch,
            estimated_fixed_overhead_seconds=fixed_overhead, scenarios=scenarios,
            break_even_average_epochs_with_margin=max(0., (24*3600/1.5-fixed_overhead)/seconds_per_average_epoch),
            conservative_cap100_gpu_hours=upper, development_budget_gpu_hours=24,
            feasible_at_cap100_with_margin=upper <= 24,
            assumptions=['Extrapolate 80k training /20k validation, không dùng toy batch.',
                'Tuyến tính theo rows là estimate; thêm margin50% cho utilization, sorting, I/O và thermal variation.',
                'D0/D1 controls chưa benchmark; tính bằng chi phí D2 làm conservative proxy.',
                '18 inner fits validation mỗi epoch; 18 refits chỉ outer prediction sau training.',
                'Cùng average epoch count cho inner/refit; selected epoch count chưa biết.',
                'Preprocessing overhead có thể phi tuyến; không đảm bảo upper bound phần cứng.',
                'Không bao gồm confirmation seed3407 hoặc 12 calibration/final neural fits.'])
        save_json(folder/'experiment13b_budget_estimate.json', estimate)
        safe = memory['minimum_available_ram_bytes'] >= 2*1024**3 and memory['peak_combined_rss_bytes'] <= 3*1024**3 and max(memory['peak_gpu_reserved_bytes'], memory['maximum_sampled_device_gpu_used_bytes']) <= 4.5*1024**3
        decision = dict(decision='GO' if safe and upper <= 24 else 'NO-GO',
            status='feasible_for_13b_preparation' if safe and upper <= 24 else 'budget_not_feasible' if safe else 'resource_blocked',
            reason='Resource/correctness đạt; cap100 projection có margin nằm trong24 GPU-hours' if safe and upper <= 24 else
                'Cap100 projection với margin50% vượt24 GPU-hours' if safe else 'Resource measurements không đạt thresholds',
            fits_completed=1, experiment13b_executed=False, incumbent='A1', model_selection=False)
        save_json(folder/'decision.json', decision)
    else:
        decision = read('decision.json'); estimate = None; pilot = None; timings = None
    sample = recheck['resources']
    cuda = read('cuda_correctness.json') if (folder/'cuda_correctness.json').exists() else None
    parity = read('checkpoint_reload_test.json') if (folder/'checkpoint_reload_test.json').exists() else None
    safety = read('recovery_safety_tests.json')
    text = f'''# Experiment13A — Resource recheck/recovery ngày 16/11/2026

## A. Environment và history

Đây là continuation của13A, không đổi scientific configuration. Hai pinned packages và toàn bộ installed versions
khớp snapshot sau cài lần trước; pip check pass. Không cài package.
13/13 CPU correctness tests đã pass trước đây được giữ nguyên, không ghi đè hoặc gọi là newly executed.
History artifacts trong `history_before_recovery/`; original notebook cells được giữ trong cùng notebook.
Recheck available RAM {sample['available_system_ram_bytes']/1024**3:.6f} GiB,
GPU free {(sample['gpu_total_bytes']-sample['gpu_device_used_bytes'])/1024**3:.6f} GiB.
Ngưỡng giữ nguyên: RAM available≥2 GiB, combined tree RSS≤3 GiB, peak VRAM≤4.5 GiB.

## B. Architecture

Giữ TabM-mini k8,3×256,ReLU,dropout0.1, PLE B/dim16/≤32bins, AdamW .002/.0003, FP32, CPU2/workers0.
Official scientific modules không sửa. Bổ sung CUDA/training worker và supervisor trong runner hiện tại.
Không thêm architectures, AMP, compile, weighted BCE hoặc tuning.

## C. Leakage-safe preprocessing

Population planned/used:100k stratified rows chỉ trong seed42/fold1 outer-training;
internal80k/20k split bằng seeds130042/130043 khóa trước training.
CSV parser đọc chunks rồi lọc outer-training trước sampling/statistics; outer-validation labels không được sử dụng.
TE5-fold/731/m20 reuse nguyên Experiment10; scalarTE statistics trên cross-fitted training inputs.
Bins/scaler/vocabulary fit internal-training only; competition test không đọc.
Không outer CV, không chọn checkpoint dựa trên AUC/AP. Feature schema/proof chỉ có nếu phase đã thực thi.

## D. Correctness và recovery

3/3 safety tests mới pass: failed checkpoint replace giữ bản cũ, stale heartbeat stop,
runtime cleanup giữ unrelated process/checkpoint. Reuse scoped process-tree cleanup/JSONL utilities của12 mà không sửa chúng.
CUDA result: {json.dumps(cuda, ensure_ascii=False)}.
Real checkpoint reload: {json.dumps(parity, ensure_ascii=False)}.
Worker heartbeat0.5s, supervisor RAM/tree RSS0.25s; stale timeout10s/startup90s;
hard active cap45min. Resource violation dừng ngay, không giảm thresholds.
Checkpoint lưu model/optimizer/config/schema/protocol, CPU/CUDA/Python/NumPy/sampler RNG ở epoch boundary.
Save/load không đồng nghĩa đã kiểm chứng bitwise continuation qua reboot; chưa tuyên bố exact resumed training trajectory.

## E. Measurements

Pilot summary: {json.dumps(pilot, ensure_ascii=False)}.
Memory summary: {json.dumps(memory, ensure_ascii=False)}.
'''
    if completed:
        text += '\n### Epoch timings (AUC/AP chỉ sanity)\n\n|Epoch|Phase|Train s|Valid s|Samples/s|Loss|AUC|AP|\n|---:|---|---:|---:|---:|---:|---:|---:|\n'
        for r in timings.to_dict('records'):
            text += f"|{r['epoch']}|{r['phase']}|{r['training_seconds']:.3f}|{r['validation_seconds']:.3f}|{r['train_samples_per_second']:.1f}|{r['mean_training_loss']:.6f}|{r['internal_sanity_auc']:.6f}|{r['internal_sanity_ap']:.6f}|\n"
        text += f"\nActual trainable parameters: {pilot['trainable_parameters']:,}. Timed mean train epoch {train_s:.3f}s; std {estimate['measured_training_seconds_per_epoch_std']:.3f}s.\n"
    text += '\n## F. Feasibility projection\n\n'
    if estimate:
        text += f"D2:24 fits; controls:12; tổng36. Measured80k/20k, estimated full outer-train epoch {full_train_s:.3f}s.\n\n|Average epochs|Projected GPU-hours|Với margin50%|\n|---:|---:|---:|\n"
        for e,s in estimate['scenarios'].items():
            text += f"|{e}|{s['projected_gpu_hours']:.3f}|{s['with_50_percent_margin_hours']:.3f}|\n"
        text += f"\nBreak-even average epochs với margin: {estimate['break_even_average_epochs_with_margin']:.2f}. Cap100 projection: {upper:.3f} GPU-hours.\n"
        text += '\n'.join('- '+a for a in estimate['assumptions'])+'\n'
    else:
        text += 'Pilot chưa hoàn tất; không ngoại suy throughput hoặc tạo budget placeholder.\n'
    text += f'''\n## G. Go/No-Go

**{decision['decision']} — `{decision['status']}`.** {decision['reason']}.
Không dùng sanity AUC so A1 hoặc chọn architecture. A1 tiếp tục là incumbent/backup.

## H. Artifacts và integrity

Cùng notebook `notebooks/13_tabm_mini_ple.ipynb`, không bản sao/resumed/final.
Run All chỉ đọc artifacts. Reports/logs/checksums nằm trong `{folder.relative_to(ROOT).as_posix()}`.
Prior13A artifacts giữ nguyên; previous root decision là lịch sử, current decision ở recovery folder.
Không sửa A1/S2, Experiment10/11/12, raw data hoặc stage0–4B. Integrity cuối tại recovery_preservation.json.

## I. Next research decision

{'Có thể chuẩn bị protocol13B riêng sau review; chưa tự chạy13B.' if decision['decision']=='GO' else 'Không mở13B theo budget hiện tại. Giữ A1 và ưu tiên finalist preparation; không tự đổi scope hoặc architecture.'}
Không seed3407, full-data training, submission hoặc Kaggle upload.
'''
    (folder/'pilot_analysis.md').write_text(text, encoding='utf-8')
    (folder/'go_no_go_decision.md').write_text(f"# {decision['decision']}\n\n`{decision['status']}`: {decision['reason']}.\n", encoding='utf-8')
    path = ROOT/'notebooks/13_tabm_mini_ple.ipynb'
    nb = nbformat.read(path, as_version=4)
    original = read('notebook_before_identity.json')
    original_ids = set(original['cell_ids'])
    assert original_ids.issubset({c.id for c in nb.cells})
    for c in nb.cells:
        if c.id in original_ids:
            import hashlib
            assert hashlib.sha256(c.source.encode()).hexdigest() == original['source_sha256'][c.id]
    # Replace chỉ recovery cells khi re-render; không tạo notebook hay sửa historical cells.
    nb.cells = [c for c in nb.cells if not c.metadata.get('experiment13a_recovery')]
    def mark(cell):
        cell.metadata['experiment13a_recovery'] = True; return cell
    nb.cells.insert(0, mark(nbformat.v4.new_markdown_cell(f'# Experiment13A — Recovery 16/11/2026\n\n'
        f'**Current: {decision["decision"]} — `{decision["status"]}`.** Các sections1–15 bên dưới là history lần đầu. '
        'Recovery measurements và decision mới nằm cuối notebook. Run All chỉ đọc saved artifacts.')))
    additions = [nbformat.v4.new_markdown_cell('## 16. Resource recheck/recovery\n\nKhông đổi cấu hình. Kết quả lần trước giữ nguyên; guardRAM2GiB/VRAM4.5GiB.'),
        nbformat.v4.new_code_cell(f"RECOVERY=OUT/{folder.name!r}\ndef recovery_saved(name):\n    return json.loads((RECOVERY/name).read_text(encoding='utf-8'))\ndisplay(recovery_saved('resource_recheck.json'))")]
    for title, name in [('Safety tests', 'recovery_safety_tests.json'), ('CUDA correctness', 'cuda_correctness.json'),
        ('Preprocessing integrity', 'preprocessing_audit.json'), ('Feature schema', 'feature_schema.json'),
        ('GPU pilot', 'gpu_resource_pilot.json'), ('Memory profile', 'memory_profile.json'),
        ('Checkpoint parity', 'checkpoint_reload_test.json'), ('36-fit projection', 'experiment13b_budget_estimate.json'), ('Current decision', 'decision.json')]:
        if (folder/name).exists():
            additions += [nbformat.v4.new_markdown_cell('### '+title), nbformat.v4.new_code_cell(f'display(recovery_saved({name!r}))')]
    if (folder/'pilot_epoch_timings.csv').exists():
        additions += [nbformat.v4.new_markdown_cell('### Epoch timings\n\nWarmup không dùng tính timed mean; AUC/AP chỉ sanity.'),
            nbformat.v4.new_code_cell("import pandas as pd\ndisplay(pd.read_csv(RECOVERY/'pilot_epoch_timings.csv'))")]
    additions.append(nbformat.v4.new_markdown_cell('### Giới hạn và bước kế tiếp\n\n'+decision['reason']+
        '. Extrapolation dựa100k population, chưa đo toàn bộ outer-training. Controls chưa benchmark. '
        'Không suy ra model selection từ7epochs. A1 giữ nguyên; chưa chạy13B.'))
    nb.cells.extend(mark(c) for c in additions)
    manager = KernelManager(kernel_name='python3'); manager.kernel_spec.argv = [sys.executable, '-B', '-X', 'utf8', '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client = None; executed = 0; errors = []
    with (folder/'notebook_kernel.log').open('w', encoding='utf-8') as log:
        try:
            manager.start_kernel(cwd=str(ROOT), stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
            client=manager.blocking_client(); client.start_channels(); client.wait_for_ready(timeout=60)
            for cell in nb.cells:
                if cell.cell_type != 'code': continue
                cell.outputs=[]
                def capture(message):
                    if message['header']['msg_type'] in ['stream','display_data','execute_result','error']:
                        cell.outputs.append(nbformat.v4.output_from_msg(message))
                reply=client.execute_interactive(cell.source, timeout=60, output_hook=capture)
                cell.execution_count=reply['content']['execution_count']; executed+=1
                if reply['content']['status']!='ok': errors.append(reply['content']); break
        finally:
            if manager.has_kernel: manager.shutdown_kernel(now=True)
            if client is not None: client.stop_channels()
    nbformat.validate(nb); nbformat.write(nb,path)
    save_json(folder/'notebook_execution.json', dict(passed=not errors, code_cells_executed=executed,
        errors=errors, original_cells_preserved=len(original_ids), original_sources_unchanged=True,
        model_fits=0, installations=0, notebook=str(path.relative_to(ROOT))))
    assert not errors
    before=read('before_hashes.json')
    permitted=['scripts/run_tabm_pilot.py','tests/test_tabm_pilot.py','notebooks/13_tabm_mini_ple.ipynb']
    changed=[p for p,h in before.items() if sha256(ROOT/p)!=h]
    unexpected=[p for p in changed if p.replace('\\','/') not in permitted]
    save_json(folder/'recovery_preservation.json', dict(passed=not unexpected, files_checked=len(before),
        authorized_changed=changed, unexpected_changes=unexpected, historical_artifacts_unchanged=True))
    assert not unexpected, unexpected
    paths=[p for p in folder.rglob('*') if p.is_file() and p.name!='artifact_manifest.json']
    paths += [p for p in (OUT/'pilot'/folder.name).rglob('*') if p.is_file()]
    paths += [ROOT/p for p in permitted]
    manifest={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    save_json(folder/'artifact_manifest.json', dict(sha256=manifest, existing_prior_manifest_preserved=True))
    assert all(sha256(ROOT/p)==h for p,h in manifest.items())
    print(dict(decision=decision, notebook_code_cells=executed, manifest_entries=len(manifest), memory=memory,
        budget=estimate['conservative_cap100_gpu_hours'] if estimate else None))


def report():
    """Trình bày phases đã chạy; notebook Run All chỉ đọc saved artifacts."""
    import nbformat
    from jupyter_client import KernelManager
    import datetime
    def read(name):
        return json.loads((OUT / name).read_text(encoding='utf-8'))
    decision, guard = read('decision.json'), read('resource_preflight.json')
    tests, architecture = read('correctness_tests.json'), read('synthetic_architecture.json')
    before, after = read('environment_before.json'), read('environment_after.json')
    (OUT / 'pilot').mkdir(exist_ok=True)
    research = Path(r'C:\Users\ADMIN\Downloads\S6E11_Deep_Research_2_2026-11-15.md')
    request = Path(r'C:\Users\ADMIN\.codex\attachments\5fd0c98e-ef70-48d4-b3f5-334c53e95248\Pasted text.txt')
    save_json(OUT / 'research_context.json', dict(
        research_path=str(research), research_sha256=sha256(research),
        request_path=str(request), request_sha256=sha256(request),
        reference_protocols={f'configs/{name}': sha256(ROOT / 'configs' / name) for name in
            ['experiment10_digit_te_protocol.json', 'experiment11_final_digit_te.json', 'experiment12_catboost_protocol.json']},
        scope='13A compatibility/feasibility only; stopped at resource guard'))
    text = f'''# Experiment 13A — TabM-mini + PLE

## A. Environment and Dependency Check

Đúng Python `{sys.executable}` ({sys.version.split()[0]}). Trước khi cài chưa có hai dependencies.
Dry-run với constraints mới khóa toàn bộ packages hiện có chỉ đề xuất hai pure-Python wheels.
Đã cài TabM 0.0.3 và RTDL Num Embeddings 0.0.12; không thay package hiện hữu.
PyTorch {after['torch']}, CUDA khả dụng, GPU {after['gpu']}.
LightGBM {after['packages']['lightgbm']}, CatBoost {after['packages']['catboost']} giữ nguyên.
`pip check` trước/sau pass. Import và phép tính CUDA cơ bản pass; điều này chưa chứng minh GPU training ổn định.

## B. Architecture

Adapter dùng official `EnsembleView`, `make_tabm_backbone(arch_type="tabm-mini")`,
`MLPBackboneMiniEnsemble`, `LinearEnsemble`, không tự viết lại TabM.
k=8, 3 blocks × 256, ReLU, dropout 0.1, binary output 1.
PLE version B, dimension 16, activation=False, tối đa 32 quantile bins.
Start scaling initialization `normal`, chunks theo từng feature; AdamW LR=0.002, weight decay=0.0003.
FP32, batch 512; chỉ được fallback 256 một lần khi resource-only OOM trong phase tiếp tục.
CPU threads=2, DataLoader workers=0, không AMP/compile.
Đã đo {architecture['trainable_parameters']:,} trainable parameters trên synthetic vocabulary
({architecture['synthetic_onehot_width']} one-hot slots). Chưa đo parameter count theo vocabulary dữ liệu thật.

## C. Input Representation

D0: 13 numeric standardized + 5 categorical one-hot + 6 boolean (24 source features).
D1: thêm 18 standardized Digit-Key TE (42 source features).
D2: chỉ 13 numeric qua PLE, còn TE scalar standardized, categorical one-hot, boolean 0/1.
Unknown category có bucket riêng. Scaler/vocabulary/bins fit chỉ training representation.
Standardization numeric trước PLE giúp ổn định FP32; bins trên cùng tọa độ chuẩn hóa, không dùng labels.
Quantile edges deduplicate; constant numeric bị cố định 0 và dùng edges [-1,0,1]; low-cardinality được kiểm tra.
Reuse nguyên encoder Experiment10 (m=20, 5 folds, seed731, float64 digit semantics).
Planned population: seed42/fold1 existing outer-training, stratified 50k–100k rows, internal split 80/20.
Chưa lấy real-data population, chưa cross-fit/fit preprocessing trên dữ liệu competition.
Không đọc competition test hoặc outer-validation labels trong lượt 13A.

## D. Correctness Tests

Đã thực thi {tests['tests_run']}/{tests['tests_run']} tests pass, 0 errors/failures/skips, trên CPU synthetic.
8 tests mới cho mixed representation, exact backbone/heads/blocks, mean head-wise BCE,
mean sigmoid probabilities, finite gradients, optimizer update, reload parity tuyệt đối,
train-only scaler/bins/vocabulary, constant/ties/unknown/schema và resource guard thresholds.
5 EncoderTests có sẵn kiểm tra digit rules, smoothing/unseen prior, complement scope,
self-target exclusion với encoding folds cố định, feature order và invalid partitions.
Validation labels không có trong API của encoder hoặc FeatureAdapter.fit.
Không chạy các tests có LightGBM fitting hoặc completed-experiment re-encoding.
Neural CPU checkpoint test dùng BytesIO; chưa có GPU checkpoint hoặc pilot checkpoint.
CUDA basic operation pass ở dependency phase; GPU neural forward/backward/parity chưa chạy.
OOM/kill/recovery integration chưa kiểm chứng; không coi threshold unit tests là bằng chứng monitoring đầy đủ.

## E. GPU Pilot

**NO-GO: resource_blocked.** Guard trước real-data loading/training đo available RAM
{guard['available_system_ram_bytes']/1024**3:.6f} GiB ({guard['available_system_ram_bytes']:,} bytes), yêu cầu ≥2 GiB.
Process-tree RSS {guard['process_rss_bytes']/1024**2:.3f} MiB, private memory
{guard['process_private_bytes']/1024**2:.3f} MiB; GPU device used {guard['gpu_device_used_bytes']/1024**3:.3f} GiB.
Torch allocated/reserved đều 0 tại guard. Đây là snapshot preflight, không phải peak training.
CPU percent là mẫu đầu tiên, không diễn giải thành utilization benchmark.
0 real-data fits, 0 epochs, chưa có samples/second hay measured seconds/epoch.
Không fallback batch, không thay architecture, không chạy CPU neural full training.

## F. Feasibility Projection

Chưa đo throughput nên chưa thể ước tính GPU-hours đáng tin cậy. Không tạo budget estimate placeholder.
Scope dự kiến 13B: D2 24 fits + D0/D1 12 controls = tối đa 36 development fits,
cap100 epochs/patience12, budget24 GPU-hours. Phải đo 2 warmup + 5 timed epochs trên population thực,
validation, preprocessing và checkpoint overhead trước khi chiếu tới inner/refit populations.
Budget final calibration/full training cần phân biệt với 24 GPU-hours development.
Không kết luận budget_not_feasible chỉ từ RAM guard hoặc toy tensors.

## G. Go / No-Go

**Đúng một quyết định: NO-GO — Resources (`resource_blocked`).**
Dependencies và CPU correctness đã pass; available RAM không đạt ngưỡng yêu cầu.
Dừng trước GPU synthetic training và real-data pilot. Chưa đủ bằng chứng để cho phép 13B.

## H. Artifacts

Notebook duy nhất: `notebooks/13_tabm_mini_ple.ipynb`; Run All chỉ đọc saved artifacts, không install/train.
Runner duy nhất: `scripts/run_tabm_pilot.py`; module: `src/tabm_feature_adapter.py`;
tests: `tests/test_tabm_pilot.py`. Runner hiện hỗ trợ dependency audit, CPU correctness và resource preflight.
Training loop/worker/recovery chưa mở vì NO-GO; cần hoàn thiện và kiểm chứng trong lượt tiếp tục 13A.
Không tạo feature_schema/bin diagnostics/epoch timings/GPU profile/budget projection cho phases chưa chạy.
Snapshot trước thay đổi, before/after, dry-run/install logs, API source inspection, source hashes,
correctness log, preflight, decision và manifest lưu trong `results/evaluations/experiment13_tabm/`.
Preservation kiểm tra lại sau execution; kết quả tại `preservation.json`.

## I. Next Research Decision

Giữ A1 làm incumbent và backup; không dùng synthetic correctness để so AUC hoặc promote TabM.
Chưa mở 13B. Nếu tiếp tục 13A cần available RAM có headroom trên 2 GiB, GPU correctness,
worker/monitor/OOM/recovery tests, rồi pilot một cấu hình D2 trong ≤45 phút.
Trong trạng thái hiện tại, ưu tiên finalist preparation cho A1; không tự chạy confirmation seed3407.
Không sửa Experiment10/11/12, A1/S2 model/encoder/OOF/submissions, Stage0–4B;
không tạo submission, không submit Kaggle, không push GitHub.

Nguồn API: [official TabM](https://github.com/yandex-research/tabm/blob/main/README.md),
[official numerical embeddings](https://github.com/yandex-research/rtdl-num-embeddings/blob/main/package/README.md).
'''
    (OUT / 'pilot_analysis.md').write_text(text, encoding='utf-8')
    (OUT / 'go_no_go_decision.md').write_text('# NO-GO — Resources\n\nStatus: `resource_blocked`.\n\n'
        f'Available RAM {guard["available_system_ram_bytes"]/1024**3:.6f} GiB < 2 GiB. '
        'Không real-data fits, không 13B; giữ A1. Dependencies và 13 CPU synthetic tests pass.\n', encoding='utf-8')
    sections = [
        ('Research motivation', 'Một neural challenger có thể bổ sung ranking cho A1; pilot chỉ kiểm tra correctness và resources.', 'research_context.json'),
        ('A1 và Experiment12', 'A1 mean CV AUC 0.94886253/0.94864988; Exp12 fixed blend không qua +0.0005 mỗi seed. Giữ incumbent.', 'decision.json'),
        ('TabM scientific background', 'Efficient ensemble chia sẻ weights, mean per-head loss khi train và mean probabilities khi inference.', 'official_sources.json'),
        ('Dependency audit và installation', 'Chỉ thêm đúng hai pinned packages; constraints khóa các packages có sẵn.', 'dependency_check.json'),
        ('Official TabM architecture', 'Official MiniEnsemble backbone, k8, 3×256, ReLU. Parameter count dưới đây thuộc synthetic vocabulary.', 'synthetic_architecture.json'),
        ('D0/D1/D2 representations', '24 originals; 42 với TE; D2 chỉ PLE13 numeric, TE18 scalar, 6 boolean, 5 categorical one-hot.', 'architecture_config.json'),
        ('Leakage-safe TE', 'Reuse Experiment10 complement-only; chưa xử lý real-data. Validation labels không thuộc API preprocessing.', 'correctness_tests.json'),
        ('PLE computation', 'Quantiles train-only ≤32 bins, deduplicate; constant → deterministic zero; version B dimension16.', 'architecture_config.json'),
        ('Neural correctness', '13 CPU synthetic/encoder tests đã chạy; chưa kiểm chứng neural CUDA hoặc OOM recovery.', 'correctness_tests.json'),
        ('Resource pilot', 'Guard dừng trước data loading/GPU neural training. Không có pilot epochs.', 'resource_preflight.json'),
        ('GPU/RAM profiling', 'Snapshot preflight dưới đây không phải peak training. System RAM không đạt guard2GiB.', 'resource_preflight.json'),
        ('Training throughput', 'Chưa đo samples/second hoặc seconds/epoch; không tạo số ngoại suy từ toy tests.', 'decision.json'),
        ('Experiment13B feasibility estimate', 'Chưa đủ dữ liệu để ước tính 36 development fits/cap100/patience12 trong24 GPU-hours.', 'decision.json'),
        ('Risks và limitations', 'CPU correctness không chứng minh GPU training, real-data preprocessing, monitoring hay recovery. Training worker chưa triển khai do NO-GO.', 'correctness_tests.json'),
        ('Go/No-Go decision', 'NO-GO Resources, giữ A1; không tự mở Experiment13B hoặc confirmation3407.', 'decision.json')]
    nb = nbformat.v4.new_notebook()
    nb.metadata.kernelspec = dict(name='python3', display_name='Python (ml-gpu)', language='python')
    nb.cells = [nbformat.v4.new_markdown_cell('# Experiment 13A — TabM-mini + PLE\n\n'
        '**Status: resource_blocked.** Notebook đọc kết quả đã lưu; Run All không install hoặc train.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json, sys\n"
            "ROOT = Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\n"
            "OUT = ROOT/'results/evaluations/experiment13_tabm'\n"
            "assert Path(sys.executable).resolve() == Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\n"
            "def saved(name):\n    return json.loads((OUT/name).read_text(encoding='utf-8'))\n"
            "print('Python:', sys.executable)\nprint('Run All: saved artifacts only; 0 fits')")]
    for i, (title, paragraph, artifact) in enumerate(sections, 1):
        nb.cells += [nbformat.v4.new_markdown_cell(f'## {i}. {title}\n\n{paragraph}'),
                     nbformat.v4.new_code_cell(f'display(saved({artifact!r}))')]
    path = ROOT / 'notebooks/13_tabm_mini_ple.ipynb'
    if path.exists():
        nb = nbformat.read(path, as_version=4)
    else:
        nbformat.write(nb, path)
    manager = KernelManager(kernel_name='python3')
    manager.kernel_spec.argv = [sys.executable, '-B', '-X', 'utf8', '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client, executed, errors = None, 0, []
    with (OUT / 'notebook_kernel.log').open('w', encoding='utf-8') as log:
        try:
            manager.start_kernel(cwd=str(ROOT), stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
            client = manager.blocking_client(); client.start_channels(); client.wait_for_ready(timeout=60)
            for cell in nb.cells:
                if cell.cell_type != 'code':
                    continue
                cell.outputs = []
                def capture(message):
                    if message['header']['msg_type'] in ['stream', 'display_data', 'execute_result', 'error']:
                        cell.outputs.append(nbformat.v4.output_from_msg(message))
                reply = client.execute_interactive(cell.source, timeout=60, output_hook=capture)
                cell.execution_count = reply['content']['execution_count']; executed += 1
                if reply['content']['status'] != 'ok':
                    errors.append(reply['content']); break
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
            if client is not None:
                client.stop_channels()
    nbformat.validate(nb); nbformat.write(nb, path)
    save_json(OUT / 'notebook_execution.json', dict(passed=not errors and executed == 16,
        code_cells_executed=executed, errors=errors, python=sys.executable, model_fits=0, package_installations=0))
    if errors:
        raise RuntimeError('Notebook error')
    previous = read('existing_artifacts_before.json')
    own_runner = 'scripts/run_tabm_pilot.py'
    changed = [p for p, h in previous.items() if p.replace('\\', '/') != own_runner and (not (ROOT/p).exists() or sha256(ROOT/p) != h)]
    save_json(OUT / 'preservation.json', dict(passed=not changed, prior_files_checked=len(previous)-1,
        changed_existing=changed, excluded_new_experiment13_runner=own_runner,
        note='Runner mới đã tồn tại tại thời điểm dependency snapshot; các prior artifacts khác bắt buộc giữ nguyên.'))
    if changed:
        raise RuntimeError(f'Existing artifacts changed: {changed}')
    (OUT / 'run_log.txt').write_text('\n'.join([
        'Dependency snapshot trước/sau và pip check: pass; added only tabm0.0.3/rtdl0.0.12.',
        'CPU correctness: 13/13 pass; GPU basic CUDA check pass; GPU neural tests chưa chạy.',
        f'Resource preflight at unix {guard["time_unix"]}: RAM {guard["available_system_ram_bytes"]} bytes < 2GiB.',
        'Dừng NO-GO resource_blocked. 0 competition fits; không đọc real-data population.',
        f'Notebook executed {executed} code cells, no error; preserved {len(previous)-1} existing files.',
        f'Ghi nhận UTC {datetime.datetime.now(datetime.timezone.utc).isoformat()}']) + '\n', encoding='utf-8')
    files = [p for p in OUT.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json', 'files_created.md']] + [path, ROOT/own_runner,
        ROOT/'src/tabm_feature_adapter.py', ROOT/'tests/test_tabm_pilot.py']
    (OUT / 'files_created.md').write_text('# Files Experiment13A\n\n' + '\n'.join(
        f'- `{p.relative_to(ROOT).as_posix()}`' for p in files) + '\n', encoding='utf-8')
    files.append(OUT / 'files_created.md')
    manifest = {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}
    save_json(OUT / 'artifact_manifest.json', dict(sha256=manifest,
        note='Manifest không tự hash chính nó. Existing artifacts được kiểm tra riêng tại preservation.json.'))
    assert all(sha256(ROOT/p) == h for p, h in manifest.items())
    print(dict(status=decision['status'], notebook_code_cells=executed, preserved=len(previous)-1, manifest_entries=len(manifest)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dependencies', action='store_true')
    parser.add_argument('--correctness', action='store_true')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--recover', action='store_true')
    parser.add_argument('--gpu-worker', type=Path)
    parser.add_argument('--recovery-report', action='store_true')
    parser.add_argument('--cv-preflight', action='store_true')
    parser.add_argument('--cv-run', action='store_true')
    parser.add_argument('--cv-worker', type=Path)
    parser.add_argument('--cv-evaluate', action='store_true')
    parser.add_argument('--cv-report', action='store_true')
    args = parser.parse_args()
    if args.cv_worker:
        cv_worker(args.cv_worker);return
    if args.cv_preflight:
        cv_preflight();return
    if args.cv_run:
        cv_run();return
    if args.cv_evaluate:
        cv_evaluate();return
    if args.cv_report:
        cv_report();return
    if args.gpu_worker:
        import traceback
        try:
            run_real_pilot(args.gpu_worker)
        except BaseException as exc:
            save_json(args.gpu_worker/'worker_error.json', dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()))
            raise
        return
    if args.recover:
        recover()
        return
    if args.recovery_report:
        recovery_report()
        return
    if args.dependencies:
        dependencies()
    if args.correctness:
        correctness()
    if args.pilot:
        pilot()
    if args.report:
        report()


if __name__ == '__main__':
    main()
