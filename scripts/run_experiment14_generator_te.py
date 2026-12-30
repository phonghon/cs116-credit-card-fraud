"""Experiment14: exact representations, controlled screening và nested evaluation."""
import argparse,gc,json,os,sys,time,threading,traceback,subprocess,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.common import ROOT,load_config,save_json,sha256,fit_schema,transform
from src.digit_key_target_encoder import FEATURE_NAMES,SOURCE_COLUMNS,make_keys,index_hash
from src.experiment14_features import PAIRS,KEY_NAMES,NEW_FEATURES,BUNDLES,prepare,select_screen,new_keys
from src.catboost_digit_te import metrics,blend,practical_gate,bootstrap_seed
from scripts.catboost_process_tree_watchdog import JsonlWriter,last_jsonl,safe_publish_json
from scripts.run_tabm_pilot import cv_splits,cv_validate_a1,supervise_pilot

OUT=ROOT/'results/evaluations/experiment14_generator_te'
PROTOCOL=OUT/'screening_protocol.json'
P10=ROOT/'configs/experiment10_digit_te_protocol.json'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def publish(path,value):safe_publish_json(path,value)


def cpu_sample():
    import psutil
    process=psutil.Process();rss=private=0
    for p in [process]+process.children(recursive=True):
        try:
            m=p.memory_info();rss+=m.rss;private+=getattr(m,'private',0)
        except psutil.NoSuchProcess:pass
    return dict(time_unix=time.time(),process_rss_bytes=rss,process_private_bytes=private,
        available_system_ram_bytes=psutil.virtual_memory().available)


def verify():
    p=read(PROTOCOL)
    assert sha256(PROTOCOL)==read(OUT/'protocol_manifest.json')['screening_protocol_sha256']
    for path,h in {**p['sources'],**p['inputs']}.items():assert sha256(ROOT/path)==h,path
    assert p['parameters']==read(P10)['parameters'] and p['patience']==read(P10)['early_stopping_rounds']
    for package,v in p['versions'].items():assert metadata.version(package)==v
    return p


def preflight():
    import unittest
    from scripts.run_cv import validate_splits
    load_config()
    if PROTOCOL.exists():raise RuntimeError('Screening protocol đã freeze; dùng resume đã verify.')
    resources=cpu_sample();versions={p:metadata.version(p) for p in ['lightgbm','pandas','numpy','scikit-learn','psutil','joblib','catboost','torch','tabm','rtdl-num-embeddings']}
    save_json(OUT/'environment.json',dict(python=sys.executable,versions=versions,resources=resources,packages_installed=False))
    if resources['available_system_ram_bytes']<2*1024**3:
        publish(OUT/'run_state.json',dict(status='resource_blocked',reason='Preflight available RAM<2GiB',fits=0));return
    pip=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
    (OUT/'pip_check.txt').write_text(pip.stdout+pip.stderr,encoding='utf-8');assert pip.returncode==0
    old=read(P10);features=old['original_features']
    train=pd.read_csv(ROOT/'data/raw/train.csv');test=pd.read_csv(ROOT/'data/raw/test.csv',nrows=20)
    assert train.drop(columns='is_fraud').columns.tolist()==test.columns.tolist()
    assert len(train)==699960 and train.id.is_unique and set(train.is_fraud.unique())=={0,1}
    assert [c for c in test if c!='id']==features and len(features)==24 and len(FEATURE_NAMES)==18
    for _,_,context in PAIRS:
        assert context in features
        if context=='is_new_merchant':assert set(train[context].dropna().unique()).issubset({0,1,False,True})
        else:assert str(train[context].dtype) in ['str','object','string','category']
    schema=dict(original_features=features,original_dtypes={c:str(train[c].dtype) for c in features},original_TE=FEATURE_NAMES,
        new_features=NEW_FEATURES,bundles={k:features+FEATURE_NAMES+v for k,v in BUNDLES.items()},pairs=PAIRS)
    save_json(OUT/'feature_schema.json',schema)
    truth=train[['id','is_fraud']];baseline={};split_hashes={}
    for seed in [42,2026]:
        split=cv_splits(seed);validate_splits(split,truth.is_fraud.to_numpy())
        hashes={k:index_hash(v) for k,v in split.items()};assert hashes==old['split_hashes'][str(seed)]
        split_hashes[str(seed)]=hashes;baseline[str(seed)]=cv_validate_a1(seed,truth)[1]
    used=read(ROOT/'results/evaluations/experiment10_digit_te/experiment_config.json')
    assert sha256(P10)==used['protocol_sha256']
    for path,h in used['source_sha256'].items():assert sha256(ROOT/path)==h
    final=read(ROOT/'results/models/s2_digit_te_final/encoder_metadata.json')
    assert final['feature_order']==features+FEATURE_NAMES and final['n_labelled_rows']==699960
    save_json(OUT/'baseline_verification.json',dict(passed=True,seeds=baseline,split_hashes=split_hashes,
        original_encoder_sha256=sha256(ROOT/'src/digit_key_target_encoder.py'),final_encoder_metadata_verified=True,
        experiment12=read(ROOT/'results/evaluations/experiment12_catboost/resumed_20261115/experiment_summary.json')['status'],
        experiment13=read(ROOT/'results/evaluations/experiment13_tabm/full_cv/experiment_summary.json')['status']))
    research=Path(r'C:\Users\ADMIN\Downloads\S6E11_Deep_Research_2_2026-11-15.md')
    save_json(OUT/'research_context.json',dict(research_path=str(research),research_sha256=sha256(research),
        generator_mechanism='unverified_hypothesis',goal='Representation study, no Public feedback or guaranteed0.955'))
    del train,test;gc.collect()
    with (OUT/'pretraining_tests.txt').open('w',encoding='utf-8') as log:
        suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_digit_key_te.EncoderTests','tests.test_experiment14_features'])
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    save_json(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,failures=[str(x) for x in result.failures],errors=[str(x) for x in result.errors],main_fits=0))
    assert result.wasSuccessful()
    inputs=['data/raw/train.csv','data/raw/test.csv','configs/experiment10_digit_te_protocol.json',
        'results/evaluations/stage2/cv_splits.npz','results/evaluations/stage3a/cv_splits_seed2026.npz',
        'results/evaluations/experiment10_digit_te/oof_digit_te_seed42.csv','results/evaluations/experiment10_digit_te/oof_digit_te_seed2026.csv']
    sources=['scripts/run_experiment14_generator_te.py','src/experiment14_features.py','tests/test_experiment14_features.py',
        'src/digit_key_target_encoder.py','src/common.py','src/shallow_training.py','scripts/run_tabm_pilot.py',
        'scripts/catboost_process_tree_watchdog.py','src/catboost_digit_te.py']
    protocol=dict(experiment='14A controlled screening',parameters=old['parameters'],patience=old['early_stopping_rounds'],
        original_features=features,base_TE_features=FEATURE_NAMES,pairs=PAIRS,new_features=NEW_FEATURES,bundles=BUNDLES,
        original_encoder=dict(folds=5,seed=731,m=20,semantics='reuse exact Experiment10 float64 keys'),
        cross=dict(m=100,min_support=20,low_support_fallback='complement/permitted training prior',key='tuple(numeric,type_tag,value)'),
        modulo=dict(keys=['amount_integer%10','amount_integer%100','balance_integer%100','hours_tenths%10'],m=20),
        screening=dict(split_seed=42,fold=1,partition='existing inner I/J in outerT',order=['A1','R1','R2','R3'],
            metric='inner J AUC',threshold=.0005,tie=.0001,tie_order=['R2','R1','R3'],eligibility='selected bundle itself must meet threshold',AP_selection=False),
        full_design=dict(split_seeds=[42,2026],folds=3,inner_per_fold=True,fresh_outer_refit=True,
            screening_reused_as_full_inner=False,reason='Distinct registered14A/14B logical fits; cache may be reused only for identical partition'),
        budgets=dict(screen_fits=4,full_inner_fits=6,full_outer_fits=6,attempt_cap=16,active_worker_wall_seconds=10800,
            sequential=True,cpu_threads=2,minimum_available_bytes=2*1024**3,maximum_tree_rss_bytes=3*1024**3),
        procedures=['E14 standalone','.5*A1+.5*E14'],gate=dict(mean_delta_min_each_seed=.0005,positive_folds_min_each_seed=2,worst_fold_min=-.001),
        finalist_tie='If both pass, maximin mean delta; within1e-4 prefer standalone (one booster vs two, lower tree-work inference proxy)',
        stretch=[.001,.002,.003],bootstrap=dict(replicates=2000,rng=110731,strata='fold,target within seed',estimator='mean-fold paired delta'),
        failures='Stop; incomplete fits not completed; extra attempt needs operational amendment; no scientific protocol changes after scores',
        limitations='14A uses development labels shared with other repeated outer partitions;14B is exploratory conditional evaluation, not independent confirmation.',
        split_hashes=split_hashes,versions=versions,inputs={p:sha256(ROOT/p) for p in inputs},sources={p:sha256(ROOT/p) for p in sources})
    save_json(PROTOCOL,protocol);publish(OUT/'protocol_manifest.json',dict(screening_protocol_sha256=sha256(PROTOCOL)))
    publish(OUT/'fit_ledger.json',[]);publish(OUT/'run_state.json',dict(status='preflight_passed',fits=0))
    print('Preflight/tests pass; protocol SHA256',sha256(PROTOCOL),flush=True)


def audit():
    from scipy.stats import ks_2samp
    p=verify();frame=pd.read_csv(ROOT/'data/raw/train.csv',usecols=p['original_features'])
    indices=cv_splits(42)['inner_train_1'];training=frame.iloc[indices];test=pd.read_csv(ROOT/'data/raw/test.csv',usecols=p['original_features'])
    keys=make_keys(training);rows=[]
    for col in training.select_dtypes(include=['number']).columns:
        x=training[col].to_numpy(dtype=np.float64);counts=training[col].value_counts();row=dict(column=col,partition='seed42_fold1_I',rows=len(x),
            dtype=str(training[col].dtype),unique_values=len(counts),repeated_row_fraction=float(training[col].duplicated(keep=False).mean()),
            excess_duplicate_fraction=float(training[col].duplicated().mean()),max_exact_repeat_count=int(counts.max()),
            fraction_near_integer=float(np.isclose(x,np.rint(x),rtol=0,atol=1e-9).mean()),
            fraction_near_tenths=float(np.isclose(x,np.rint(x*10)/10,rtol=0,atol=1e-9).mean()),
            fraction_near_cents=float(np.isclose(x,np.rint(x*100)/100,rtol=0,atol=1e-9).mean()),
            unlabeled_test_KS_statistic=float(ks_2samp(x,test[col].to_numpy(dtype=float)).statistic))
        if col in SOURCE_COLUMNS:
            for name in ['integer','tenths','cents']:row[f'{name}_key_cardinality']=int(keys[f'{col}__{name}'].nunique())
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'numeric_pattern_audit.csv',index=False)
    new=new_keys(training);new_test=new_keys(test);freq=[]
    for name in ['M1','M2','M3','M4']:
        a=new[name].value_counts(normalize=True);b=new_test[name].value_counts(normalize=True);union=a.index.union(b.index)
        for key in union:freq.append(dict(key=name,value=int(key),training_fraction=float(a.get(key,0)),test_fraction=float(b.get(key,0))))
    pd.DataFrame(freq).to_csv(OUT/'modulo_distributions.csv',index=False)
    save_json(OUT/'representation_diagnostics.json',dict(generator_mechanism='unverified_hypothesis',supervised_audit_used=False,
        training_partition='seed42_fold1_I',raw_CSV_text_precision_analyzed=False,
        precision_scope='Parsed float64 proximity to grids only; no trailing-zero inference.',
        test_used_for='Unlabeled marginal diagnostics only; not feature choice or encoder fitting',registered_groups_only=True))
    print('Numerical audit completed',flush=True)


def cache_phase(job,check):
    import joblib
    p=verify();split=cv_splits(job['seed']);phase='inner' if job['mode'] in ['screen','inner'] else 'outer'
    ti,vi=[split[f'{phase}_{role}_{job["fold"]}'] for role in ['train','valid']]
    key=dict(base_protocol_sha256=sha256(PROTOCOL),training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi),phase=phase)
    folder=OUT/'encoding'/f'seed{job["seed"]}_fold{job["fold"]}_{phase}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        meta=read(folder/'complete.json');assert meta['key']==key
        for name,h in meta['files'].items():check();assert sha256(folder/name)==h
        tx,vx,yt,yv=joblib.load(folder/'data.joblib')
        assert (yv is not None)==(phase=='inner')
        return tx,vx,yt,yv,folder
    check();frame=pd.read_csv(ROOT/'data/raw/train.csv',usecols=p['original_features'])
    train,valid=frame.iloc[ti],frame.iloc[vi];del frame
    needed=np.union1d(ti,vi) if phase=='inner' else ti;parts=[]
    for chunk in pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud'],chunksize=50000):
        check();parts.append(chunk.loc[chunk.index.isin(needed)].copy())
    labels=pd.concat(parts);yt=labels.loc[ti,'is_fraud'].to_numpy(dtype=np.uint8)
    yv=labels.loc[vi,'is_fraud'].to_numpy(dtype=np.uint8) if phase=='inner' else None
    del parts,labels,chunk
    tx,vx,schema,diag,proof,assigned=prepare(train,yt,valid,ti,vi,check=check)
    joblib.dump((tx,vx,yt,yv),folder/'data.joblib')
    np.save(folder/'encoder_folds.npy',assigned);save_json(folder/'schema.json',schema)
    proof.update(key=key,validation_labels_stored=phase=='inner');save_json(folder/'integrity.json',proof)
    pd.DataFrame(diag).to_csv(folder/'diagnostics.csv',index=False)
    meta=dict(key=key,files={q.name:sha256(q) for q in folder.iterdir() if q.is_file() and q.name!='complete.json'})
    publish(folder/'complete.json',meta)
    return tx,vx,yt,yv,folder


def worker(job_path):
    import psutil
    import lightgbm as lgb
    from src import shallow_training as shallow
    p=verify();job=read(job_path);folder=Path(job['folder']);assert folder.parent==OUT/'fits'
    assert job['base_protocol_sha256']==sha256(PROTOCOL)
    if job['mode']!='screen':assert job['full_protocol_sha256']==sha256(OUT/'full_cv_protocol.json')
    started=time.perf_counter();stop=threading.Event();failures=[];writer=JsonlWriter(folder/'worker_resources.jsonl')
    def monitor():
        try:
            while not stop.is_set():
                s=cpu_sample();parent=psutil.Process(job['parent_pid'])
                if parent.create_time()!=job['parent_create_time']:raise RuntimeError('Supervisor PID reused')
                hb=last_jsonl(folder/'supervisor_resources.jsonl')
                s['violation']=('Available RAM<2GiB' if s['available_system_ram_bytes']<2*1024**3 else
                    'Worker RSS>3GiB' if s['process_rss_bytes']>3*1024**3 else
                    'Supervisor heartbeat stale' if time.time()-hb['time_unix']>5 else None)
                writer.write(s)
                if s['violation']:failures.append(s['violation']);return
                stop.wait(.5)
        except BaseException as exc:failures.append(str(exc))
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    def check():
        if failures:raise RuntimeError('resource_blocked/watchdog: '+failures[0])
        if not thread.is_alive():raise RuntimeError('Watchdog thread died')
        if time.perf_counter()-started>=job['remaining_seconds']:raise TimeoutError('3h development active budget')
    original_fit=shallow.lgb.LGBMClassifier.fit
    def guarded(model,*args,**kwargs):
        check()
        def guard(env):
            if env.iteration%25==0:check()
        guard.order=5;guard.before_iteration=True
        kwargs['callbacks']=list(kwargs.get('callbacks') or [])+[guard]
        result=original_fit(model,*args,**kwargs)
        model.booster_.save_model(str(folder/'model.txt'))
        return result
    try:
        tx,vx,yt,yv,cache=cache_phase(job,check);columns=p['original_features']+FEATURE_NAMES+BUNDLES[job['variant']]
        tx,vx=tx[columns],vx[columns];schema=fit_schema(tx);tx,vx=transform(tx,schema),transform(vx,schema)
        save_json(folder/'model_schema.json',schema)
        shallow.lgb.LGBMClassifier.fit=guarded
        if job['mode'] in ['screen','inner']:
            info,curve=shallow.inner_fit(tx,yt,vx,yv,p['parameters'],p['patience'])
            model=lgb.Booster(model_file=str(folder/'model.txt'));prediction=model.predict(vx)
            result=dict(info,converged=info['early_stopping_triggered'] and not info['cap_limited'],
                roc_auc=metrics(yv,prediction)['roc_auc'],average_precision=metrics(yv,prediction)['average_precision'])
            save_json(folder/'curve.json',curve)
        else:
            prediction,seconds,train_auc,info=shallow.outer_fit(tx,yt,vx,p['parameters'],job['rounds'])
            result=dict(outer_training_seconds=seconds,training_auc=train_auc,model=info,selected_rounds=job['rounds'],
                outer_early_stopping=False,evaluation_labels_available=False)
        np.save(folder/'prediction.npy',prediction)  # V labels chưa có trong worker hoặc cache.
        reloaded=lgb.Booster(model_file=str(folder/'model.txt'));reloaded_p=reloaded.predict(vx.iloc[:1000])
        parity=float(np.max(np.abs(prediction[:1000]-reloaded_p)));assert parity<=1e-12
        assert reloaded.feature_name()==columns
        gain=reloaded.feature_importance(importance_type='gain')
        save_json(folder/'feature_importance.json',dict(zip(columns,gain.tolist())))
        result.update(mode=job['mode'],variant=job['variant'],seed=job['seed'],fold=job['fold'],feature_count=len(columns),
            parameters=p['parameters'],model_schema_sha256=sha256(folder/'model_schema.json'),
            base_protocol_sha256=sha256(PROTOCOL),full_protocol_sha256=job.get('full_protocol_sha256'),job_sha256=sha256(job_path),
            cache_path=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache/'complete.json'),reload_parity=parity,
            worker_active_seconds=time.perf_counter()-started,
            files={q.name:sha256(q) for q in folder.iterdir() if q.name in ['model.txt','model_schema.json','prediction.npy','curve.json','feature_importance.json']})
        check();publish(folder/'complete.json',result)
        print(json.dumps(result),flush=True)
    except BaseException as exc:
        publish(folder/'error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));raise
    finally:
        shallow.lgb.LGBMClassifier.fit=original_fit;stop.set();thread.join(timeout=5);writer.close()


def verified_fit(folder):
    row=read(folder/'complete.json');assert row['base_protocol_sha256']==sha256(PROTOCOL)
    assert row['job_sha256']==sha256(folder/'job.json')
    for name,h in row['files'].items():assert sha256(folder/name)==h
    assert row['parameters']==read(PROTOCOL)['parameters'] and row['reload_parity']<=1e-12
    if row['mode']=='outer':assert row['model']['tree_count']==row['selected_rounds'] and not row['evaluation_labels_available']
    return row


def execute(spec):
    import psutil
    verify();ledger=read(OUT/'fit_ledger.json');matches=[r for r in ledger if r['fit_id']==spec['fit_id']]
    if matches:
        assert len(matches)==1 and matches[0]['status']=='complete'
        return verified_fit(OUT/'fits'/spec['fit_id'])
    if any(r['status']!='complete' for r in ledger):raise RuntimeError('Incomplete attempts; operational amendment required, no retry')
    assert len(ledger)<16
    consumed=sum(r['wall_seconds'] for r in ledger);remaining=10800-consumed
    if remaining<=0:raise TimeoutError('3h development budget exhausted')
    folder=OUT/'fits'/spec['fit_id'];folder.mkdir(parents=True,exist_ok=False)
    job=dict(spec,folder=str(folder),base_protocol_sha256=sha256(PROTOCOL),parent_pid=os.getpid(),
        parent_create_time=psutil.Process().create_time(),remaining_seconds=remaining)
    if spec['mode']!='screen':job['full_protocol_sha256']=sha256(OUT/'full_cv_protocol.json')
    save_json(folder/'job.json',job);ledger.append(dict(spec,status='started'));publish(OUT/'fit_ledger.json',ledger)
    try:
        supervised=supervise_pilot(folder,[sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker',str(folder/'job.json')],total_seconds=remaining)
        ledger[-1]['wall_seconds']=supervised['wall_seconds']
        if supervised['reason'] or supervised['exit_code']:raise RuntimeError(str(supervised))
        fitted=verified_fit(folder)
        ledger[-1].update(status='complete',metadata_sha256=sha256(folder/'complete.json'));publish(OUT/'fit_ledger.json',ledger)
        return fitted
    except BaseException as exc:
        ledger[-1].update(status='interrupted',error=str(exc));publish(OUT/'fit_ledger.json',ledger)
        publish(OUT/'run_state.json',dict(status='resource_blocked' if 'RAM' in str(exc) or 'RSS' in str(exc) else 'runtime_blocked',
            reason=str(exc),completed_fits=sum(r['status']=='complete' for r in ledger),no_extra_attempts=True));raise


def screen():
    verify();rows=[]
    if not (OUT/'numeric_pattern_audit.csv').exists():audit()
    for variant in ['A1','R1','R2','R3']:
        fitted=execute(dict(fit_id=f'screen_{variant}',mode='screen',variant=variant,seed=42,fold=1))
        if variant=='A1':
            reference=read(ROOT/'results/evaluations/experiment10_digit_te/fold_results_digit_te_seed42.json')[0]
            assert abs(fitted['roc_auc']-reference['inner_best_auc'])<1e-12
            assert fitted['best_iteration']==reference['best_iteration']
        rows.append(dict(variant=variant,roc_auc=fitted['roc_auc'],average_precision=fitted['average_precision'],
            feature_count=fitted['feature_count'],best_iteration=fitted['best_iteration'],evaluated_rounds=fitted['evaluated_rounds'],
            converged=fitted['converged'],training_seconds=fitted['inner_training_seconds']))
        pd.DataFrame(rows).to_csv(OUT/'screening_results.csv',index=False)
        print('Completed screening',variant,flush=True)
    base=rows[0]['roc_auc']
    for r in rows:r['delta_auc']=r['roc_auc']-base
    pd.DataFrame(rows).to_csv(OUT/'screening_results.csv',index=False)
    decision=select_screen(rows);save_json(OUT/'screening_decision.json',decision)
    if decision['status']=='screening_passed':
        selected=dict(bundle=decision['selected'],features=read(PROTOCOL)['original_features']+FEATURE_NAMES+BUNDLES[decision['selected']],
            decision=decision,screening_results_sha256=sha256(OUT/'screening_results.csv'),base_protocol_sha256=sha256(PROTOCOL))
        save_json(OUT/'selected_bundle.json',selected)
        full=dict(selected=selected,selected_bundle_sha256=sha256(OUT/'selected_bundle.json'),base_protocol_sha256=sha256(PROTOCOL),
            split_seeds=[42,2026],folds=[1,2,3],order='seed42 folds1/2/3 then2026 folds1/2/3; inner then outer',
            parameters=read(PROTOCOL)['parameters'],patience=read(PROTOCOL)['patience'],
            screening_selection_bias='Development screening labels overlap later repeated CV partitions; not independent confirmation',
            candidate_tie=read(PROTOCOL)['finalist_tie'])
        save_json(OUT/'full_cv_protocol.json',full);(OUT/'full_cv_protocol.sha256').write_text(sha256(OUT/'full_cv_protocol.json')+'\n')
        publish(OUT/'run_state.json',dict(status='screening_passed',selected=decision['selected'],completed_fits=4))
    else:publish(OUT/'run_state.json',dict(status=decision['status'],completed_fits=4,full_cv_executed=False))
    print(decision,flush=True)


def full_cv():
    verify();decision=read(OUT/'screening_decision.json')
    if decision['status']!='screening_passed':raise RuntimeError('Screening chưa pass; không mở14B')
    assert sha256(OUT/'full_cv_protocol.json')==(OUT/'full_cv_protocol.sha256').read_text().strip()
    assert sha256(OUT/'selected_bundle.json')==read(OUT/'full_cv_protocol.json')['selected_bundle_sha256']
    selected=read(OUT/'selected_bundle.json')['bundle']
    for seed in [42,2026]:
        for fold in [1,2,3]:
            inner_id=f'full_seed{seed}_fold{fold}_inner'
            inner=execute(dict(fit_id=inner_id,mode='inner',variant=selected,seed=seed,fold=fold))
            execute(dict(fit_id=f'full_seed{seed}_fold{fold}_outer',mode='outer',variant=selected,seed=seed,fold=fold,rounds=inner['best_iteration']))
            publish(OUT/'run_state.json',dict(status='full_cv_running',selected=selected,completed_fits=len(read(OUT/'fit_ledger.json'))))
            print('Completed full outer',seed,fold,flush=True)
    evaluate()


def select_candidate(summaries,valid):
    gates={}
    for procedure in ['standalone','fixed_blend']:
        gates[procedure]=practical_gate({seed:s[procedure] for seed,s in summaries.items()},valid=valid)
    eligible=[name for name,g in gates.items() if g['passed']]
    if not eligible:return dict(status='not_selected',selected=None,gates=gates)
    worst_mean={name:min(s[name]['mean_delta_auc'] for s in summaries.values()) for name in eligible}
    if len(eligible)==1:selected=eligible[0]
    elif abs(worst_mean['standalone']-worst_mean['fixed_blend'])<=.0001+1e-14:selected='standalone'
    else:selected=max(worst_mean,key=worst_mean.get)
    return dict(status='provisional_improvement_candidate',selected=selected,gates=gates,maximin=worst_mean,
        tie_rule='within1e-4 prefer standalone lower inference tree-work (one shallow booster vs two)')


def evaluate():
    from src.catboost_digit_te_reporting import diversity,pair_diagnostics
    p=verify();truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);all_rows=[];summaries={};bootstrap={};importance=[];converged=True;corr=[];rank=[]
    ledger=read(OUT/'fit_ledger.json');assert len(ledger)==16 and all(r['status']=='complete' for r in ledger)
    for seed in [42,2026]:
        a1,_=cv_validate_a1(seed,truth);pred=np.full(len(truth),np.nan);seen=np.zeros(len(truth),np.uint8);split=cv_splits(seed)
        seed_rows=[]
        for fold in [1,2,3]:
            folder=OUT/'fits'/f'full_seed{seed}_fold{fold}_outer';outer=verified_fit(folder)
            inner=verified_fit(OUT/'fits'/f'full_seed{seed}_fold{fold}_inner');converged=converged and inner['converged']
            assert outer['selected_rounds']==inner['best_iteration'];cache=ROOT/outer['cache_path'];meta=read(cache/'complete.json')
            assert sha256(cache/'complete.json')==outer['cache_sha256']
            for name,h in meta['files'].items():assert sha256(cache/name)==h
            proof=read(cache/'integrity.json');assert proof['self_label_excluded'] and not proof['validation_labels_available_to_encoder'] and not proof['validation_labels_stored']
            ti,vi=split[f'outer_train_{fold}'],split[f'outer_valid_{fold}']
            assert proof['training_index_sha256']==index_hash(ti) and proof['validation_index_sha256']==index_hash(vi)
            assigned=np.load(cache/'encoder_folds.npy')
            for part in proof['new_encoder_folds']:
                fit=ti[assigned!=part['fold']];held=ti[assigned==part['fold']]
                assert part['training_index_sha256']==index_hash(fit) and part['held_index_sha256']==index_hash(held)
                assert abs(part['prior']-truth.is_fraud.to_numpy()[fit].mean())<1e-15
            one=np.load(folder/'prediction.npy');assert len(one)==len(vi) and np.isfinite(one).all() and ((one>=0)&(one<=1)).all()
            pred[vi]=one;seen[vi]+=1
            gain=read(folder/'feature_importance.json')
            importance.extend(dict(seed=seed,fold=fold,feature=k,gain=v,group='new' if k in NEW_FEATURES else 'A1') for k,v in gain.items())
        assert np.all(seen==1) and np.isfinite(pred).all()
        output=a1[['row_index','id','fold','y_true']].copy();output['prediction']=pred;output['seed']=seed
        output['bundle']=read(OUT/'selected_bundle.json')['bundle'];output['protocol_sha256']=sha256(OUT/'full_cv_protocol.json')
        output.to_csv(OUT/f'oof_seed{seed}.csv',index=False)
        blended=blend(a1.prediction,pred);blend_oof=output.copy();blend_oof['prediction']=blended;blend_oof['formula']='.5*A1+.5*E14'
        blend_oof.to_csv(OUT/f'fixed_blend_seed{seed}.csv',index=False)
        part=output.rename(columns={'prediction':'catboost'});part['a1']=a1.prediction;part['blend']=blended
        for fold in [1,2,3]:
            one=part[part.fold==fold];outer=verified_fit(OUT/'fits'/f'full_seed{seed}_fold{fold}_outer');inner=verified_fit(OUT/'fits'/f'full_seed{seed}_fold{fold}_inner')
            row=dict(seed=seed,fold=fold,selected_rounds=inner['best_iteration'],converged=inner['converged'],training_auc=outer['training_auc'],feature_count=outer['feature_count'])
            for name,column in [('A1','a1'),('E14','catboost'),('blend','blend')]:
                row.update({f'{name}_{k}':v for k,v in metrics(one.y_true,one[column]).items()})
            row.update(delta_E14=row['E14_roc_auc']-row['A1_roc_auc'],delta_blend=row['blend_roc_auc']-row['A1_roc_auc'],
                generalization_gap=outer['training_auc']-row['E14_roc_auc'],inner_fit_seconds=inner['inner_training_seconds'],outer_fit_seconds=outer['outer_training_seconds'])
            seed_rows.append(row);all_rows.append(row)
            corr.append({k.replace('catboost','E14').replace('cat_','E14_'):v for k,v in diversity(one,seed,fold).items()})
            rank.append({k.replace('catboost','E14').replace('cat_','E14_'):v for k,v in pair_diagnostics(one,seed,fold).items()})
        corr.append({k.replace('catboost','E14').replace('cat_','E14_'):v for k,v in diversity(part,seed,'pooled').items()})
        table=pd.DataFrame(seed_rows);s={}
        for procedure,name,col,delta in [('standalone','E14','catboost','delta_E14'),('fixed_blend','blend','blend','delta_blend')]:
            s[procedure]=dict(mean_fold_auc=float(table[f'{name}_roc_auc'].mean()),mean_ap=float(table[f'{name}_average_precision'].mean()),
                pooled=metrics(part.y_true,part[col]),mean_delta_auc=float(table[delta].mean()),positive_folds=int((table[delta]>0).sum()),
                worst_delta_auc=float(table[delta].min()),pooled_delta_auc=float(metrics(part.y_true,part[col])['roc_auc']-metrics(part.y_true,part.a1)['roc_auc']),
                stretch={str(t):bool(table[delta].mean()>=t) for t in [.001,.002,.003]})
        s['A1']=dict(mean_fold_auc=float(table.A1_roc_auc.mean()),mean_ap=float(table.A1_average_precision.mean()),pooled=metrics(part.y_true,part.a1))
        summaries[str(seed)]=s;save_json(OUT/'point_estimates.json',summaries)
        hashes=dict(a1=sha256(ROOT/f'results/evaluations/experiment10_digit_te/oof_digit_te_seed{seed}.csv'),E14=sha256(OUT/f'oof_seed{seed}.csv'),
            blend=sha256(OUT/f'fixed_blend_seed{seed}.csv'),protocol=sha256(OUT/'full_cv_protocol.json'))
        input_path=OUT/f'bootstrap_seed{seed}_input.json'
        if input_path.exists():assert read(input_path)==hashes
        save_json(input_path,hashes)
        def check():
            if cpu_sample()['available_system_ram_bytes']<2*1024**3:raise RuntimeError('Bootstrap RAM guard')
        b=bootstrap_seed(part,OUT/f'bootstrap_seed{seed}_checkpoint.json',replicates=2000,check=check)
        b.update(standalone_ci95=b.pop('secondary_ci95'),fixed_blend_ci95=b.pop('primary_ci95'))
        bootstrap[str(seed)]=b;save_json(OUT/'paired_bootstrap.json',bootstrap)
    pd.DataFrame(all_rows).to_csv(OUT/'fold_results.csv',index=False)
    pd.DataFrame(all_rows)[['seed','fold','E14_roc_auc','E14_average_precision','A1_roc_auc','delta_E14']].to_csv(OUT/'standalone_comparison.csv',index=False)
    pd.DataFrame(all_rows)[['seed','fold','blend_roc_auc','blend_average_precision','A1_roc_auc','delta_blend']].to_csv(OUT/'fixed_blend_comparison.csv',index=False)
    pd.DataFrame(importance).to_csv(OUT/'feature_diagnostics.csv',index=False)
    pd.DataFrame(corr).to_csv(OUT/'model_diversity.csv',index=False);pd.DataFrame(rank).to_csv(OUT/'ranking_diagnostics.csv',index=False)
    selection=select_candidate(summaries,converged);summary=dict(seeds=summaries,selection=selection,convergence_valid=converged,
        selected_bundle=read(OUT/'selected_bundle.json')['bundle'],protocol_sha256=sha256(OUT/'full_cv_protocol.json'))
    save_json(OUT/'experiment_summary.json',summary)
    inner_rows=[dict(seed=r['seed'],fold=r['fold'],**{k:verified_fit(OUT/'fits'/r['fit_id'])[k] for k in ['best_iteration','evaluated_rounds','converged','inner_training_seconds']}) for r in ledger if r['mode']=='inner']
    pd.DataFrame(inner_rows).to_csv(OUT/'inner_selection.csv',index=False)
    publish(OUT/'run_state.json',dict(status=selection['status'],completed_fits=16,selected=selection['selected'],full_oof_valid=True,
        screening_selection_bias=True,confirmation_executed=False,submission_created=False))
    print(json.dumps(summary),flush=True)


def report():
    import nbformat
    from jupyter_client import KernelManager
    state=read(OUT/'run_state.json');has_full=(OUT/'experiment_summary.json').exists()
    screening=read(OUT/'screening_decision.json') if (OUT/'screening_decision.json').exists() else None
    rows=pd.read_csv(OUT/'screening_results.csv') if (OUT/'screening_results.csv').exists() else None
    ledger=read(OUT/'fit_ledger.json') if (OUT/'fit_ledger.json').exists() else []
    samples=[]
    for folder in (OUT/'fits').glob('*') if (OUT/'fits').exists() else []:
        file=folder/'supervisor_resources.jsonl'
        if file.exists():samples.extend(json.loads(line) for line in file.read_text(encoding='utf-8').splitlines())
    resources=dict(main_attempts=len(ledger),completed_fits=sum(r['status']=='complete' for r in ledger),
        total_worker_wall_seconds=sum(r.get('wall_seconds',0) for r in ledger),active_budget_seconds=10800,
        peak_combined_rss_bytes=max([s['rss_bytes'] for s in samples]) if samples else None,
        peak_combined_private_bytes=max([s['private_bytes'] for s in samples]) if samples else None,
        minimum_available_ram_bytes=min([s['available_ram_bytes'] for s in samples]) if samples else None,
        cpu_threads=2,sequential=True,telemetry_records=len(samples))
    save_json(OUT/'resource_usage.json',resources)
    diags=[];proofs={}
    for folder in (OUT/'encoding').glob('*') if (OUT/'encoding').exists() else []:
        if (folder/'complete.json').exists():
            diags.append(pd.read_csv(folder/'diagnostics.csv').assign(partition=folder.name));proofs[folder.name]=read(folder/'integrity.json')
    if diags:pd.concat(diags,ignore_index=True).to_csv(OUT/'cross_key_support.csv',index=False)
    if proofs:save_json(OUT/'encoding_integrity.json',dict(valid=all(p['self_label_excluded'] and not p['validation_labels_available_to_encoder'] for p in proofs.values()),partitions=proofs))
    summary=read(OUT/'experiment_summary.json') if has_full else None
    status=state['status'];base_sha=sha256(PROTOCOL) if PROTOCOL.exists() else None
    text=f'''# Experiment14 — Generator-aware representation study

## A. Preflight

Đúng ml-gpu Python, không cài packages. Data699.960rows,24originalfeatures,18TE và A1 OOF/splits được xác minh.
Inputs trước bắt đầu lưu tại input_manifest.json; encoder Experiment10 và model/encoder11 chỉ đọc.

## B. Generator-Aware Diagnostics

Mechanism: **unverified_hypothesis**. Audit chỉ mô tả seed42/fold1/I và unlabeled test marginals.
Unique/repeated values, key cardinalities, modulo frequencies và proximity integer/tenth/cent grids được lưu.
Không phân tích raw CSV text precision; không suy trailing zeros từ parsed floats. Không dùng labels ngoài training partition.
Marginal differences không chứng minh generator mechanism và không dùng chọn additional features.

## C. Feature Engineering

Giữ nguyên A1 42features. G1 gồm6 registered pairs C1–C6, tuple(numeric,type_tag,context), m100/support≥20;
rare/unseen fallback đúng encoder-training prior. Missing token khác mọi string literal; unknown context là unseen key.
G2 gồm4 modulo keys từ exact Experiment10 integer/tenths keys, m20, Euclidean modulo cho số âm.
R1=48features, R2=46, R3=52. Không thay/remove gần constant features hoặc tune smoothing/pairs.

## D. Leakage Tests

I/J và T/V độc lập, original/new TE dùng cùng5fold/seed731. Mỗi row nhận complement statistics.
Native categories fit train-only. Outer cache không lưu V labels; predictions lưu trước outer scoring.
Cache key gồm base protocol và global training/validation index hashes. No full-data11 mappings.
Tests đã thực thi trong test_results.json; không tính encoding như learner fits.

## E. Screening Results

Screening trên existing seed42/fold1 I/J, giữ nguyên toàn bộ LightGBM parameters từ Experiment10,
cap6000/patience200, CPU2. Freeze SHA256: `{base_sha}`.
'''
    if rows is not None:
        text+='\n|Variant|Features|J AUC|J AP|Delta vs A1|Best rounds|Converged|\n|---|---:|---:|---:|---:|---:|---|\n'
        for r in rows.to_dict('records'):
            text+=f"|{r['variant']}|{r['feature_count']}|{r['roc_auc']:.9f}|{r['average_precision']:.9f}|{r.get('delta_auc',r['roc_auc']-rows.iloc[0].roc_auc):+.9f}|{r['best_iteration']}|{r['converged']}|\n"
    text+=f"\n## F. Screening Decision\n\n{json.dumps(screening,ensure_ascii=False)}\n\nThreshold+0.0005 giữ nguyên. Tie≤0.0001 ưu tiên eligible R2/R1/R3. AP không dùng selection.\n"
    if has_full:
        folds=pd.read_csv(OUT/'fold_results.csv');b=read(OUT/'paired_bootstrap.json')
        text+=f"\n## G. Full Nested CV\n\nSelected bundle: {summary['selected_bundle']};6outer folds,6inner fits+6refits, sau4screening fits. Full protocol SHA `{sha256(OUT/'full_cv_protocol.json')}`.\n"
        text+='\n|Seed|Fold|Rounds|E14 AUC|AP|Train AUC|Gap|Converged|\n|---:|---:|---:|---:|---:|---:|---:|---|\n'
        for r in folds.to_dict('records'):
            text+=f"|{r['seed']}|{r['fold']}|{r['selected_rounds']}|{r['E14_roc_auc']:.9f}|{r['E14_average_precision']:.9f}|{r['training_auc']:.9f}|{r['generalization_gap']:.9f}|{r['converged']}|\n"
        for title,proc in [('H. E14 Standalone','standalone'),('I. Fixed A1+E14 Blend','fixed_blend')]:
            text+=f'\n## {title}\n\n|Seed|Mean-fold AUC|Pooled AUC|Mean AP|Pooled AP|Mean delta|Pooled delta|Positive folds|Worst delta|\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
            for seed,s in summary['seeds'].items():
                s=s[proc];text+=f"|{seed}|{s['mean_fold_auc']:.9f}|{s['pooled']['roc_auc']:.9f}|{s['mean_ap']:.9f}|{s['pooled']['average_precision']:.9f}|{s['mean_delta_auc']:+.9f}|{s['pooled_delta_auc']:+.9f}|{s['positive_folds']}/3|{s['worst_delta_auc']:+.9f}|\n"
        text+='\n## J. Statistical Evidence\n\n2000paired stratified bootstrap/seed,RNG110731,stratafold×target,mean-fold paired delta.\n'
        for seed,s in b.items():text+=f"\n- Seed{seed}: standalone95%CI{s['standalone_ci95']}; fixed blend95%CI{s['fixed_blend_ci95']}.\n"
        text+='\n## K. Feature and Error Analysis\n\nFeature gain không phải causal attribution. Cross-key effective support/rare fallback và CF vs full-map shift lưu trong cross_key_support.csv. Model diversity/rank-pair repairs là diagnostics, không feedback cho new keys.\n'
        text+=f"\n## L. Selection Gate\n\n{json.dumps(summary['selection'],ensure_ascii=False)}. Convergence valid:{summary['convergence_valid']}.\n"
        text+='\n## M. Public0.955 Goal Assessment\n\nStretch levels+0.001/+0.002/+0.003 chỉ diễn giải point estimates, không extra selection trials.\n'
        for seed,s in summary['seeds'].items():text+=f"\n- Seed{seed}: standalone stretch{s['standalone']['stretch']}; blend stretch{s['fixed_blend']['stretch']}.\n"
        text+='\nCV gain không phải Public forecast.14A đã dùng development labels và overlap với các later repeated outer partitions;14B là conditional exploratory development evaluation, chưa independent confirmation. Bootstrap không sửa adaptive-selection bias. Chưa có Public/Private evidence cho E14 hoặc0.955.\n'
    else:
        text+='\n## G–L. Phases chưa chạy\n\nKhông có full-CV OOF, paired comparisons hoặc bootstrap khi screening fail. Không tạo placeholder metrics và không đưa ra winner.\n'
        text+='\n## M. Public0.955 Goal Assessment\n\nScreening không cung cấp bằng chứng improvement ổn định hoặc khả năng đạt0.955. Giữ A1; không kéo dài experiment hoặc mở thêm feature variants.\n'
    text+=f'''\n## N. Resource and Artifacts

{json.dumps(resources,ensure_ascii=False)}
Worker wall gồm encoding/startup/fit, budget3h bảo thủ. Checkpoints chỉ completed marker+hash được reuse.
Notebook duy nhất14_generator_aware_crossed_te.ipynb, Run All chỉ đọc saved artifacts.
Input preservation kiểm tra lại trước seal; không sửa notebooks00–13 hoặc artifacts10–13.

## O. Final Research Decision

**`{status}`**. {'Đưa đúng một procedure vào provisional shortlist; chưa chạy confirmation.' if status=='provisional_improvement_candidate' else 'Giữ A1 incumbent/fallback.'}
Không tự chạy3407, full-data final training,submission hoặc milestone tiếp theo.
'''
    (OUT/'analysis.md').write_text(text,encoding='utf-8');(OUT/'decision_note.md').write_text(f'# {status}\n\n'+('Giữ A1; không thêm variants hoặc hạ threshold.\n' if status!='provisional_improvement_candidate' else 'Freeze một provisional procedure; chưa confirmation.\n'),encoding='utf-8')
    # Một figure screening từ saved metrics, không fitting.
    if rows is not None and 'delta_auc' in rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure,ax=plt.subplots(figsize=(7,4));one=rows[rows.variant!='A1'];ax.bar(one.variant,one.delta_auc)
        ax.axhline(.0005,color='green',linestyle='--',label='Screening gate+0.0005');ax.axhline(0,color='black',linewidth=.7)
        ax.set_ylabel('Inner J AUC delta vs A1');ax.legend();figure.tight_layout();figure.savefig(OUT/'screening_deltas.png',dpi=140);plt.close(figure)
    path=ROOT/'notebooks/14_generator_aware_crossed_te.ipynb'
    sections=[('Bối cảnh nghiên cứu','research_context.json'),('Thành công của A1','baseline_verification.json'),('Evidence12/13','baseline_verification.json'),
        ('Research hypotheses','screening_protocol.json'),('Dataset audit','feature_schema.json'),('Numerical representation diagnostics','numeric_pattern_audit.csv'),
        ('Exact G1 crossed-key definitions','screening_protocol.json'),('Exact G2 modulo-key definitions','representation_diagnostics.json'),
        ('Leakage-safe TE','encoding_integrity.json'),('R1/R2/R3 bundles','feature_schema.json'),('Screening protocol','protocol_manifest.json'),
        ('Screening results','screening_results.csv'),('Selected bundle','screening_decision.json'),('Frozen full CV protocol','full_cv_protocol.json'),
        ('Nested CV results','fold_results.csv'),('E14 standalone vs A1','standalone_comparison.csv'),('Fixed50/50 blend','fixed_blend_comparison.csv'),
        ('Paired fold deltas','fold_results.csv'),('Bootstrap confidence intervals','paired_bootstrap.json'),('Feature diagnostics','cross_key_support.csv'),
        ('Memory/runtime','resource_usage.json'),('Selection gate','experiment_summary.json'),('Limitations','representation_diagnostics.json'),
        ('Strategic conclusion','run_state.json'),('Finalist recommendation','run_state.json')]
    nb=nbformat.v4.new_notebook();nb.metadata.kernelspec=dict(name='python3',display_name='Python (ml-gpu)',language='python')
    nb.cells=[nbformat.v4.new_markdown_cell(f'# Experiment14 — `{status}`\n\nMột notebook cho screening và full CV. Run All chỉ đọc saved results, không train/install/submit.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport sys,json,pandas as pd\nROOT=Path.cwd() if (Path.cwd()/'results').exists() else Path.cwd().parent\nOUT=ROOT/'results/evaluations/experiment14_generator_te'\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\ndef saved(name):\n    return json.loads((OUT/name).read_text(encoding='utf-8'))\nprint('Saved artifacts only;0 fits')")]
    for i,(title,name) in enumerate(sections,1):
        nb.cells.append(nbformat.v4.new_markdown_cell(f'## {i}. {title}'))
        if (OUT/name).exists():nb.cells.append(nbformat.v4.new_code_cell(f"display(pd.read_csv(OUT/{name!r}))" if name.endswith('.csv') else f'display(saved({name!r}))'))
        else:nb.cells.append(nbformat.v4.new_markdown_cell('Phase chưa thực thi vì điều kiện mở stage chưa đạt; không có metrics.'))
    nb.cells.append(nbformat.v4.new_markdown_cell('### Methodological limitations\n\nGenerator mechanism:unverified_hypothesis. Train/test marginals chỉ descriptive. Screening dùng development labels, không independent confirmation; bootstrap conditional không sửa selection bias. Không forecast Public0.955. Giữ nguyên negative results, không thêm variants.'))
    if (OUT/'screening_deltas.png').exists():nb.cells.append(nbformat.v4.new_code_cell("from IPython.display import Image,display\ndisplay(Image(filename=str(OUT/'screening_deltas.png')))") )
    if path.exists():
        existing=nbformat.read(path,as_version=4)
        raise RuntimeError('Notebook đã tồn tại; cập nhật in-place cần preserve cell IDs thay vì regenerate.')
    nbformat.write(nb,path)
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}']
    client=None;executed=0;errors=[]
    with (OUT/'notebook_kernel.log').open('w',encoding='utf-8') as log:
        try:
            km.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            client=km.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for c in nb.cells:
                if c.cell_type!='code':continue
                c.outputs=[]
                def capture(m):
                    if m['header']['msg_type'] in ['stream','display_data','execute_result','error']:c.outputs.append(nbformat.v4.output_from_msg(m))
                reply=client.execute_interactive(c.source,timeout=120,output_hook=capture);c.execution_count=reply['content']['execution_count'];executed+=1
                if reply['content']['status']!='ok':errors.append(reply['content']);break
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
            if client is not None:client.stop_channels()
    nbformat.validate(nb);nbformat.write(nb,path)
    save_json(OUT/'notebook_execution.json',dict(passed=not errors,executed_code_cells=executed,errors=errors,main_fits=0,package_installs=0))
    assert not errors
    before=read(OUT/'input_manifest.json');changed=[p for p,h in before.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h]
    save_json(OUT/'artifact_integrity.json',dict(passed=not changed,existing_files_checked=len(before),changed=changed))
    assert not changed,changed
    files=[q for q in OUT.rglob('*') if q.is_file() and q.name!='artifact_manifest.json']+[path,ROOT/'scripts/run_experiment14_generator_te.py',ROOT/'src/experiment14_features.py',ROOT/'tests/test_experiment14_features.py']
    (OUT/'files_created.md').write_text('# Experiment14 files\n\n'+'\n'.join('- `'+str(q.relative_to(ROOT))+'`' for q in files)+'\n',encoding='utf-8');files.append(OUT/'files_created.md')
    save_json(OUT/'artifact_manifest.json',{str(q.relative_to(ROOT)):sha256(q) for q in files})
    print('Notebook executed',executed,'status',status,'prior files unchanged',len(before),flush=True)


def main():
    parser=argparse.ArgumentParser()
    for flag in ['preflight','audit','screen','full-cv','report']:parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--worker',type=Path);args=parser.parse_args()
    if args.worker:worker(args.worker);return
    if args.preflight:preflight()
    if args.audit:audit()
    if args.screen:screen()
    if args.full_cv:full_cv()
    if args.report:report()


if __name__=='__main__':main()
