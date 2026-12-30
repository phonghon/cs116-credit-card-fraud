"""Stage 4A1.5: 5-fold rounds calibration, full refit và candidate submission."""
import argparse
import gc
import logging
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,load_config,load_data,fit_schema,transform,save_json,sha256,check_raw_schema
from scripts import run_cv as cv
from scripts.run_stage4a import parameters
from scripts.run_baseline import validate_submission
from src.shallow_training import convergence,inspect_model
import lightgbm as lgb
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score

OUT=ROOT/'results/evaluations/stage4a_final'
MODEL=ROOT/'results/models/lightgbm_s2_final.joblib'
SCHEMA=ROOT/'results/models/lightgbm_s2_final_schema.json'
SUBMISSION=ROOT/'results/submissions/submission_s2_shallow.csv'


def preserve():
    old=cv.read_json(OUT/'prior_stages_snapshot.json')
    changed=[p for p,h in old.items() if not (ROOT/p).exists() or sha256(ROOT/p)!=h]
    save_json(OUT/'preservation.json',dict(files_checked=len(old),unchanged=not changed,changed=changed))
    if changed:raise ValueError(f'Artifacts cũ thay đổi: {changed}')


def select_rounds(rows):
    values=np.array([r['best_iteration'] for r in rows],dtype=int)
    if len(values)!=5 or {r['fold'] for r in rows}!={1,2,3,4,5} or np.any(values<1) or np.any(values>6000):raise ValueError('Cần đủ 5 best iterations hợp lệ')
    return dict(rule='Median của cả 5 best iterations; không scale, không chọn theo điểm fold',best_iterations=values.tolist(),mean=float(values.mean()),median=float(np.median(values)),std_ddof1=float(values.std(ddof=1)),minimum=int(values.min()),maximum=int(values.max()),final_rounds=int(np.median(values)),cap_limited_folds=[r['fold'] for r in rows if r['cap_limited']],interpretation='Calibration dùng validation để chọn rounds; scores không phải independent test estimate và không thay thế Stage4A1.')


def calibration_fit(tx,ty,vx,vy,params):
    history={};state={'stop_at':None};stop=lgb.early_stopping(200,first_metric_only=True,verbose=False)
    def tracked(env):
        try:stop(env)
        except lgb.callback.EarlyStopException:
            state['stop_at']=env.iteration+1;raise
    tracked.order=stop.order;tracked.before_iteration=stop.before_iteration
    model=lgb.LGBMClassifier(**params);start=perf_counter()
    try:
        model.fit(tx,ty,categorical_feature=list(fit_schema(tx)['categories']),eval_X=vx,eval_y=vy,eval_metric='auc',callbacks=[lgb.record_evaluation(history),tracked])
        seconds=perf_counter()-start;p=model.predict_proba(vx)[:,1]
        curve=next(iter(history.values()))['auc'];best=int(model.best_iteration_ or params['n_estimators'])
        return dict(**convergence(best,len(curve),6000,state['stop_at']),roc_auc=float(roc_auc_score(vy,p)),average_precision=float(average_precision_score(vy,p)),training_seconds=seconds,model_info=inspect_model(model)),curve
    finally:del model;gc.collect()


def preflight():
    load_config();preserve()
    protocol=cv.read_json(ROOT/'configs/stage4_protocol.json');params=parameters(protocol,'S2')
    if params['num_leaves']!=4 or params['max_depth']!=2 or params['min_child_samples']!=50:raise ValueError('Không đúng S2')
    manifest=cv.read_json(ROOT/'results/evaluations/stage4a/artifact_manifest.json')
    if any(sha256(ROOT/p)!=h for p,h in manifest.items()):raise ValueError('Manifest Stage4A1 không khớp')
    summary=cv.read_json(ROOT/'results/evaluations/stage4a/experiment_summary.json')
    if summary['selection']['S2']['status']!='improvement_candidate':raise ValueError('S2 chưa đủ bằng chứng từ Stage4A1')
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
    from scripts.run_hpo import reference
    for seed in [42,2026]:
        splits,_,_=reference(seed);cv.validate_splits(splits,truth.is_fraud.to_numpy())
        oof=pd.read_csv(ROOT/f'results/evaluations/stage4a/oof_shallow_4_seed{seed}.csv');rows=cv.read_json(ROOT/f'results/evaluations/stage4a/fold_results_shallow_4_seed{seed}.json')
        cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,rows);np.testing.assert_array_equal(oof.id,truth.id)
        if any(r['parameters']!=params or r['cap_limited'] for r in rows):raise ValueError('S2 parameters/convergence khác')
    config=dict(parameters=params,features=protocol['features'],n_splits=5,split_seed=42,shuffle=True,patience=200,rounds_rule='median_all_5_folds_no_scaling',limits=protocol['resource_limits'],raw_sha256={n:sha256(ROOT/f'data/raw/{n}.csv') for n in ['train','test','sample_submission']},versions={p:cv.metadata.version(p) for p in ['lightgbm','pandas','numpy','scikit-learn','joblib']},notes='Không dùng LB để tuning. Một số diễn giải protocol cũ chứa dấu ? do encoding; numeric params/features không bị thay đổi và được giữ nguyên.')
    lock=OUT/'calibration_config.json'
    if lock.exists() and cv.read_json(lock)!=config:raise ValueError('Config khác checkpoint')
    save_json(lock,config);save_json(OUT/'preflight.json',dict(valid=True,S2=summary['selection']['S2'],references={k:v for k,v in summary['experiments'].items() if v['config_id']=='S2'},config=config))
    return config


def calibrate(frame,y,config):
    splits={}
    for fold,(ti,vi) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(frame,y),1):splits[f'train_{fold}']=ti;splits[f'validation_{fold}']=vi
    path=OUT/'calibration_splits.npz'
    if path.exists():
        saved=dict(np.load(path))
        if set(saved)!=set(splits) or any(not np.array_equal(saved[k],splits[k]) for k in splits):raise ValueError('Splits checkpoint khác')
    else:np.savez_compressed(path,**splits)
    rows=[]
    for fold in range(1,6):
        path=OUT/f'calibration_fold{fold}.json'
        if path.exists():rows.append(cv.read_json(path));continue
        ti,vi=splits[f'train_{fold}'],splits[f'validation_{fold}']
        save_json(OUT/'run_state.json',dict(status='running',phase='calibration',fold=fold))
        schema=fit_schema(frame.iloc[ti]);tx=transform(frame.iloc[ti],schema);vx=transform(frame.iloc[vi],schema)
        cv.require_memory(f'calibration fold {fold}',config['limits']['minimum_phase_available_mib'])
        with cv.MemorySample() as mem:row,curve=calibration_fit(tx,y[ti],vx,y[vi],config['parameters'])
        row.update(fold=fold,training_samples=len(ti),validation_samples=len(vi),training_distribution=cv.class_distribution(y[ti]),validation_distribution=cv.class_distribution(y[vi]),schema=schema,**mem.result)
        save_json(OUT/f'calibration_curve{fold}.json',dict(validation_auc=curve));save_json(path,row);rows.append(row)
        del tx,vx,curve;gc.collect();logging.info('Calibration fold %d: AUC=%.8f AP=%.6f rounds=%d cap=%s',fold,row['roc_auc'],row['average_precision'],row['best_iteration'],row['cap_limited'])
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in rows]).to_csv(OUT/'final_cv_results.csv',index=False)
    selected=select_rounds(rows);save_json(OUT/'final_rounds_selection.json',selected)
    return selected


def prediction_stats(p):
    return dict(mean=float(np.mean(p)),std=float(np.std(p)),median=float(np.median(p)),quantiles=dict(zip(['min','p01','p25','p50','p75','p99','max'],np.quantile(p,[0,.01,.25,.5,.75,.99,1]).tolist())))


def validate_saved():
    config=cv.read_json(OUT/'calibration_config.json');metrics=cv.read_json(OUT/'final_training_metrics.json')
    if sha256(MODEL)!=metrics['model_sha256']:raise ValueError('Model checksum khác')
    for name,h in config['raw_sha256'].items():
        if sha256(ROOT/f'data/raw/{name}.csv')!=h:raise ValueError('Raw data thay đổi')
    bundle=joblib.load(MODEL)
    test=pd.read_csv(ROOT/'data/raw/test.csv');sample=pd.read_csv(ROOT/'data/raw/sample_submission.csv')
    status=validate_submission(SUBMISSION,test,sample,load_config())
    p=bundle['model'].predict_proba(transform(test[config['features']].iloc[:1000],bundle['schema']))[:,1]
    np.testing.assert_allclose(p,pd.read_csv(SUBMISSION).is_fraud.to_numpy()[:1000],rtol=1e-12,atol=1e-12)
    preserve();return status


def run(validate_only=False):
    if validate_only:
        status=validate_saved();logging.info('Submission validation: %s',status);return
    config=preflight()
    if SUBMISSION.exists() and not (OUT/'submission_validation.json').exists():raise FileExistsError('Submission đã có; không ghi đè file chưa xác minh')
    if MODEL.exists() and not (OUT/'final_training_metrics.json').exists():raise FileExistsError('Model đã có; không ghi đè khi thiếu provenance')
    save_json(OUT/'resource_audit.json',dict(before=cv.resources(),limits=config['limits']))
    cv.require_memory('Final S2 trước load',config['limits']['minimum_start_available_mib'])
    train,test,sample=load_data();features=check_raw_schema(train,test,sample,load_config())
    if features!=config['features'] or len(train)!=699960:raise ValueError('Feature order/rows khác')
    frame=train[features];y=train.is_fraud.astype('uint8').to_numpy()
    selected=calibrate(frame,y,config)
    full_params=dict(config['parameters'],n_estimators=selected['final_rounds'])
    save_json(OUT/'final_model_config.json',dict(parameters=full_params,features=features,rows=len(train),rounds_selection=selected,library_version=lgb.__version__,python_executable=sys.executable))
    if MODEL.exists():
        metrics=cv.read_json(OUT/'final_training_metrics.json')
        if sha256(MODEL)!=metrics['model_sha256']:raise ValueError('Model checkpoint thay đổi')
        bundle=joblib.load(MODEL);model,schema=bundle['model'],bundle['schema']
    else:
        schema=fit_schema(frame);tx=transform(frame,schema)
        cv.require_memory('Full-data final S2',config['limits']['minimum_phase_available_mib']);save_json(OUT/'run_state.json',dict(status='running',phase='full_training',rounds=selected['final_rounds']))
        with cv.MemorySample() as mem:
            model=lgb.LGBMClassifier(**full_params);start=perf_counter();model.fit(tx,y,categorical_feature=list(schema['categories']));seconds=perf_counter()-start
            info=inspect_model(model)
        if info['tree_count']!=selected['final_rounds']:raise ValueError('Final tree count khác rounds')
        joblib.dump(dict(model=model,schema=schema,config=full_params),MODEL,compress=3);save_json(SCHEMA,schema)
        metrics=dict(rows=len(train),features=len(features),final_rounds=selected['final_rounds'],training_seconds=seconds,model_bytes=MODEL.stat().st_size,model_sha256=sha256(MODEL),model_info=info,**mem.result)
        save_json(OUT/'final_training_metrics.json',metrics);del tx;gc.collect()
    vx=transform(test[features],schema);prediction=model.predict_proba(vx)[:,1]
    saved=joblib.load(MODEL);np.testing.assert_allclose(saved['model'].predict_proba(vx.iloc[:1000])[:,1],prediction[:1000],rtol=1e-12,atol=1e-12);del saved
    expected=sample.copy();expected['is_fraud']=prediction
    if SUBMISSION.exists():np.testing.assert_allclose(pd.read_csv(SUBMISSION).is_fraud,prediction,rtol=1e-12,atol=1e-12)
    else:expected.to_csv(SUBMISSION,index=False)
    status=validate_submission(SUBMISSION,test,sample,load_config());save_json(OUT/'submission_validation.json',status)
    diagnostics=dict(test=prediction_stats(prediction),unknown_test_categories={c:int((test[c].notna()&vx[c].isna()).sum()) for c in schema['categories']},S2_oof={str(seed):prediction_stats(pd.read_csv(ROOT/f'results/evaluations/stage4a/oof_shallow_4_seed{seed}.csv').prediction.to_numpy()) for seed in [42,2026]},notes='So sánh phân phối chỉ là diagnostic; không tune trên test, không suy ra tốt hơn hoặc Public Score.')
    save_json(OUT/'prediction_diagnostics.json',diagnostics)
    pd.DataFrame(dict(feature=features,gain=model.booster_.feature_importance('gain'),split=model.booster_.feature_importance('split'))).sort_values('gain',ascending=False).to_csv(OUT/'feature_importance.csv',index=False)
    preserve();save_json(OUT/'run_state.json',dict(status='complete',submission_ready=True,submission_path=str(SUBMISSION),after=cv.resources()))
    logging.info('Candidate ready: %s (%d rows), final rounds=%d',SUBMISSION,len(test),selected['final_rounds'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--validate-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()],force=True)
    try:run(args.validate_only)
    except Exception as exc:
        state=cv.read_json(OUT/'run_state.json') if (OUT/'run_state.json').exists() else dict(phase='preflight')
        state.update(status='blocked_memory' if isinstance(exc,MemoryError) else 'failed',error=f'{type(exc).__name__}: {exc}',resources=cv.resources());save_json(OUT/'run_state.json',state);logging.exception('Final S2 dừng, giữ checkpoints');sys.exit(2 if isinstance(exc,MemoryError) else 1)
