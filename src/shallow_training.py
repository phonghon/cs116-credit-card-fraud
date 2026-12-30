"""Adapter LightGBM có diagnostics; tái sử dụng preprocessing và CV orchestration."""
import gc
from pathlib import Path
from time import perf_counter
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from src.common import fit_schema,transform,save_json
from scripts import run_cv as cv


def convergence(best,evaluated,cap,stop_at):
    triggered=stop_at is not None and stop_at<cap
    limited=not triggered and evaluated>=cap
    ratio=best/cap
    return dict(best_iteration=best,max_rounds=cap,evaluated_rounds=evaluated,round_ratio=ratio,
                early_stopping_triggered=triggered,stop_at_iteration=stop_at,
                cap_limited=limited,near_cap_warning=ratio>=.9,
                convergence_status='inconclusive_due_to_cap' if limited else ('near_cap_warning' if triggered and ratio>=.9 else 'no_cap_warning' if triggered else 'unknown_stop'))


def tree_depth(node):
    if 'leaf_value' in node:return 0
    return 1+max(tree_depth(node['left_child']),tree_depth(node['right_child']))


def inspect_model(model):
    data=model.booster_.dump_model()
    depths=[tree_depth(t['tree_structure']) for t in data['tree_info']]
    leaves=[t['num_leaves'] for t in data['tree_info']]
    return dict(tree_count=len(depths),actual_depth_min=min(depths),actual_depth_max=max(depths),actual_depth_mean=float(np.mean(depths)),
                actual_leaves_min=min(leaves),actual_leaves_max=max(leaves),actual_leaves_mean=float(np.mean(leaves)),
                model_text_bytes=len(model.booster_.model_to_string().encode('utf-8')))


def inner_fit(tx,ty,vx,vy,params,patience):
    """Chỉ nhận inner data. Capture exception cả natural stop và final-cap check."""
    history={};state={'stop_at':None}
    stop=lgb.early_stopping(patience,first_metric_only=True,verbose=False)
    def tracked_stop(env):
        try:stop(env)
        except lgb.callback.EarlyStopException:
            state['stop_at']=env.iteration+1
            raise
    tracked_stop.order=stop.order
    tracked_stop.before_iteration=stop.before_iteration
    model=lgb.LGBMClassifier(**params)
    started=perf_counter()
    try:
        model.fit(tx,ty,categorical_feature=list(fit_schema(tx)['categories']),eval_X=vx,eval_y=vy,eval_metric='auc',
                  callbacks=[lgb.record_evaluation(history),tracked_stop])
        seconds=perf_counter()-started
        curve=next(iter(history.values()))['auc']
        best=int(model.best_iteration_ or params['n_estimators'])
        result=dict(**convergence(best,len(curve),params['n_estimators'],state['stop_at']),
                    inner_best_auc=float(roc_auc_score(vy,model.predict_proba(vx)[:,1])),
                    inner_training_auc=float(roc_auc_score(ty,model.predict_proba(tx)[:,1])),
                    inner_training_seconds=seconds,inner_model=inspect_model(model))
        return result,curve
    finally:
        del model;gc.collect()


def outer_fit(tx,ty,vx,params,rounds):
    """Không có outer validation labels hoặc eval_set; predict outer đúng một lần."""
    model=lgb.LGBMClassifier(**dict(params,n_estimators=rounds))
    started=perf_counter()
    try:
        model.fit(tx,ty)
        seconds=perf_counter()-started
        prediction=model.predict_proba(vx)[:,1]
        auc=float(roc_auc_score(ty,model.predict_proba(tx)[:,1]))
        return prediction,seconds,auc,inspect_model(model)
    finally:
        del model;gc.collect()


def run_fold(frame,y,splits,fold,kind,parameters,config):
    if kind!='lightgbm':raise ValueError('Stage4A1 chỉ LightGBM')
    started=perf_counter()
    ti,vi,it,iv=[splits[f'{k}_{fold}'] for k in ['outer_train','outer_valid','inner_train','inner_valid']]
    with cv.MemorySample() as memory:
        inner_schema=fit_schema(frame.iloc[it]);tx=transform(frame.iloc[it],inner_schema);vx=transform(frame.iloc[iv],inner_schema)
        cv.require_memory('inner shallow fit',config['minimum_phase_available_mib'])
        inner,curve=inner_fit(tx,y[it],vx,y[iv],parameters,config['early_stopping_rounds'])
        path=Path(config['output_dir'])/'learning_curves'/f"{config['experiment_name']}_fold{fold}.json"
        save_json(path,dict(iterations=list(range(1,len(curve)+1)),inner_validation_auc=curve))
        del tx,vx,curve;gc.collect()
        outer_schema=fit_schema(frame.iloc[ti]);tx=transform(frame.iloc[ti],outer_schema);vx=transform(frame.iloc[vi],outer_schema)
        cv.require_memory('outer shallow refit',config['minimum_phase_available_mib'])
        prediction,seconds,training_auc,model_info=outer_fit(tx,y[ti],vx,parameters,inner['best_iteration'])
        del tx,vx;gc.collect()
    if not np.isfinite(prediction).all() or not ((prediction>=0)&(prediction<=1)).all():raise ValueError('Prediction không hợp lệ')
    if model_info['actual_depth_max']>parameters['max_depth'] or model_info['actual_leaves_max']>parameters['num_leaves']:raise ValueError('Cấu trúc cây vượt grid')
    if model_info['tree_count']!=inner['best_iteration']:raise ValueError('Số trees thực tế không khớp selected rounds; cần điều tra')
    row=dict(fold=fold,seed=config['seed'],config_id=config['config_id'],num_leaves=parameters['num_leaves'],max_depth=parameters['max_depth'],
             **inner,outer_model=model_info,outer_training_auc=training_auc,
             roc_auc=float(roc_auc_score(y[vi],prediction)),average_precision=float(average_precision_score(y[vi],prediction)),
             outer_refit_seconds=seconds,training_seconds=inner['inner_training_seconds']+seconds,wall_seconds=perf_counter()-started,
             training_samples=len(ti),validation_samples=len(vi),training_distribution=cv.class_distribution(y[ti]),validation_distribution=cv.class_distribution(y[vi]),
             inner_seed=config['seed']+fold,inner_schema=inner_schema,outer_schema=outer_schema,learning_curve=str(path),**memory.result)
    return row,prediction
