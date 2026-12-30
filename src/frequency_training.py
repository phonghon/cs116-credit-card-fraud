"""Adapter fit encoder trong từng phase; reuse inner_fit/outer_fit S2 cũ."""
import gc
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from src.common import fit_schema, transform, save_json
from src.frequency_encoding import FrequencyEncoder
from src import shallow_training as shallow
from scripts import run_cv as cv

ORIGINAL_INSPECT = shallow.inspect_model


def inspect_with_importance(model):
    info = ORIGINAL_INSPECT(model)
    info['feature_importance_gain'] = dict(zip(model.booster_.feature_name(),model.booster_.feature_importance('gain').tolist()))
    return info


def index_hash(indices):
    return hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest()


def prepare_phase(frame, training_indices, validation_indices, columns, phase):
    """Không nhận labels; mapping chỉ thấy training_indices của phase hiện tại."""
    if np.intersect1d(training_indices, validation_indices).size:
        raise ValueError('Training/validation indices giao nhau')
    training,validation = frame.iloc[training_indices],frame.iloc[validation_indices]
    encoder = FrequencyEncoder(columns)
    tx = encoder.fit_transform(training); vx = encoder.transform(validation)
    schema = fit_schema(tx)
    tx,vx = transform(tx,schema),transform(vx,schema)
    diagnostics=[]
    for c,new in zip(columns,encoder.new_features):
        a,b=tx[new].to_numpy(),vx[new].to_numpy()
        counts=encoder.counts[c]
        diag=dict(phase=phase,feature=c,encoded_feature=new,training_rows=len(training),validation_rows=len(validation),
                  encoder_fit_index_sha256=index_hash(training_indices),validation_index_sha256=index_hash(validation_indices),
                  mapping_unique=len(counts),mapping_count_sum=int(counts.sum()),
                  singleton_training_rows=int((counts==1).sum()),zero_training_rows=int((a==0).sum()),
                  singleton_training_ratio=float((a==0).mean()),
                  unseen_validation_rows=int((~validation[c].isin(counts.index)).sum()),
                  unseen_validation_ratio=float((~validation[c].isin(counts.index)).mean()),zero_validation_rows=int((b==0).sum()))
        for label,values in [('training',a),('validation',b)]:
            diag.update({f'{label}_mean':float(values.mean()),f'{label}_std':float(values.std()),
                         f'{label}_min':float(values.min()),f'{label}_max':float(values.max()),
                         f'{label}_q50':float(np.quantile(values,.5)),f'{label}_q90':float(np.quantile(values,.9)),f'{label}_q99':float(np.quantile(values,.99))})
        diagnostics.append(diag)
    return tx,vx,schema,diagnostics


def run_fold(frame,y,splits,fold,kind,parameters,config):
    if kind!='lightgbm' or len(frame.columns)!=24:raise ValueError('Cần original S2 24 features')
    started=perf_counter()
    ti,vi,it,iv=[splits[f'{k}_{fold}'] for k in ['outer_train','outer_valid','inner_train','inner_valid']]
    with cv.MemorySample() as memory:
        cv.require_memory('inner frequency preprocessing',config['minimum_phase_available_mib'])
        tx,vx,inner_schema,inner_diagnostics=prepare_phase(frame,it,iv,config['frequency_columns'],'inner')
        cv.require_memory('inner frequency fit',config['minimum_phase_available_mib'])
        inner,curve=shallow.inner_fit(tx,y[it],vx,y[iv],parameters,config['early_stopping_rounds'])
        path=Path(config['output_dir'])/'learning_curves'/f"{config['experiment_name']}_fold{fold}.json"
        save_json(path,dict(iterations=list(range(1,len(curve)+1)),inner_validation_auc=curve))
        del tx,vx,curve;gc.collect()
        cv.require_memory('outer frequency preprocessing',config['minimum_phase_available_mib'])
        tx,vx,outer_schema,outer_diagnostics=prepare_phase(frame,ti,vi,config['frequency_columns'],'outer')
        cv.require_memory('outer frequency refit',config['minimum_phase_available_mib'])
        prediction,seconds,training_auc,model_info=shallow.outer_fit(tx,y[ti],vx,parameters,inner['best_iteration'])
        del tx,vx;gc.collect()
    if not np.isfinite(prediction).all() or not ((prediction>=0)&(prediction<=1)).all():raise ValueError('Prediction không hợp lệ')
    if model_info['actual_depth_max']>parameters['max_depth'] or model_info['actual_leaves_max']>parameters['num_leaves']:raise ValueError('Cấu trúc cây khác S2')
    if model_info['tree_count']!=inner['best_iteration']:raise ValueError('Số trees khác inner best')
    row=dict(fold=fold,seed=config['seed'],config_id='A1',num_leaves=parameters['num_leaves'],max_depth=parameters['max_depth'],
             **inner,outer_model=model_info,outer_training_auc=training_auc,
             roc_auc=float(roc_auc_score(y[vi],prediction)),average_precision=float(average_precision_score(y[vi],prediction)),
             outer_refit_seconds=seconds,training_seconds=inner['inner_training_seconds']+seconds,wall_seconds=perf_counter()-started,
             training_samples=len(ti),validation_samples=len(vi),training_distribution=cv.class_distribution(y[ti]),validation_distribution=cv.class_distribution(y[vi]),
             inner_seed=config['seed']+fold,inner_schema=inner_schema,outer_schema=outer_schema,learning_curve=str(path),
             encoding_diagnostics=inner_diagnostics+outer_diagnostics,**memory.result)
    return row,prediction
