"""Một fit riêng, CPU2; parent giám sát và terminate khi resource/time guard."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from time import perf_counter
import joblib
import json
import numpy as np
from catboost import CatBoostClassifier, Pool
from src.common import save_json, sha256
from src.catboost_digit_te import CATS, metrics


def run(job_path):
    meta = json.loads(Path(job_path).read_text(encoding='utf-8'))
    if sha256(meta['data_path']) != meta['data_sha256']:
        raise ValueError('Phase cache hash khác')
    job = dict(joblib.load(meta['data_path']), **meta)
    prefix = Path(job['prefix'])
    if prefix.with_suffix('.json').exists():
        raise FileExistsError('Worker không overwrite completed fit')
    train_pool = Pool(job['tx'], label=job['y'], cat_features=CATS, thread_count=2)
    # Refit validation pool KHÔNG có labels, không được truyền làm eval_set.
    valid_pool = Pool(job['vx'], cat_features=CATS, thread_count=2)
    model = CatBoostClassifier(**job['params'])
    save_json(str(prefix) + '_before_fit.json', dict(parameters=model.get_params(),
        mode=job['mode'], training_rows=len(job['tx']), validation_rows=len(job['vx']),
        feature_names=train_pool.get_feature_names(), native_categorical_indices=train_pool.get_cat_feature_indices(),
        job_sha256=sha256(job_path), protocol_sha256=job['protocol_sha256'],
        evaluation_labels_available=job['mode']=='inner'))
    kwargs = dict(verbose=100)
    if job['mode'] == 'inner':
        kwargs.update(eval_set=Pool(job['vx'], label=job['yv'], cat_features=CATS, thread_count=2),
                      early_stopping_rounds=200, use_best_model=True)
    else:
        if 'yv' in job:
            raise ValueError('Outer refit payload không được có V labels')
        kwargs.update(use_best_model=False)
    started = perf_counter()
    model.fit(train_pool, **kwargs)
    seconds = perf_counter()-started
    p = model.predict_proba(valid_pool, thread_count=2)[:, 1]
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError('Invalid model probabilities')
    np.save(str(prefix) + '_prediction.npy', p)
    curve = model.get_evals_result()
    result = dict(mode=job['mode'], depth=job['params']['depth'], training_seconds=seconds,
        tree_count=int(model.tree_count_), resolved_parameters=model.get_all_params(),
        probability_sha256=sha256(str(prefix) + '_prediction.npy'), protocol_sha256=job['protocol_sha256'],
        payload_sha256=sha256(job_path), eval_set_used=job['mode']=='inner')
    result['feature_importance'] = model.get_feature_importance(thread_count=2).tolist()
    if job['mode'] == 'inner':
        auc_curve = curve['validation']['AUC']
        best = int(model.get_best_iteration()); evaluated = len(auc_curve)
        result.update(best_iteration_index=best, best_auc=float(model.get_best_score()['validation']['AUC']),
            evaluated_iterations=evaluated, converged=evaluated < 6000 and evaluated-best-1 >= 200,
            cap_hit=evaluated >= 6000, selected_rounds=best+1,
            stop_reason='early_stopping' if evaluated < 6000 else 'cap_hit_inconclusive')
        if model.tree_count_ != best+1:
            raise ValueError('best_iteration/tree_count off-by-one')
    else:
        if model.tree_count_ != job['params']['iterations']:
            raise ValueError('Refit actual rounds khác selected rounds')
        result.update(training_auc=metrics(job['y'], model.predict_proba(train_pool, thread_count=2)[:, 1])['roc_auc'],
                      stop_reason='fixed_selected_rounds', evaluated_iterations=int(model.tree_count_))
    save_json(str(prefix) + '_curve.json', curve)
    model.save_model(str(prefix) + '.cbm')
    result['model_sha256'] = sha256(str(prefix) + '.cbm')
    result['curve_sha256'] = sha256(str(prefix) + '_curve.json')
    save_json(prefix.with_suffix('.json'), result)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
