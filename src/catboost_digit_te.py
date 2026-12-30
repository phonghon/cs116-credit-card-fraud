"""Experiment12: native categories, nested selection, paired diagnostics; encoder reuse."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from src.common import ROOT
from src.digit_key_target_encoder import FEATURE_NAMES, crossfit_encode

OUT = ROOT / 'results/evaluations/experiment12_catboost/resumed_20261115'
PROTOCOL = ROOT / 'configs/experiment12_catboost_protocol.json'
CATS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']


def native_frame(frame, features):
    if frame.columns.tolist() != features or len(features) != 42:
        raise ValueError('Cần đúng ordered42 features')
    result = frame.copy()
    for name in CATS:
        if result[name].isna().any():
            raise ValueError('Unexpected missing native category; không tự impute')
        # Raw labels, không dùng pandas category codes hoặc numeric remapping.
        result[name] = result[name].astype(str).astype(object)
        if not result[name].map(lambda x: isinstance(x, str)).all():
            raise ValueError('Categorical values phải strings')
    if not all(result[c].dtype == np.dtype('float64') for c in FEATURE_NAMES):
        raise ValueError('TE phải float64 numeric')
    if not np.isfinite(result[FEATURE_NAMES].to_numpy()).all():
        raise ValueError('TE nonfinite')
    return result


def prepare(frame, ti, vi, training_y, features, check=None):
    a, b, diagnostics, proof, assigned = crossfit_encode(
        frame.iloc[ti], training_y, frame.iloc[vi], ti, vi, check=check)
    tx = pd.concat([frame.iloc[ti], pd.DataFrame(a, index=frame.index[ti], columns=FEATURE_NAMES)], axis=1)
    vx = pd.concat([frame.iloc[vi], pd.DataFrame(b, index=frame.index[vi], columns=FEATURE_NAMES)], axis=1)
    return native_frame(tx, features), native_frame(vx, features), diagnostics, proof, assigned


def select_inner(rows):
    by_depth = {row['depth']: row for row in rows}
    if set(by_depth) != {2, 4} or len(rows) != 2:
        raise ValueError('Cần đúng hai depth candidates')
    # Conservative predeclared convergence gate: cả hai inner fits phải valid.
    if any(not row['converged'] for row in rows):
        raise RuntimeError('cap_hit_inconclusive: inner selection chưa đủ convergence')
    chosen = by_depth[4] if by_depth[4]['best_auc'] - by_depth[2]['best_auc'] > 1e-5 else by_depth[2]
    rounds = int(chosen['best_iteration_index']) + 1
    if not 1 <= rounds <= 6000:
        raise ValueError('Invalid best index/refit rounds')
    return dict(depth=chosen['depth'], rounds=rounds, best_iteration_index=chosen['best_iteration_index'],
                inner_best_auc=chosen['best_auc'])


def blend(a1, catboost):
    a1, catboost = np.asarray(a1), np.asarray(catboost)
    if a1.shape != catboost.shape or not np.isfinite(a1).all() or not np.isfinite(catboost).all():
        raise ValueError('Paired probability shape/finite khác')
    if not ((a1 >= 0) & (a1 <= 1) & (catboost >= 0) & (catboost <= 1)).all():
        raise ValueError('Probability ngoài[0,1]')
    return .5 * a1 + .5 * catboost


def metrics(y, p):
    return dict(roc_auc=float(roc_auc_score(y, p)), average_precision=float(average_precision_score(y, p)))


def practical_gate(seed_summaries, valid=True):
    if set(seed_summaries) != {'42', '2026'}:
        return dict(passed=False, evaluated=False, reason='Incomplete OOF')
    checks = {seed: dict(mean_delta=s['mean_delta_auc'] >= .0005,
                        positive_folds=s['positive_folds'] >= 2,
                        worst_fold=s['worst_delta_auc'] >= -.001) for seed, s in seed_summaries.items()}
    passed = valid and all(all(c.values()) for c in checks.values())
    return dict(passed=passed, evaluated=True, checks=checks, valid_methodology=valid,
                status='primary_blend_improvement_candidate' if passed else 'primary_not_selected',
                practical_not_significance_test=True)


def score_digest(model, frame):
    return hashlib.sha256(model.get_leaf_values().tobytes() + model.predict_proba(frame, thread_count=2).tobytes()).hexdigest()


def weighted_rank_auc(code, positive, negative, positive_weights, negative_weights, size):
    p = np.bincount(code[positive], weights=positive_weights, minlength=size)
    n = np.bincount(code[negative], weights=negative_weights, minlength=size)
    return float(np.sum(p * (np.cumsum(n)-.5*n)) / (np.sum(positive_weights)*np.sum(negative_weights)))


def bootstrap_seed(oof, checkpoint, replicates=2000, check=None):
    """Exact paired stratified multinomial row bootstrap, weighted tie-aware AUC.

    Mỗi replicate giữ class counts trong mỗi outer fold; cùng row weights
    cho ba prediction vectors. Reuse sorted ranks, không sort lại2000 lần.
    """
    import json
    from src.common import save_json
    checkpoint = Path(checkpoint)
    rng = np.random.default_rng(110731)
    deltas, secondary = [], []
    if checkpoint.exists():
        old = json.loads(checkpoint.read_text(encoding='utf-8'))
        deltas, secondary = old['primary_deltas'], old['secondary_deltas']
        rng.bit_generator.state = old['rng_state']
    folds = []
    for fold in [1, 2, 3]:
        part = oof.loc[oof.fold == fold]
        y = part.y_true.to_numpy(); pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
        codes = [np.unique(part[c].to_numpy(), return_inverse=True)[1] for c in ['a1', 'catboost', 'blend']]
        folds.append((pos, neg, codes, [int(code.max()) + 1 for code in codes]))
    for i in range(len(deltas), replicates):
        if check: check()
        primary_fold, secondary_fold = [], []
        for pos, neg, codes, sizes in folds:
            pw = np.bincount(rng.integers(len(pos), size=len(pos)), minlength=len(pos))
            nw = np.bincount(rng.integers(len(neg), size=len(neg)), minlength=len(neg))
            aucs = []
            for code, size in zip(codes, sizes):
                aucs.append(weighted_rank_auc(code, pos, neg, pw, nw, size))
            primary_fold.append(aucs[2] - aucs[0]); secondary_fold.append(aucs[1] - aucs[0])
        deltas.append(float(np.mean(primary_fold))); secondary.append(float(np.mean(secondary_fold)))
        if (i + 1) % 100 == 0 or i + 1 == replicates:
            save_json(checkpoint, dict(primary_deltas=deltas, secondary_deltas=secondary, rng_state=rng.bit_generator.state))
    return dict(replicates=len(deltas), rng_seed=110731, strata='outer_fold,target within seed',
        estimator='mean3 fold paired AUC deltas', primary_ci95=np.quantile(deltas, [.025, .975]).tolist(),
        secondary_ci95=np.quantile(secondary, [.025, .975]).tolist(),
        conditional_fixed_predictions=True, retraining_variability_included=False)
