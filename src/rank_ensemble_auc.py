"""Evaluate fixed rank ensembles on aligned local OOF anchors."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from scripts.prepare_r21_zero_fraud_zones import FEATURES, park_zone, rank01, zone_mask


OOF_PATHS = {
    "A1": "experiment10_digit_te/oof_digit_te_seed{seed}.csv",
    "X1": "experiment19_xgboost_digit_te/oof_X1_seed{seed}.csv",
    "GB": "experiment20_plain_joint_glm/oof_GB_seed{seed}.csv",
    "B3": "experiment18_glm_initialized_lightgbm/oof_B3_seed{seed}.csv",
}
RECIPES = tuple(product(("all_active", "top10_active"), ("rank", "rank_logit"), (0.02, 0.05, 0.10)))
PROXIES = ("A1", "X1")
SEEDS = (42, 2026)


def active_band(anchor, zone, scope):
    active = np.flatnonzero(~zone)
    if scope == "all_active":
        return active
    if scope != "top10_active":
        raise ValueError(f"Unknown scope: {scope}")
    cutoff = np.quantile(anchor[active], .9)
    return active[anchor[active] >= cutoff]


def rank_blend(anchor, member, space, weight):
    a, b = rank01(anchor), rank01(member)
    if space == "rank_logit":
        a, b = logit(a), logit(b)
    elif space != "rank":
        raise ValueError(f"Unknown score space: {space}")
    return (1 - weight) * a + weight * b


def apply_recipe(anchor, member, zone, recipe):
    scope, space, weight = recipe
    parked = park_zone(anchor, zone)
    idx = active_band(parked, zone, scope)
    transformed = parked.copy()
    transformed[idx] = 1 + rank01(rank_blend(parked[idx], member[idx], space, weight))
    return rank01(transformed)


def load_oof(path, seed):
    columns = ["id", "fold", "y_true", "prediction"]
    frame = pd.read_csv(path, usecols=lambda col: col in {*columns, "split_seed"})
    if "split_seed" in frame and not frame.split_seed.eq(seed).all():
        raise ValueError(f"Unexpected seed: {path}")
    if not frame.id.is_unique or set(frame.fold) != {1, 2, 3}:
        raise ValueError(f"Unexpected OOF coverage: {path}")
    if not np.isfinite(frame.prediction).all() or not frame.prediction.between(0, 1).all():
        raise ValueError(f"Invalid probability: {path}")
    return frame[columns].set_index("id")


def evaluate(root):
    train = pd.read_csv(root / "data/raw/train.csv", usecols=[*FEATURES, "is_fraud"])
    if len(train) != 699960 or not train.id.is_unique:
        raise ValueError("Unexpected training IDs")
    zone_by_id = pd.Series(zone_mask(train), index=train.id)
    target_by_id = train.set_index("id").is_fraud
    results = root / "results/evaluations"
    rows = []
    for seed in SEEDS:
        sources = {model: load_oof(results / pattern.format(seed=seed), seed)
                   for model, pattern in OOF_PATHS.items()}
        reference = sources["GB"]
        if len(reference) != len(train) or not np.array_equal(
            reference.y_true, target_by_id.loc[reference.index]
        ):
            raise ValueError("OOF target differs from raw training labels")
        for model, frame in sources.items():
            if len(frame) != len(reference) or not frame.index.difference(reference.index).empty:
                raise ValueError(f"OOF ID coverage differs: {model}")
            aligned = frame.reindex(reference.index)
            if not np.array_equal(aligned[["fold", "y_true"]], reference[["fold", "y_true"]]):
                raise ValueError(f"OOF folds or targets differ: {model}")
            sources[model] = aligned
        for fold, group in reference.groupby("fold"):
            ids = group.index
            y = group.y_true.to_numpy()
            zone = zone_by_id.loc[ids].to_numpy()
            gb = sources["GB"].loc[ids, "prediction"].to_numpy()
            b3 = sources["B3"].loc[ids, "prediction"].to_numpy()
            member = 0.75 * logit(gb.clip(1e-6, 1 - 1e-6)) + 0.25 * logit(b3.clip(1e-6, 1 - 1e-6))
            total_pairs = int(y.sum()) * int((y == 0).sum())
            for proxy in PROXIES:
                anchor = park_zone(sources[proxy].loc[ids, "prediction"].to_numpy(), zone)
                base_auc = roc_auc_score(y, anchor)
                for scope in ("all_active", "top10_active"):
                    idx = active_band(anchor, zone, scope)
                    band_y = y[idx]
                    pos, neg = int(band_y.sum()), int((band_y == 0).sum())
                    band_pairs = pos * neg
                    if not band_pairs:
                        raise ValueError("Expected both classes inside the band")
                    band_auc = roc_auc_score(band_y, anchor[idx])
                    for mode, space, weight in RECIPES:
                        if mode != scope:
                            continue
                        mixed = rank_blend(anchor[idx], member[idx], space, weight)
                        new_band_auc = roc_auc_score(band_y, mixed)
                        pair_gain = (new_band_auc - band_auc) * band_pairs
                        delta = pair_gain / total_pairs
                        # Independently check the decomposition on the exact P02 recipe.
                        if (mode, space, weight) == ("top10_active", "rank", 0.05):
                            actual = roc_auc_score(y, apply_recipe(anchor, member, zone, (mode, space, weight)))
                            np.testing.assert_allclose(actual, base_auc + delta, rtol=0, atol=1e-12)
                        rows.append(dict(seed=seed, fold=int(fold), proxy=proxy, scope=mode,
                                         space=space, weight=weight, band_rows=len(idx),
                                         band_fraud=pos, affected_pair_share=band_pairs / total_pairs,
                                         pair_gain=pair_gain, baseline_auc=base_auc,
                                         candidate_auc=base_auc + delta, auc_delta=delta))
    return pd.DataFrame(rows)


def summarize(folds):
    keys = ["scope", "space", "weight"]
    panels = folds.groupby([*keys, "proxy", "seed"], as_index=False).auc_delta.mean()
    summary = folds.groupby(keys).auc_delta.agg(
        mean_proxy_delta="mean", positive_folds=lambda s: int((s > 0).sum()),
        worst_fold="min",
    ).join(panels.groupby(keys).auc_delta.min().rename("worst_proxy_seed_mean"))
    summary["passed_proxy_gate"] = (summary.worst_proxy_seed_mean > 0) & (summary.positive_folds >= 8)
    return panels, summary.reset_index().sort_values(
        ["passed_proxy_gate", "mean_proxy_delta", "weight", "scope", "space"],
        ascending=[False, False, True, True, True],
    )
