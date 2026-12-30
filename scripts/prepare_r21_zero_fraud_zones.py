"""Apply monya1's published Z1–Z6 rule to self-generated R21-01 predictions."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
SOURCE = ROOT / "results/submissions/submission_final_r21_01_e27.csv"
OOF = ROOT / "results/evaluations/experiment26_locked_confirmation/r21_oof_seed3407.csv"
OUT = ROOT / "results/evaluations/r21_zero_fraud_zones_diagnostic"
FILENAME = "R21_01_Z1_Z6.csv"
PREDICTION_COLUMNS = ["id", "is_fraud"]
SOURCE_SHA256 = "181341f450dac201ebaacbd977dd0c2b10867c33356eec2b81c895598768694c"
RULE_SOURCE = (
    "https://www.kaggle.com/code/monya1/s6e11-zero-fraud-zones-and-rank-extrapolation"
)
FLAGS = [
    "cvv_retry_count", "prior_disputes", "is_new_merchant",
    "is_foreign_transaction", "used_vpn", "ip_country_mismatch",
    "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
FEATURES = ["id", "merchant_risk_score", "velocity_score", *FLAGS]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def zone_mask(frame):
    risk = frame["merchant_risk_score"]
    velocity = frame["velocity_score"]
    clean = frame[FLAGS].eq(0).all(axis=1)
    check(np.isfinite(frame[FEATURES[1:]].to_numpy(dtype=float)).all(),
          "Zone features must be finite")
    unconditional = (
        (risk < 13.1)
        | ((velocity <= 4.1) & (risk <= 21.5))
        | ((velocity <= 5.8) & (risk <= 20.1))
        | ((velocity <= 10.0) & (risk <= 13.6))
    )
    clean_only = (
        ((velocity <= 4.1) & (risk <= 34.6))
        | ((velocity <= 6.0) & (risk <= 25.3))
        | ((velocity <= 10.0) & (risk <= 16.8))
    )
    return (unconditional | (clean & clean_only)).to_numpy()


def rank01(scores):
    return (rankdata(scores, method="average") - 0.5) / len(scores)


def park_zone(scores, mask):
    ranks = rank01(scores)
    ranks[mask] -= 2.0
    return rank01(ranks)


def evaluate_oof(train):
    oof = pd.read_csv(OOF, usecols=["id", "seed", "fold", "target", "prediction"])
    check(oof.id.is_unique and len(oof) == len(train) and oof.seed.eq(3407).all(),
          "Unexpected E26 OOF coverage or seed")
    aligned = oof.merge(train, on="id", validate="one_to_one")
    check(len(aligned) == len(train) and aligned.target.equals(aligned.is_fraud.astype(oof.target.dtype)),
          "E26 OOF IDs or targets do not match raw train")
    check(np.isfinite(aligned.prediction).all() and set(aligned.fold) == {1, 2, 3},
          "Unexpected E26 OOF predictions or folds")
    rows = []
    for fold, group in aligned.groupby("fold"):
        scores = group.prediction.to_numpy()
        baseline = float(roc_auc_score(group.target, scores))
        adjusted = float(roc_auc_score(group.target, park_zone(scores, zone_mask(group))))
        rows.append({"fold": int(fold), "baseline_auc": baseline,
                     "adjusted_auc": adjusted, "delta_auc": adjusted - baseline})
    return {
        "seed": 3407,
        "folds": rows,
        "baseline_mean_auc": float(np.mean([row["baseline_auc"] for row in rows])),
        "adjusted_mean_auc": float(np.mean([row["adjusted_auc"] for row in rows])),
        "delta_mean_auc": float(np.mean([row["delta_auc"] for row in rows])),
        "interpretation": "Exploratory replay. Published thresholds were checked on all train rows.",
    }


def main():
    check(sha256(SOURCE) == SOURCE_SHA256, "E27 prediction checksum mismatch")
    train = pd.read_csv(RAW / "train.csv", usecols=[*FEATURES, "is_fraud"])
    test = pd.read_csv(RAW / "test.csv", usecols=FEATURES)
    sample = pd.read_csv(RAW / "sample_submission.csv")
    base = pd.read_csv(SOURCE)
    check(list(base.columns) == list(sample.columns) == PREDICTION_COLUMNS,
          "Prediction schema mismatch")
    check(len(sample) == 299984 and sample.id.is_unique
          and sample.id.equals(test.id) and sample.id.equals(base.id),
          "Prediction, test and template IDs must match in order")
    scores = base.is_fraud.to_numpy()
    check(np.isfinite(scores).all() and base.is_fraud.between(0, 1).all(),
          "Invalid E27 prediction values")
    train_mask = zone_mask(train)
    test_mask = zone_mask(test)
    counts = (int(train_mask.sum()), int(train.is_fraud[train_mask].sum()), int(test_mask.sum()))
    check(counts == (43086, 0, 18440), f"Published zone counts differ: {counts}")
    oof = evaluate_oof(train)

    new_scores = park_zone(scores, test_mask)
    check(new_scores[test_mask].max() < new_scores[~test_mask].min(),
          "Zone scores must all be below the rest")
    for mask in (test_mask, ~test_mask):
        check(np.array_equal(rankdata(scores[mask]), rankdata(new_scores[mask])),
              "Ranks within each group must be preserved")
    candidate = sample.assign(is_fraud=new_scores)
    encoded = candidate.to_csv(index=False, lineterminator="\n").encode("utf-8")
    expected_hash = hashlib.sha256(encoded).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / FILENAME
    if path.exists():
        check(sha256(path) == expected_hash, f"Existing candidate differs: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(encoded)

    reloaded = pd.read_csv(path)
    check(list(reloaded.columns) == PREDICTION_COLUMNS and reloaded.id.equals(sample.id)
          and np.isfinite(reloaded.is_fraud).all() and reloaded.is_fraud.between(0, 1).all()
          and np.array_equal(rankdata(reloaded.is_fraud), rankdata(new_scores))
          and sha256(path) == expected_hash, "Serialized candidate validation failed")

    downloads = Path.home() / "Downloads" / FILENAME
    if downloads.exists():
        check(sha256(downloads) == expected_hash, f"Existing download differs: {downloads}")
    else:
        with path.open("rb") as source, downloads.open("xb") as destination:
            shutil.copyfileobj(source, destination)
    check(sha256(downloads) == expected_hash, "Downloads copy checksum mismatch")

    summary = {
        "source_sha256": SOURCE_SHA256, "oof_sha256": sha256(OOF),
        "rule_source": RULE_SOURCE, "train_zone_rows": counts[0],
        "train_zone_frauds": counts[1], "test_zone_rows": counts[2], "oof": oof,
        "csv": str(path), "downloads": str(downloads), "sha256": expected_hash,
        "rows": len(reloaded), "public_auc": None,
    }
    result = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (OUT / "validation.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
