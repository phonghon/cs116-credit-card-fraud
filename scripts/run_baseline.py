"""Một LightGBM Baseline: holdout -> evaluate -> full refit -> submission."""
import argparse
import gc
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import (ROOT, check_raw_schema, fit_schema, load_config, load_data,
                        save_json, setup_logging, sha256, transform)
import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split


def class_distribution(y):
    return {"rows": len(y), "fraud": int(np.sum(y)), "non_fraud": int(len(y) - np.sum(y)),
            "positive_ratio": float(np.mean(y))}


def validate_submission(path, test, sample, config):
    submission = pd.read_csv(path)
    target, identifier = config["target"], config["id_column"]
    checks = {"readback_ok": True,
              "row_count": len(submission) == len(test),
              "column_order": submission.columns.tolist() == sample.columns.tolist()}
    if not checks["column_order"]:
        raise ValueError(f"Sai cột submission: {submission.columns.tolist()}")
    p = submission[target].to_numpy()
    finite_predictions = bool(np.isfinite(p).all())
    checks.update({"id_order_test": bool(np.array_equal(submission[identifier], test[identifier])),
                   "id_order_sample": bool(np.array_equal(submission[identifier], sample[identifier])),
                   "no_nan": not bool(submission.isna().any().any()),
                   "finite": bool(np.isfinite(submission.to_numpy()).all()),
                   "probability_range": bool(((p >= 0) & (p <= 1)).all()),
                   "not_binary_labels": not bool(np.isin(p, [0, 1]).all()),
                   "no_extra_index_column": not any(c.startswith("Unnamed:") for c in submission),
                   "non_degenerate": bool(finite_predictions and np.unique(p).size > min(100, len(p) // 2) and np.std(p) > 1e-8)})
    if not all(checks.values()):
        raise ValueError(f"Submission không hợp lệ: {checks}")
    return {"valid": True, "path": str(Path(path).resolve()), "rows": len(submission),
            "checks": checks, "prediction": {"mean": float(p.mean()), "std": float(p.std()),
            "unique": int(np.unique(p).size), "boundary_ratio": float(np.isin(p, [0, 1]).mean()),
            "quantiles": dict(zip(["min", "p01", "p25", "p50", "p75", "p99", "max"], np.quantile(p, [0, .01, .25, .5, .75, .99, 1]).tolist()))}}


def evaluation_figures(y, prediction, importance):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(y, prediction)
    axes[0].plot(fpr, tpr, label=f"ROC-AUC={roc_auc_score(y, prediction):.6f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate"); axes[0].legend()
    precision, recall, _ = precision_recall_curve(y, prediction)
    axes[1].plot(recall, precision, label=f"AP={average_precision_score(y, prediction):.6f}")
    axes[1].axhline(np.mean(y), linestyle="--", color="gray", label="Tỷ lệ fraud")
    axes[1].set(xlabel="Recall", ylabel="Precision"); axes[1].legend()
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/baseline_curves.png", dpi=140); plt.close(fig)
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.feature, top.gain); ax.set_xlabel("LightGBM gain (holdout model)")
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/feature_importance.png", dpi=140); plt.close(fig)


def verify_saved_run(config):
    """Kiểm tra artifact trước khi notebook tái sử dụng kết quả đã chạy."""
    folder = ROOT / "results/evaluations"
    manifest = json.loads((folder / "baseline_artifacts.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Artifact thay đổi: {relative}; hãy chạy lại baseline")
    metrics = json.loads((folder / "baseline_metrics.json").read_text(encoding="utf-8"))
    for name, expected in metrics["raw_sha256"].items():
        if sha256(ROOT / "data/raw" / name) != expected:
            raise ValueError(f"Dữ liệu thay đổi: {name}")
    pred = pd.read_csv(folder / "validation_predictions.csv")
    if abs(roc_auc_score(pred.y_true, pred.prediction) - metrics["validation_roc_auc"]) > 1e-12:
        raise ValueError("Không tái lập được ROC-AUC từ prediction đã lưu")
    test = pd.read_csv(ROOT / "data/raw/test.csv", usecols=[config["id_column"]])
    sample = pd.read_csv(ROOT / "data/raw/sample_submission.csv")
    validate_submission(ROOT / "results/submissions/submission_baseline.csv", test, sample, config)
    return metrics


def run_baseline(config_path=None, reuse=False):
    config = load_config(config_path)
    if reuse and (ROOT / "results/evaluations/baseline_artifacts.json").exists():
        logging.info("Xác minh và sử dụng kết quả đã huấn luyện, không train lại")
        return verify_saved_run(config)
    started = perf_counter()
    audit_file = ROOT / "results/evaluations/dataset_audit.json"
    if not audit_file.exists():
        from scripts.run_audit import run_audit
        run_audit()
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    raw_hashes = {name: sha256(ROOT / "data/raw" / name) for name in ["train.csv", "test.csv", "sample_submission.csv"]}
    if any(raw_hashes[item["file"]] != item["sha256"] for item in audit["manifest"]):
        raise ValueError("Dữ liệu khác audit: hãy chạy lại run_audit.py")
    if audit["leakage"]["exact_feature_duplicate_rows"] or audit["leakage"]["rounded_feature_duplicate_rows"]:
        raise ValueError("Cần đánh giá lại validation do duplicate")
    train, test, sample = load_data()
    features = check_raw_schema(train, test, sample, config)
    y = train[config["target"]].astype("uint8").to_numpy()
    fit_idx, val_idx = train_test_split(np.arange(len(train)), test_size=config["validation_fraction"],
                                       stratify=y, random_state=config["seed"])
    if np.intersect1d(fit_idx, val_idx).size or len(fit_idx) + len(val_idx) != len(train):
        raise ValueError("Split không hợp lệ")
    split_hashes = pd.util.hash_pandas_object(train[features], index=False).to_numpy()
    if np.intersect1d(split_hashes[fit_idx], split_hashes[val_idx]).size:
        raise ValueError("Feature duplicate giữa fit/validation")
    del split_hashes
    schema = fit_schema(train.iloc[fit_idx][features])
    fit_x = transform(train.iloc[fit_idx][features], schema)
    val_x = transform(train.iloc[val_idx][features], schema)
    unknown = {c: int((train.iloc[val_idx][c].notna() & val_x[c].isna()).sum()) for c in schema["categories"]}
    logging.info("Fit=%d, validation=%d; RSS=%.0f MiB; available RAM=%.0f MiB", len(fit_idx), len(val_idx), psutil.Process().memory_info().rss / 2**20, psutil.virtual_memory().available / 2**20)
    model = lgb.LGBMClassifier(**config["model"])
    history = {}
    fit_started = perf_counter()
    model.fit(fit_x, y[fit_idx], categorical_feature=list(schema["categories"]),
              eval_X=val_x, eval_y=y[val_idx], eval_metric="auc",
              callbacks=[lgb.early_stopping(config["early_stopping_rounds"], first_metric_only=True, verbose=False),
                         lgb.log_evaluation(100), lgb.record_evaluation(history)])
    training_seconds = perf_counter() - fit_started
    best_iteration = model.best_iteration_ or config["model"]["n_estimators"]
    prediction = model.predict_proba(val_x, num_iteration=best_iteration)[:, 1]
    if not np.isfinite(prediction).all():
        raise ValueError("Validation predictions không finite")
    auc = float(roc_auc_score(y[val_idx], prediction))
    ap = float(average_precision_score(y[val_idx], prediction))
    logging.info("Holdout ROC-AUC=%.8f; AP=%.8f; best_iteration=%d; fit=%.2fs", auc, ap, best_iteration, training_seconds)
    folder = ROOT / "results/evaluations"
    np.savez_compressed(folder / "split_indices.npz", training=fit_idx, validation=val_idx)
    validation = pd.DataFrame({"row_index": val_idx, "id": train.iloc[val_idx].id.to_numpy(),
                               "y_true": y[val_idx], "prediction": prediction})
    validation.to_csv(folder / "validation_predictions.csv", index=False)
    # Metric được kiểm tra lại qua chính CSV sẽ dùng cho thí nghiệm sau.
    saved_pred = pd.read_csv(folder / "validation_predictions.csv")
    if abs(roc_auc_score(saved_pred.y_true, saved_pred.prediction) - auc) > 1e-12:
        raise ValueError("ROC-AUC thay đổi sau CSV roundtrip")
    importance = pd.DataFrame({"feature": features, "gain": model.booster_.feature_importance(importance_type="gain"),
                               "split": model.booster_.feature_importance(importance_type="split")}).sort_values("gain", ascending=False)
    importance.to_csv(folder / "feature_importance.csv", index=False)
    evaluation_figures(y[val_idx], prediction, importance)
    save_json(folder / "learning_history.json", history)
    joblib.dump({"model": model, "schema": schema}, ROOT / "results/models/baseline_holdout.joblib", compress=3)
    save_json(ROOT / "results/models/holdout_schema.json", schema)
    reloaded = joblib.load(ROOT / "results/models/baseline_holdout.joblib")
    np.testing.assert_allclose(reloaded["model"].predict_proba(val_x.iloc[:1000])[:, 1], prediction[:1000], rtol=1e-12, atol=1e-12)
    del reloaded, model, fit_x, val_x
    gc.collect()
    # Fit lại vocabulary trên full train; số boosting rounds cố định theo holdout.
    full_schema = fit_schema(train[features])
    full_x = transform(train[features], full_schema)
    test_x = transform(test[features], full_schema)
    full_params = dict(config["model"], n_estimators=int(best_iteration))
    full_model = lgb.LGBMClassifier(**full_params)
    refit_started = perf_counter()
    full_model.fit(full_x, y, categorical_feature=list(full_schema["categories"]))
    refit_seconds = perf_counter() - refit_started
    test_prediction = full_model.predict_proba(test_x)[:, 1]
    joblib.dump({"model": full_model, "schema": full_schema}, ROOT / "results/models/baseline_full.joblib", compress=3)
    save_json(ROOT / "results/models/full_schema.json", full_schema)
    loaded_full = joblib.load(ROOT / "results/models/baseline_full.joblib")
    np.testing.assert_allclose(loaded_full["model"].predict_proba(test_x.iloc[:1000])[:, 1], test_prediction[:1000], rtol=1e-12, atol=1e-12)
    submission = sample.copy()
    submission[config["target"]] = test_prediction
    submission_path = ROOT / "results/submissions/submission_baseline.csv"
    submission.to_csv(submission_path, index=False)
    status = validate_submission(submission_path, test, sample, config)
    save_json(folder / "submission_validation.json", status)
    metrics = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "model": "LightGBM",
               "library_version": lgb.__version__, "validation_roc_auc": auc, "validation_average_precision": ap,
               "cv_roc_auc": None, "cv_note": "Chưa chạy CV; ưu tiên first submission và tài nguyên laptop.",
               "training_seconds": training_seconds, "full_refit_seconds": refit_seconds,
               "total_seconds": perf_counter() - started, "best_iteration": int(best_iteration),
               "seed": config["seed"], "validation_fraction": config["validation_fraction"],
               "validation_strategy": audit["validation_decision"],
               "training_distribution": class_distribution(y[fit_idx]), "validation_distribution": class_distribution(y[val_idx]),
               "full_training_distribution": class_distribution(y), "features": features,
               "model_parameters": config["model"], "full_model_parameters": full_params,
               "unknown_validation_categories": unknown,
               "unknown_test_categories": {c: int((test[c].notna() & test_x[c].isna()).sum()) for c in full_schema["categories"]},
               "raw_sha256": raw_hashes, "config": config, "submission": status,
               "limits": "Một holdout có early stopping: ước lượng có thể lạc quan do chọn số vòng trên cùng validation. Chưa có independent test/CV. Feature Importance là gain trong mô hình holdout, không chứng minh nhân quả hay leakage. Không có Public Score/Rank."}
    save_json(folder / "baseline_metrics.json", metrics)
    save_json(folder / "baseline_config_used.json", config)
    artifacts = ["configs/baseline.json", "results/evaluations/baseline_metrics.json",
                 "results/evaluations/baseline_config_used.json", "results/evaluations/split_indices.npz",
                 "results/evaluations/validation_predictions.csv", "results/evaluations/submission_validation.json",
                 "results/models/baseline_holdout.joblib", "results/models/baseline_full.joblib",
                 "results/models/holdout_schema.json", "results/models/full_schema.json",
                 "results/submissions/submission_baseline.csv"]
    save_json(folder / "baseline_artifacts.json", {p: sha256(ROOT / p) for p in artifacts})
    logging.info("Full refit %.2fs; submission hợp lệ: %s (%d dòng)", refit_seconds, submission_path.resolve(), len(submission))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--reuse", action="store_true", help="Kiểm tra checksum/ROC-AUC/submission và dùng kết quả hiện có")
    args = parser.parse_args()
    setup_logging("baseline")
    run_baseline(args.config, args.reuse)
