"""Tổng hợp OOF/CV, so sánh paired và biểu đồ Stage 2, không train model."""
import json
from pathlib import Path

from src.common import ROOT, save_json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = ROOT / "results/evaluations/stage2"


def paired_bootstrap(y, reference, challenger, repetitions=200, seed=42):
    """Paired stratified row bootstrap; weighted rank AUC xử lý cả ties chính xác."""
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    codes = [np.unique(p, return_inverse=True)[1] for p in [reference, challenger]]
    sizes = [int(code.max()) + 1 for code in codes]
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repetitions):
        pos_weight = np.bincount(rng.integers(len(positive), size=len(positive)), minlength=len(positive))
        neg_weight = np.bincount(rng.integers(len(negative), size=len(negative)), minlength=len(negative))
        aucs = []
        for code, size in zip(codes, sizes):
            p = np.bincount(code[positive], weights=pos_weight, minlength=size)
            n = np.bincount(code[negative], weights=neg_weight, minlength=size)
            aucs.append(float(np.dot(p, np.cumsum(n) - .5 * n) / (len(positive) * len(negative))))
        differences.append(aucs[1] - aucs[0])
    low, high = np.quantile(differences, [.025, .975])
    return {"replicates": repetitions, "seed": seed, "method": "paired stratified percentile bootstrap trên cùng các dòng OOF",
            "difference_challenger_minus_lightgbm": float(roc_auc_score(y, challenger) - roc_auc_score(y, reference)),
            "conditional_95pct_interval": [float(low), float(high)],
            "bootstrap_delta_std": float(np.std(differences, ddof=1)),
            "limitation": "Đây là uncertainty có điều kiện trên predictions đã fit, không phải test độc lập. Các OOF model dùng training sets giao nhau; row bootstrap không bao hàm toàn bộ variability khi huấn luyện/chia fold. Chỉ có 3 outer folds, 200 replicates cho phân tích bổ sung, không dùng chọn hyperparameters."}


def summarize(records, oof):
    aucs = np.array([r["roc_auc"] for r in records])
    return {"model": records[0]["model"], "folds": len(records),
            "mean_cv_auc": float(aucs.mean()), "std_cv_auc": float(aucs.std(ddof=1)), "std_ddof": 1,
            "min_cv_auc": float(aucs.min()), "max_cv_auc": float(aucs.max()),
            "pooled_oof_auc": float(roc_auc_score(oof.y_true, oof.prediction)),
            "mean_ap": float(np.mean([r["average_precision"] for r in records])),
            "pooled_oof_ap": float(average_precision_score(oof.y_true, oof.prediction)),
            "training_seconds": float(sum(r["training_seconds"] for r in records)),
            "wall_seconds": float(sum(r["wall_seconds"] for r in records)),
            "mean_outer_training_auc": float(np.mean([r["outer_training_auc"] for r in records])),
            "mean_train_validation_auc_gap": float(np.mean([r["outer_training_auc"] - r["roc_auc"] for r in records])),
            "maximum_approx_peak_rss_mib": float(max(r["approx_peak_rss_mib"] for r in records))}


def comparison_metrics(reference, challenger, ref_records, challenger_records):
    if not np.array_equal(reference[["row_index", "fold", "y_true", "id"]], challenger[["row_index", "fold", "y_true", "id"]]):
        raise ValueError("Hai model không dùng cùng OOF rows/folds/labels/IDs")
    differences = [b["roc_auc"] - a["roc_auc"] for a, b in zip(ref_records, challenger_records)]
    return {"delta_mean_cv_auc": float(np.mean(differences)),
            "delta_pooled_oof_auc": float(roc_auc_score(reference.y_true, challenger.prediction) - roc_auc_score(reference.y_true, reference.prediction)),
            "fold_auc_differences": differences, "folds_improved": int(np.sum(np.array(differences) > 0)),
            "pearson_prediction_correlation": float(np.corrcoef(reference.prediction, challenger.prediction)[0, 1]),
            "spearman_prediction_correlation": float(spearmanr(reference.prediction, challenger.prediction).statistic)}


def markdown_table(summary):
    text = "| Experiment | Model | Mean CV AUC | Std AUC (ddof=1) | Pooled OOF AUC | Mean AP | Training time (s) |\n|---|---|---:|---:|---:|---:|---:|\n"
    for name, item in summary.items():
        text += f"| {name} | {item['model']} | {item['mean_cv_auc']:.8f} | {item['std_cv_auc']:.8f} | {item['pooled_oof_auc']:.8f} | {item['mean_ap']:.6f} | {item['training_seconds']:.2f} |\n"
    return text


def write_analysis(results, config, y, final=False):
    oofs = {name: pd.read_csv(OUT / f"oof_{name}.csv") for name in results}
    summary = {name: summarize(records, oofs[name]) for name, records in results.items()}
    flat = [{k:v for k,v in row.items() if not isinstance(v, (dict, list))} for records in results.values() for row in records]
    pd.DataFrame(flat).to_csv(OUT / "cv_results.csv", index=False)
    comparison = None
    if "challenger" in results:
        comparison = comparison_metrics(oofs["lightgbm"], oofs["challenger"], results["lightgbm"], results["challenger"])
        if final and config["bootstrap_replicates"] and psutil.virtual_memory().available / 2**20 >= config["minimum_phase_available_mib"]:
            comparison["bootstrap"] = paired_bootstrap(y, oofs["lightgbm"].prediction.to_numpy(), oofs["challenger"].prediction.to_numpy(), config["bootstrap_replicates"], config["seed"])
        else:
            comparison["bootstrap_note"] = "Chưa chạy bootstrap tại checkpoint này hoặc RAM chưa đủ; chỉ báo paired differences theo fold."
    ablation = None
    if "lightgbm_no_scam" in results:
        ablation = comparison_metrics(oofs["lightgbm"], oofs["lightgbm_no_scam"], results["lightgbm"], results["lightgbm_no_scam"])
        ablation["interpretation"] = "Delta = bỏ cờ scam trừ full LightGBM, cùng splits/hyperparameters và tự chọn rounds qua inner validation. Đây là sensitivity analysis, không chứng minh Leakage hoặc availability trước target."
    recommendation = "Chưa hoàn tất challenger/ablation; chưa chọn hướng Stage 3."
    reference = summary["lightgbm"]
    if not final and reference["max_cv_auc"] - reference["min_cv_auc"] > .005:
        recommendation = "Ưu tiên Validation improvement ở Stage 3: thêm một seed theo cùng protocol để đo split variance trước HPO. Đây là đề xuất từ LightGBM CV hiện có; challenger và targeted ablation còn hoãn, chưa chọn mô hình vượt trội."
    if final:
        reference = summary["lightgbm"]
        if comparison and comparison["folds_improved"] == config["n_splits"] and comparison["delta_mean_cv_auc"] > .0005:
            recommendation = "Ưu tiên Hyperparameter Optimization có ngân sách nhỏ cho XGBoost trong Stage 3, tiếp tục giữ nguyên outer protocol; chưa triển khai trong Stage 2."
        elif reference["max_cv_auc"] - reference["min_cv_auc"] < .01:
            recommendation = "Ưu tiên Hyperparameter Optimization có ngân sách nhỏ cho LightGBM trong Stage 3, giữ outer protocol và inner early stopping; chưa có bằng chứng đủ để ưu tiên Ensemble."
        else:
            recommendation = "Ưu tiên Validation improvement ở Stage 3: thêm seed/folds và xem xét metadata thời điểm quan sát trước khi tối ưu mô hình."
    planned = ["lightgbm"] + (["challenger"] if config["challenger"] else []) + (["lightgbm_no_scam"] if config["targeted_ablation"] else [])
    report = {"status": "complete" if final else "partial", "protocol": config, "experiments": summary,
              "completed_experiments": list(results), "pending_experiments": [name for name in planned if name not in results],
              "comparison": comparison, "targeted_ablation": ablation, "recommendation": recommendation,
              "interpretation": "Mean CV AUC là trung bình AUC từng fold; pooled OOF AUC xếp hạng toàn bộ OOF từ nhiều model khác nhau. Không so Stage 1 holdout với CV như cùng validation samples. Std ddof=1 từ 3 folds không phải standard error đáng tin cậy do training sets giao nhau."}
    save_json(OUT / "cv_summary.json", report)
    text = "# Stage 2 — Cross-Validation và so sánh Baseline\n\n" + markdown_table(summary)
    text += "\nTraining time là tổng inner fit + outer refit của ba folds; không gồm preprocessing/predict/bootstrap.\n\n" + report["interpretation"] + "\n\n"
    if report["pending_experiments"]:
        text += "Chưa hoàn tất: " + ", ".join(report["pending_experiments"]) + ". Xem run_state.json và run_log.txt để biết bước dừng/thiếu RAM; không có metric suy đoán cho các experiment này.\n\n"
    ref = summary["lightgbm"]
    text += f"## Stability và overfitting\n\nLightGBM min/max AUC: {ref['min_cv_auc']:.8f} / {ref['max_cv_auc']:.8f}; range={ref['max_cv_auc']-ref['min_cv_auc']:.8f}. Mean outer-train AUC={ref['mean_outer_training_auc']:.8f}, gap train−validation={ref['mean_train_validation_auc_gap']:.8f}. Train AUC là metric in-sample, chỉ dùng mô tả overfitting, không dùng chọn mô hình. Với 3 folds chưa đủ kết luận về mọi random split.\n\n"
    if comparison:
        text += f"## Challenger\n\nDelta mean AUC (XGBoost−LightGBM)={comparison['delta_mean_cv_auc']:+.8f}; delta pooled={comparison['delta_pooled_oof_auc']:+.8f}; cải thiện {comparison['folds_improved']}/3 folds. Paired fold deltas={comparison['fold_auc_differences']}. Pearson={comparison['pearson_prediction_correlation']:.6f}; Spearman={comparison['spearman_prediction_correlation']:.6f}. Không coi chênh lệch nhỏ là bằng chứng vượt trội.\n\n"
        if "bootstrap" in comparison:
            b = comparison["bootstrap"]
            text += f"Bootstrap {b['replicates']} lần, conditional 95% interval của delta pooled AUC: {b['conditional_95pct_interval']}. {b['limitation']}\n\n"
    if ablation:
        text += f"## Targeted ablation\n\nBỏ `is_ai_generated_scam_attempt`: delta mean AUC={ablation['delta_mean_cv_auc']:+.8f}; delta pooled={ablation['delta_pooled_oof_auc']:+.8f}; paired fold deltas={ablation['fold_auc_differences']}. {ablation['interpretation']}\n\n"
    text += "## Nguồn gốc feature và giới hạn\n\n" + (OUT / "feature_provenance.md").read_text(encoding="utf-8") + "\n\n## Đề xuất\n\n" + recommendation + "\n\nKhông tạo submission mới, không sử dụng Public Score và không triển khai Stage 3.\n"
    (OUT / "comparison.md").write_text(text, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, records in results.items():
        ax.plot([r["fold"] for r in records], [r["roc_auc"] for r in records], marker="o", label=name)
    ax.set(xticks=[1, 2, 3], xlabel="Outer fold", ylabel="ROC-AUC"); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "fold_auc.png", dpi=150); plt.close(fig)
    if comparison:
        idx = np.random.default_rng(config["seed"]).choice(len(y), min(20000, len(y)), replace=False)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(oofs["lightgbm"].prediction.iloc[idx], oofs["challenger"].prediction.iloc[idx], s=2, alpha=.2, rasterized=True)
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(xlabel="LightGBM OOF probability", ylabel="XGBoost OOF probability", title=f"Pearson (toàn bộ OOF)={comparison['pearson_prediction_correlation']:.4f}")
        fig.tight_layout(); fig.savefig(OUT / "prediction_correlation.png", dpi=150); plt.close(fig)
    return report
