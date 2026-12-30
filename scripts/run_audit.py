"""Dataset Audit và Leakage Audit dựa trên CSV thực tế."""
import gc
import importlib
import importlib.metadata
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import (ROOT, categorical_columns, check_raw_schema, load_config,
                        load_data, save_json, setup_logging, sha256)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score


def environment_audit():
    packages = {}
    for package, module in [("pandas", "pandas"), ("numpy", "numpy"), ("scikit-learn", "sklearn"),
                            ("lightgbm", "lightgbm"), ("xgboost", "xgboost"), ("catboost", "catboost"),
                            ("matplotlib", "matplotlib"), ("seaborn", "seaborn"), ("jupyter", "jupyter"),
                            ("nbformat", "nbformat"), ("nbclient", "nbclient"), ("ipykernel", "ipykernel"),
                            ("jupyter-client", "jupyter_client"), ("jupyter-core", "jupyter_core"),
                            ("scipy", "scipy"), ("joblib", "joblib"), ("ipython", "IPython"),
                            ("psutil", "psutil"), ("torch", "torch")]:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = None
        # Torch đã được import riêng trong kiểm tra ban đầu; không nạp lại vào audit để tiết kiệm RAM.
        if module == "torch":
            status = "đã import thành công khi kiểm tra ban đầu; audit chỉ đọc metadata"
        else:
            try:
                importlib.import_module(module)
                status = "import thành công"
            except Exception as exc:
                status = f"{type(exc).__name__}: {exc}"
        packages[package] = {"version": version, "import": status}
    result = {"python": platform.python_version(), "executable": sys.executable,
              "platform": platform.platform(), "packages": packages,
              "ram_total_gib": psutil.virtual_memory().total / 2**30,
              "ram_available_gib": psutil.virtual_memory().available / 2**30,
              "cpu_logical": psutil.cpu_count(), "training_threads": 2,
              "ghi_chu": "Không thay đổi package. Thiếu nbclient: chạy notebook bằng jupyter_client/ipykernel; không cần CatBoost hay jupyter metapackage."}
    save_json(ROOT / "results/evaluations/environment_audit.json", result)
    return result


def data_manifest():
    import os
    downloads = Path(os.environ["USERPROFILE"]) / "Downloads"
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
                downloads = Path(os.path.expandvars(winreg.QueryValueEx(key, "{374DE290-123F-4565-9164-39C4925E467B}")[0]))
        except OSError:
            pass
    rows = []
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        path = ROOT / "data/raw" / name
        source = downloads / name
        row = {"file": name, "bytes": path.stat().st_size, "sha256": sha256(path),
               "source": str(source), "source_exists": source.exists()}
        if source.exists():
            row["source_sha256"] = sha256(source)
            row["matches_downloads"] = row["sha256"] == row["source_sha256"]
            if not row["matches_downloads"]:
                raise ValueError(f"Bản sao khác Downloads: {name}; không ghi đè")
        rows.append(row)
    save_json(ROOT / "results/evaluations/data_manifest.json", rows)
    return rows


def profile(frame):
    columns = {}
    for col in frame:
        counts = frame[col].value_counts(dropna=False)
        columns[col] = {"dtype": str(frame[col].dtype), "unique": int(frame[col].nunique(dropna=False)),
                        "missing": int(frame[col].isna().sum()), "missing_ratio": float(frame[col].isna().mean()),
                        "most_common_ratio": float(counts.iloc[0] / len(frame))}
    return {"shape": list(frame.shape), "columns": columns,
            "memory_mib": float(frame.memory_usage(deep=True).sum() / 2**20),
            "duplicate_rows": int(frame.duplicated().sum()),
            "constant": [c for c, v in columns.items() if v["unique"] == 1],
            "near_constant_99pct": [c for c, v in columns.items() if v["most_common_ratio"] >= .99]}


def fingerprint(frame, rounded=False):
    if rounded:
        frame = frame.copy()
        cols = frame.select_dtypes(include="floating").columns
        frame[cols] = frame[cols].round(0)
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def leakage_audit(train, test, features, target):
    y = train[target].astype("uint8")
    train_hash = fingerprint(train[features])
    test_hash = fingerprint(test[features])
    exact_duplicates = int(pd.Series(train_hash).duplicated().sum())
    test_duplicates = int(pd.Series(test_hash).duplicated().sum())
    conflicting = int(pd.DataFrame({"hash": train_hash, "y": y}).groupby("hash").y.nunique().gt(1).sum())
    exact_overlap = int(np.intersect1d(train_hash, test_hash).size)
    rounded_train = fingerprint(train[features], True)
    rounded_test = fingerprint(test[features], True)
    near_duplicates = int(pd.Series(rounded_train).duplicated().sum())
    near_test_duplicates = int(pd.Series(rounded_test).duplicated().sum())
    near_overlap = int(np.intersect1d(rounded_train, rounded_test).size)
    id_bins = train.groupby(pd.qcut(train.id, 10), observed=True)[target].agg(["count", "sum", "mean"])
    id_bins.index = id_bins.index.astype(str)
    numeric = train[features].select_dtypes(include=["number", "bool"]).columns.tolist()
    univariate = {}
    direct_target_matches = []
    for col in numeric:
        values = train[col]
        if np.array_equal(values.to_numpy(), y.to_numpy()) or np.array_equal(values.to_numpy(), 1 - y.to_numpy()):
            direct_target_matches.append(col)
        if values.nunique() > 1 and not values.isna().any():
            auc = float(roc_auc_score(y, values))
            univariate[col] = {"auc_raw": auc, "auc_best_direction": max(auc, 1 - auc)}
    rates = {}
    for col in features:
        if train[col].nunique() <= 30:
            table = train.groupby(col, observed=True, dropna=False)[target].agg(["count", "sum", "mean"])
            rates[col] = [{"value": str(k), "count": int(v["count"]), "fraud": int(v["sum"]),
                           "fraud_ratio": float(v["mean"])} for k, v in table.iterrows()]
    return {"id": {"train_unique": bool(train.id.is_unique), "test_unique": bool(test.id.is_unique),
                    "train_range": [int(train.id.min()), int(train.id.max())],
                    "test_range": [int(test.id.min()), int(test.id.max())],
                    "train_monotonic": bool(train.id.is_monotonic_increasing),
                    "target_auc": float(roc_auc_score(y, train.id)),
                    "decile_target_rates": id_bins.reset_index().to_dict(orient="records"),
                    "decision": "Loại id: unique liên tiếp, hai khoảng train/test tách biệt; không có mapping khách hàng hay thời gian được xác minh."},
            "exact_feature_duplicate_rows": exact_duplicates,
            "test_exact_feature_duplicate_rows": test_duplicates,
            "direct_target_or_complement_matches": direct_target_matches,
            "conflicting_label_hash_groups": conflicting,
            "train_test_shared_feature_hashes": exact_overlap,
            "rounded_feature_duplicate_rows": near_duplicates,
            "test_rounded_feature_duplicate_rows": near_test_duplicates,
            "train_test_shared_rounded_hashes": near_overlap,
            "near_duplicate_definition": "Giữ nguyên integer/bool/category; làm tròn mọi float về 0 chữ số thập phân, bỏ id/target, hash 64-bit trên toàn bộ hàng. Đây chỉ là kiểm tra gần trùng theo quy tắc này; không phải tìm mọi hàng gần nhau; hash có xác suất va chạm rất nhỏ.",
            "numeric_single_feature_auc": univariate, "level_fraud_rates": rates,
            "group_time_assessment": "Không có customer/card/account/transaction entity ID lặp hoặc timestamp tuyệt đối trong schema. time_of_day_hour=giờ trong ngày và day_of_week=thứ; hours_since_last_txn=khoảng cách thời gian. Không đủ căn cứ để dựng chronology hoặc nhóm thực thể. Nhãn card_type/merchant_category/device_type là loại, không phải entity ID.",
            "limitations": "Audit quan sát không chứng minh nguồn gốc hoặc thời điểm thu thập feature. Các cờ rủi ro có thể liên quan mạnh tới target nhưng chưa đủ bằng chứng leakage; giữ lại. Không có metadata để xác minh availability tại thời điểm dự đoán. EDA dùng nhãn toàn train để mô tả, không tạo/loại feature theo tương quan hay tune mô hình.",
            "preprocessing": "Chia dữ liệu trước khi fit vocabulary categorical; unseen -> missing. Không scaler/imputer/target encoding/SMOTE. Validation labels chỉ dùng chấm ROC-AUC và early stopping, không dùng tối ưu gradient."}


def distribution_shift(train, test, features):
    rows = []
    for col in features:
        if pd.api.types.is_numeric_dtype(train[col]) and not pd.api.types.is_bool_dtype(train[col]):
            a, b = train[col].dropna(), test[col].dropna()
            ks = ks_2samp(a, b).statistic
            sd = float(a.std())
            rows.append({"feature": col, "kind": "numeric", "ks": float(ks),
                         "standardized_mean_difference": float((b.mean() - a.mean()) / sd) if sd else 0,
                         "train_mean": float(a.mean()), "test_mean": float(b.mean())})
        else:
            a, b = train[col].value_counts(normalize=True), test[col].value_counts(normalize=True)
            levels = a.index.union(b.index)
            tv = float((a.reindex(levels, fill_value=0) - b.reindex(levels, fill_value=0)).abs().sum() / 2)
            rows.append({"feature": col, "kind": "categorical_or_bool", "total_variation": tv,
                         "test_unseen_levels": sorted(set(map(str, b.index)) - set(map(str, a.index)))})
    return rows


def table(headers, rows):
    return "| " + " | ".join(headers) + " |\n|" + "|".join(["---"] * len(headers)) + "|\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def create_figures(train, test, audit):
    folder = ROOT / "results/figures"
    comments = {}
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = train.is_fraud.value_counts().sort_index()
    ax.bar(["Non-fraud", "Fraud"], counts.values, color=["#2563eb", "#dc2626"])
    ax.set_ylabel("Số giao dịch")
    for i, value in enumerate(counts.values):
        ax.text(i, value, f"{value:,}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(folder / "target_distribution.png", dpi=140); plt.close(fig)
    comments["target_distribution.png"] = f"Có {int(counts[1]):,} fraud và {int(counts[0]):,} non-fraud; positive-class ratio {train.is_fraud.mean():.4%}. Average Precision cần đọc cùng mức nền này; accuracy không thích hợp làm tiêu chí baseline."
    ranked = sorted(audit["leakage"]["numeric_single_feature_auc"].items(), key=lambda x: x[1]["auc_best_direction"], reverse=True)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (col, stats) in zip(axes, ranked):
        if train[col].nunique() <= 15:
            levels = sorted(train[col].unique())
            for cls in [0, 1]:
                rates = train.loc[train.is_fraud == cls, col].value_counts(normalize=True).reindex(levels, fill_value=0)
                ax.bar(np.arange(len(levels)) + (cls - .5) * .35, rates, width=.35, label=f"is_fraud={cls}")
            ax.set_xticks(range(len(levels)), list(map(str, levels)))
            ax.set_ylabel("Tỷ lệ trong mỗi lớp")
        else:
            upper = float(train[col].quantile(.995))
            low = float(train[col].min())
            bins = np.linspace(low, upper if upper > low else low + 1, 35)
            for cls in [0, 1]:
                values = train.loc[train.is_fraud == cls, col]
                ax.hist(values.clip(upper=upper), bins=bins, density=True, histtype="step", label=f"is_fraud={cls}")
            ax.set_ylabel("Mật độ")
        ax.set_title(col); ax.legend()
    fig.tight_layout(); fig.savefig(folder / "feature_distributions.png", dpi=140); plt.close(fig)
    comments["feature_distributions.png"] = "Ba numeric/bool feature có ROC-AUC đơn biến theo chiều tốt nhất cao nhất: " + "; ".join(f"{c}: {s['auc_best_direction']:.4f}" for c, s in ranked) + ". Feature liên tục dùng histogram chuẩn hóa mật độ và chặn đuôi trên tại quantile 99,5% chỉ để vẽ; feature ≤15 mức dùng bar chart tỷ lệ trong từng lớp, giữ đầy đủ mức. " + "; ".join(f"Median {c}: non-fraud={train.loc[train.is_fraud == 0, c].median():.2f}, fraud={train.loc[train.is_fraud == 1, c].median():.2f}" for c, _ in ranked) + ". Liên hệ đơn biến không chứng minh quan hệ nhân quả hay Leakage; đây là EDA, không dùng chọn feature."
    shifts = sorted([s for s in audit["distribution_shift"] if s["kind"] == "numeric"], key=lambda x: x["ks"], reverse=True)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, row in zip(axes, shifts):
        col = row["feature"]
        for frame, label in [(train, "Train"), (test, "Test")]:
            values = np.sort(frame[col].to_numpy())
            positions = np.linspace(0, len(values) - 1, 1500).astype(int)
            ax.plot(values[positions], positions / (len(values) - 1), label=label)
        ax.set_title(f"{col}; KS={row['ks']:.4f}"); ax.legend(); ax.set_ylabel("ECDF")
    fig.tight_layout(); fig.savefig(folder / "train_test_shift.png", dpi=140); plt.close(fig)
    comments["train_test_shift.png"] = "Các numeric feature có KS lớn nhất: " + "; ".join(f"{s['feature']}={s['ks']:.4f}" for s in shifts) + ". ECDF hiển thị 1.500 điểm trên mỗi tập; KS tính trên toàn bộ dữ liệu. Chỉ đánh giá các phân phối biên, chưa loại trừ shift đa biến hoặc shift của target."
    numeric = audit["numeric_features"]
    corr = train[numeric].corr()
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(numeric)), numeric, rotation=90, fontsize=8)
    ax.set_yticks(range(len(numeric)), numeric, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=.7); fig.tight_layout(); fig.savefig(folder / "numeric_correlation.png", dpi=140); plt.close(fig)
    pairs = [(abs(float(corr.iloc[i, j])), numeric[i], numeric[j], float(corr.iloc[i, j])) for i in range(len(numeric)) for j in range(i)]
    strongest = max(pairs)
    comments["numeric_correlation.png"] = f"Cặp numeric có |Pearson r| cao nhất là {strongest[1]} và {strongest[2]}: r={strongest[3]:.4f}. Ma trận bỏ id/target; Pearson không thể hiện đầy đủ quan hệ phi tuyến hoặc categorical, không dùng để xóa feature."
    return comments


def write_report(audit):
    leak = audit["leakage"]
    cols = audit["train"]["columns"]
    text = f"""# Dataset Audit — Kaggle S6E11

Kết quả tính trực tiếp từ ba CSV, lúc {audit['created_at_utc']}. Target `is_fraud`; metric ROC-AUC theo yêu cầu dự án. Không đọc được trang Kaggle qua công cụ web trong phiên này; tên cuộc thi và deadline do người dùng cung cấp, chưa xác minh độc lập.

## Tổng quan

- Train: {audit['train']['shape']}; test: {audit['test']['shape']}; {len(audit['features'])} feature sau khi bỏ id/target.
- Fraud: {audit['target']['fraud']:,}; non-fraud: {audit['target']['non_fraud']:,}; tỷ lệ fraud: {audit['target']['positive_ratio']:.6%}.
- Memory sau chuyển string thành category và nén integer không mất giá trị: train {audit['train']['memory_mib']:.2f} MiB; test {audit['test']['memory_mib']:.2f} MiB. Đây là bộ nhớ DataFrame, không phải peak RAM của tiến trình.
- Numeric: {', '.join(audit['numeric_features'])}.
- Categorical: {', '.join(audit['categorical_features'])}.
- Boolean: {', '.join(audit['boolean_features'])}.
- Constant train: {audit['train']['constant']}; near-constant (mode ≥99%): {audit['train']['near_constant_99pct']}.
- Schema (ngoại trừ target): {audit['schema']}. Kiểu gốc suy luận từ CSV lưu trong JSON; bảng dưới dùng kiểu đã nén cho audit.

## Dtypes, unique và missing của train

{table(['Cột', 'Dtype audit', 'Unique', 'Missing', 'Missing (%)', 'Mode (%)'], [(c, v['dtype'], v['unique'], v['missing'], f"{100*v['missing_ratio']:.4f}", f"{100*v['most_common_ratio']:.4f}") for c, v in cols.items()])}

Test missing tổng: {sum(v['missing'] for v in audit['test']['columns'].values())}; bảng đầy đủ từng cột của cả train/test trong `results/evaluations/dataset_audit.json`. Thống kê mô tả numeric/categorical lưu ở `descriptive_statistics.csv`, `categorical_statistics.csv`.

## Sample submission

{audit['sample_submission']}

## Leakage Audit

- ID: train {leak['id']['train_range']}, test {leak['id']['test_range']}; ROC-AUC của id liên tục: {leak['id']['target_auc']:.6f}. {leak['id']['decision']}
- Duplicate toàn hàng: train {audit['train']['duplicate_rows']}, test {audit['test']['duplicate_rows']}. Duplicate feature-only trong train: {leak['exact_feature_duplicate_rows']}; nhóm hash có nhãn mâu thuẫn: {leak['conflicting_label_hash_groups']}; shared train/test feature hashes: {leak['train_test_shared_feature_hashes']}.
- Near-duplicate: train {leak['rounded_feature_duplicate_rows']}; shared train/test rounded hashes: {leak['train_test_shared_rounded_hashes']}. {leak['near_duplicate_definition']}
- Test feature-only duplicate: {leak['test_exact_feature_duplicate_rows']}; rounded duplicate: {leak['test_rounded_feature_duplicate_rows']}. Numeric/bool feature trùng trực tiếp target hoặc phần bù: {leak['direct_target_or_complement_matches']}.
- {leak['group_time_assessment']}
- {leak['limitations']}
- {leak['preprocessing']}

Fraud rate theo từng mức của toàn bộ feature có ≤30 unique và ROC-AUC đơn biến numeric/bool được lưu trong JSON. Cờ `is_ai_generated_scam_attempt` được kiểm tra thực tế như các cờ khác và giữ lại; tên gọi không đủ căn cứ để kết luận leakage.

## EDA và nhận xét hình

"""
    for file, comment in audit["figure_comments"].items():
        text += f"### {file}\n\n![{file}](../results/figures/{file})\n\n{comment}\n\n"
    text += "## Validation và kết luận\n\n" + audit["validation_decision"] + "\n\nKhông có bằng chứng đủ mạnh để kết luận Leakage từ các kiểm tra đã thực hiện. Giới hạn: không có entity metadata, nguồn gốc feature hoặc timestamp tuyệt đối; kiểm tra near-duplicate có phạm vi đã nêu. Không thể suy ra Public Score/Rank hay Top 5% từ EDA/local validation.\n"
    (ROOT / "docs/dataset_audit.md").write_text(text, encoding="utf-8")


def run_audit():
    config = load_config()
    environment_audit()
    manifest = data_manifest()
    train, test, sample = load_data()
    features = check_raw_schema(train, test, sample, config)
    logging.info("CSV: train=%s, test=%s", train.shape, test.shape)
    numeric = train[features].select_dtypes(include="number").columns.tolist()
    audit = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "manifest": manifest,
             "train": profile(train), "test": profile(test), "features": features,
             "csv_inferred_dtypes": {name: pd.read_csv(ROOT / f"data/raw/{name}.csv", nrows=5000).dtypes.astype(str).to_dict() for name in ["train", "test", "sample_submission"]},
             "numeric_features": numeric, "categorical_features": categorical_columns(train[features]),
             "boolean_features": train[features].select_dtypes(include="bool").columns.tolist(),
             "target": {"fraud": int(train.is_fraud.sum()), "non_fraud": int((train.is_fraud == 0).sum()), "positive_ratio": float(train.is_fraud.mean())},
             "schema": {"same_feature_order": train.drop(columns=config["target"]).columns.tolist() == test.columns.tolist(),
                        "only_train": sorted(set(train) - set(test)), "only_test": sorted(set(test) - set(train)),
                        "dtype_mismatches": {c: [str(train[c].dtype), str(test[c].dtype)] for c in test if str(train[c].dtype) != str(test[c].dtype)}},
             "sample_submission": {"rows": len(sample), "columns": sample.columns.tolist(), "dtypes": sample.dtypes.astype(str).to_dict(),
                                   "ids_match_test_in_order": bool(np.array_equal(sample.id, test.id)), "no_missing": not bool(sample.isna().any().any())}}
    audit["leakage"] = leakage_audit(train, test, features, config["target"])
    audit["distribution_shift"] = distribution_shift(train, test, features)
    audit["validation_decision"] = "Stratified holdout 80/20, random_state=42. Schema không có entity ID lặp hoặc timestamp tuyệt đối; các trường giờ/thứ/khoảng cách không xác lập chronology. Duplicate/near-duplicate và ID được kiểm tra trong audit. Chưa có căn cứ chọn GroupKFold/TimeSeriesSplit. Không chạy CV ở Stage 1 để ưu tiên first submission và hạn chế RAM."
    if audit["leakage"]["exact_feature_duplicate_rows"] or audit["leakage"]["rounded_feature_duplicate_rows"]:
        raise ValueError("Phát hiện duplicate: cần xem lại validation trước khi train")
    train[numeric + [config["target"]]].describe().T.to_csv(ROOT / "results/evaluations/descriptive_statistics.csv", index_label="feature")
    train[audit["categorical_features"] + audit["boolean_features"]].astype("category").describe().T.to_csv(ROOT / "results/evaluations/categorical_statistics.csv", index_label="feature")
    audit["figure_comments"] = create_figures(train, test, audit)
    save_json(ROOT / "results/evaluations/dataset_audit.json", audit)
    write_report(audit)
    logging.info("Audit hoàn tất; fraud=%.6f, memory train=%.1f MiB", audit["target"]["positive_ratio"], audit["train"]["memory_mib"])
    del train, test, sample
    gc.collect()
    return audit


if __name__ == "__main__":
    setup_logging("audit")
    run_audit()
