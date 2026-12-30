"""Stage 2: CV lồng inner early stopping, chạy tuần tự và bảo toàn Stage 1."""
import argparse
import gc
import importlib.metadata as metadata
import json
import logging
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, fit_schema, load_config, load_data, save_json, sha256, transform
from scripts.run_baseline import class_distribution, verify_saved_run
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

OUT = ROOT / "results/evaluations/stage2"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resources():
    info = psutil.Process().memory_info()
    return {"available_mib": psutil.virtual_memory().available / 2**20,
            "rss_mib": info.rss / 2**20, "private_mib": getattr(info, "private", info.vms) / 2**20}


def require_memory(stage, minimum):
    state = resources()
    logging.info("RAM %s: available=%.0f MiB, RSS=%.0f MiB", stage, state["available_mib"], state["rss_mib"])
    if state["available_mib"] < minimum:
        raise MemoryError(f"{stage}: RAM available {state['available_mib']:.0f} MiB < {minimum} MiB; giải phóng RAM rồi chạy lại cùng lệnh để tiếp tục.")
    return state


class MemorySample:
    """Lấy mẫu RSS/private và RAM khả dụng mỗi 0,2s; không phải peak tuyệt đối."""
    def __enter__(self):
        self.stop = threading.Event()
        self.samples = [resources()]
        def sample():
            while not self.stop.wait(.2):
                self.samples.append(resources())
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.samples.append(resources())
        self.result = {"approx_peak_rss_mib": max(v["rss_mib"] for v in self.samples),
                       "approx_peak_private_mib": max(v["private_mib"] for v in self.samples),
                       "minimum_available_mib": min(v["available_mib"] for v in self.samples), "sampling_seconds": .2}


def make_splits(y, config):
    result = {}
    outer = StratifiedKFold(n_splits=config["n_splits"], shuffle=True, random_state=config["seed"])
    for fold, (train_idx, valid_idx) in enumerate(outer.split(np.zeros(len(y)), y), 1):
        inner_train, inner_valid = train_test_split(train_idx, test_size=config["inner_validation_fraction"],
                                                   stratify=y[train_idx], random_state=config["seed"] + fold)
        for name, value in [("outer_train", train_idx), ("outer_valid", valid_idx), ("inner_train", inner_train), ("inner_valid", inner_valid)]:
            result[f"{name}_{fold}"] = value
    validate_splits(result, y, config["n_splits"])
    return result


def validate_splits(splits, y, folds=3):
    seen = np.zeros(len(y), dtype="uint8")
    all_rows = np.arange(len(y))
    for fold in range(1, folds + 1):
        train, valid, inner, early = [splits[f"{name}_{fold}"] for name in ["outer_train", "outer_valid", "inner_train", "inner_valid"]]
        for idx in [train, valid, inner, early]:
            if not np.issubdtype(idx.dtype, np.integer) or np.any(idx < 0) or np.any(idx >= len(y)) or len(np.unique(idx)) != len(idx):
                raise ValueError("Fold indices không hợp lệ")
            if set(np.unique(y[idx])) != {0, 1}:
                raise ValueError("Fold thiếu một lớp")
        if np.intersect1d(train, valid).size or not np.array_equal(np.union1d(train, valid), all_rows):
            raise ValueError("Outer train/validation giao nhau hoặc thiếu dòng")
        if np.intersect1d(inner, early).size or not np.array_equal(np.union1d(inner, early), np.sort(train)):
            raise ValueError("Inner split không phải partition của outer training")
        seen[valid] += 1
    if not np.all(seen == 1):
        raise ValueError("Mỗi mẫu phải thuộc đúng một outer validation")
    return seen


def select_iterations(kind, train_x, train_y, early_x, early_y, parameters, patience):
    """Không nhận outer validation hoặc nhãn outer validation."""
    started = perf_counter()
    if kind == "lightgbm":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(**parameters)
        model.fit(train_x, train_y, categorical_feature=list(fit_schema(train_x)["categories"]),
                  eval_X=early_x, eval_y=early_y, eval_metric="auc",
                  callbacks=[lgb.early_stopping(patience, first_metric_only=True, verbose=False)])
        trees = int(model.best_iteration_ or parameters["n_estimators"])
    else:
        from xgboost import XGBClassifier
        model = XGBClassifier(**parameters, early_stopping_rounds=patience)
        model.fit(train_x, train_y, eval_set=[(early_x, early_y)], verbose=False)
        trees = int(model.best_iteration + 1)  # XGBoost đếm iteration từ 0.
    seconds = perf_counter() - started
    early_prediction = model.predict_proba(early_x)[:, 1]
    auc = float(roc_auc_score(early_y, early_prediction))
    del model
    gc.collect()
    return trees, seconds, auc


def refit_predict(kind, outer_x, outer_y, valid_x, parameters, trees):
    """Refit số cây cố định. Không có tham số valid_y hoặc eval_set."""
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(**dict(parameters, n_estimators=trees))
    else:
        from xgboost import XGBClassifier
        model = XGBClassifier(**dict(parameters, n_estimators=trees))
    started = perf_counter()
    model.fit(outer_x, outer_y)
    seconds = perf_counter() - started
    valid_prediction = model.predict_proba(valid_x)[:, 1]
    training_auc = float(roc_auc_score(outer_y, model.predict_proba(outer_x)[:, 1]))
    del model
    gc.collect()
    return valid_prediction, seconds, training_auc


def run_fold(frame, y, splits, fold, kind, parameters, config):
    started = perf_counter()
    train_idx, valid_idx, inner_idx, early_idx = [splits[f"{key}_{fold}"] for key in ["outer_train", "outer_valid", "inner_train", "inner_valid"]]
    with MemorySample() as memory:
        require_memory(f"fold {fold} inner", config["minimum_phase_available_mib"])
        inner_schema = fit_schema(frame.iloc[inner_idx])
        train_x = transform(frame.iloc[inner_idx], inner_schema)
        early_x = transform(frame.iloc[early_idx], inner_schema)
        trees, inner_seconds, inner_auc = select_iterations(kind, train_x, y[inner_idx], early_x, y[early_idx], parameters, config["early_stopping_rounds"])
        del train_x, early_x
        gc.collect()
        require_memory(f"fold {fold} outer refit", config["minimum_phase_available_mib"])
        outer_schema = fit_schema(frame.iloc[train_idx])
        outer_x = transform(frame.iloc[train_idx], outer_schema)
        valid_x = transform(frame.iloc[valid_idx], outer_schema)
        unknown = {c: int((frame.iloc[valid_idx][c].notna() & valid_x[c].isna()).sum()) for c in outer_schema["categories"]}
        prediction, outer_seconds, training_auc = refit_predict(kind, outer_x, y[train_idx], valid_x, parameters, trees)
        del outer_x, valid_x
        gc.collect()
    if not np.isfinite(prediction).all() or not ((prediction >= 0) & (prediction <= 1)).all():
        raise ValueError("OOF prediction không hợp lệ")
    result = {"fold": fold, "training_samples": len(train_idx), "validation_samples": len(valid_idx),
              "inner_training_samples": len(inner_idx), "inner_validation_samples": len(early_idx),
              "training_distribution": class_distribution(y[train_idx]), "validation_distribution": class_distribution(y[valid_idx]),
              "inner_training_distribution": class_distribution(y[inner_idx]), "inner_validation_distribution": class_distribution(y[early_idx]),
              "roc_auc": float(roc_auc_score(y[valid_idx], prediction)), "average_precision": float(average_precision_score(y[valid_idx], prediction)),
              "best_iteration": trees, "inner_best_auc": inner_auc, "outer_training_auc": training_auc,
              "inner_training_seconds": inner_seconds, "outer_refit_seconds": outer_seconds,
              "training_seconds": inner_seconds + outer_seconds, "wall_seconds": perf_counter() - started,
              "inner_seed": config["seed"] + fold, "unknown_outer_categories": unknown,
              "inner_schema": inner_schema, "outer_schema": outer_schema, **memory.result}
    return result, prediction


def validate_oof(oof, y, splits, rows):
    expected_folds = {int(k.rsplit("_", 1)[1]) for k in splits if k.startswith("outer_valid_")}
    if len(rows) != len(expected_folds) or {r["fold"] for r in rows} != expected_folds:
        raise ValueError("Thiếu hoặc trùng fold metrics")
    if len(oof) != len(y) or not np.array_equal(oof.row_index, np.arange(len(y))):
        raise ValueError("OOF không đủ dòng/không đúng thứ tự gốc")
    if not np.array_equal(oof.y_true, y):
        raise ValueError("OOF sai nhãn")
    p = oof.prediction.to_numpy()
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("OOF probability không hợp lệ")
    for record in rows:
        fold = record["fold"]
        idx = splits[f"outer_valid_{fold}"]
        if not np.all(oof.fold.to_numpy()[idx] == fold):
            raise ValueError("OOF sai fold")
        for key, function in [("roc_auc", roc_auc_score), ("average_precision", average_precision_score)]:
            if abs(function(y[idx], p[idx]) - record[key]) > 1e-12:
                raise ValueError(f"OOF {key} khác metric đã lưu")
    return {"rows": len(y), "pooled_oof_auc": float(roc_auc_score(y, p)), "pooled_oof_ap": float(average_precision_score(y, p))}


def run_experiment(name, kind, frame, y, ids, splits, parameters, config):
    path = OUT / f"oof_{name}.csv"
    records_path = OUT / f"fold_results_{name}.json"
    if path.exists() and records_path.exists():
        records = read_json(records_path)
        oof = pd.read_csv(path)
        if not np.array_equal(oof.id, ids):
            raise ValueError("OOF cached sai ID")
        validate_oof(oof, y, splits, records)
        logging.info("Tái sử dụng %s đã hoàn tất và xác minh", name)
        return records
    predictions = np.full(len(y), np.nan)
    fold_numbers = np.zeros(len(y), dtype="uint8")
    records = []
    checkpoint_dir = OUT / "folds"
    checkpoint_dir.mkdir(exist_ok=True)
    for fold in range(1, config["n_splits"] + 1):
        checkpoint = checkpoint_dir / f"{name}_{fold}.json"
        pred_path = checkpoint.with_suffix(".npy")
        if checkpoint.exists() and pred_path.exists():
            record = read_json(checkpoint)
            if sha256(pred_path) != record["prediction_sha256"]:
                raise ValueError("Checkpoint prediction đã thay đổi")
            prediction = np.load(pred_path)
            logging.info("Tái sử dụng %s fold %d", name, fold)
        else:
            logging.info("Bắt đầu %s fold %d", name, fold)
            save_json(OUT / "run_state.json", {"status": "running", "experiment": name, "fold": fold})
            record, prediction = run_fold(frame, y, splits, fold, kind, parameters, config)
            np.save(pred_path, prediction)
            record.update(experiment=name, model=kind, parameters=parameters, prediction_sha256=sha256(pred_path))
            save_json(checkpoint, record)
        idx = splits[f"outer_valid_{fold}"]
        if prediction.shape != (len(idx),):
            raise ValueError("Checkpoint prediction sai kích thước")
        predictions[idx], fold_numbers[idx] = prediction, fold
        records.append(record)
        logging.info("%s fold %d: AUC=%.8f, AP=%.6f, trees=%d, fit=%.1fs", name, fold, record["roc_auc"], record["average_precision"], record["best_iteration"], record["training_seconds"])
        gc.collect()
    oof = pd.DataFrame({"row_index": np.arange(len(y)), "id": ids, "fold": fold_numbers, "y_true": y, "prediction": predictions})
    validate_oof(oof, y, splits, records)
    oof.to_csv(path, index=False)
    validate_oof(pd.read_csv(path), y, splits, records)
    save_json(records_path, records)
    return records


def verify_stage1():
    snapshot = read_json(OUT / "stage1_snapshot.json")
    changed = [name for name, expected in snapshot.items() if not (ROOT / name).exists() or sha256(ROOT / name) != expected]
    result = {"files_checked": len(snapshot), "unchanged": not changed, "changed": changed}
    save_json(OUT / "stage1_preservation.json", result)
    if changed:
        raise ValueError(f"Stage 1 có file thay đổi: {changed}")
    return result


def run_cv():
    baseline = load_config()
    config = read_json(ROOT / "configs/cv.json")
    verify_stage1()
    stage1 = verify_saved_run(baseline)
    save_json(OUT / "stage1_verification.json", {"valid": True, "auc_recomputed": stage1["validation_roc_auc"],
              "existing_created_at": stage1["created_at_utc"], "ghi_chu": "Stage 1 đã được người dùng chạy lại sau phiên tạo ban đầu; bảo toàn snapshot hiện tại. Early stopping Stage 1 dùng chính holdout; Stage 2 chuyển sang inner validation."})
    audit = read_json(ROOT / "results/evaluations/dataset_audit.json")
    if audit["leakage"]["exact_feature_duplicate_rows"] or audit["leakage"]["rounded_feature_duplicate_rows"]:
        raise ValueError("Cần xem lại group leakage trước CV")
    versions = {}
    for package in ["lightgbm", "xgboost", "catboost", "numpy", "pandas", "scikit-learn", "psutil"]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    save_json(OUT / "environment_resources.json", {"python": sys.version, "executable": sys.executable,
              "versions": versions, "before_loading": resources(), "total_ram_mib": psutil.virtual_memory().total / 2**20,
              "resource_estimate": "Stage 1 train DataFrame khoảng 52 MiB, RSS trước fit khoảng 339 MiB. Ước lượng CV khoảng 400–800 MiB RSS cho LightGBM, 500–1000 MiB cho XGBoost; đây là ước lượng trước chạy. Giữ ≥1536 MiB available trước load và ≥1024 MiB trước mỗi fit/refit, folds/models tuần tự, CPU 2 luồng."})
    effective = {"cv": config, "lightgbm_parameters": baseline["model"], "raw_sha256": stage1["raw_sha256"], "versions": versions}
    lock = OUT / "cv_config_used.json"
    if lock.exists() and read_json(lock) != effective:
        raise ValueError("Config/dữ liệu/package khác run hiện có; không trộn checkpoint")
    save_json(lock, effective)
    require_memory("trước load dữ liệu", config["minimum_start_available_mib"])
    train, test, sample = load_data()
    del test, sample
    gc.collect()
    features = audit["features"]
    if len(features) != 24 or any(c in features for c in [baseline["target"], baseline["id_column"]]):
        raise ValueError("Feature set khác Stage 1")
    y = train[baseline["target"]].astype("uint8").to_numpy()
    ids = train[baseline["id_column"]].to_numpy()
    frame = train[features].copy()
    del train
    gc.collect()
    split_path = OUT / "cv_splits.npz"
    splits = make_splits(y, config)
    if split_path.exists():
        saved = dict(np.load(split_path))
        if set(saved) != set(splits) or any(not np.array_equal(saved[k], splits[k]) for k in splits):
            raise ValueError("Splits lưu khác protocol hiện tại")
        splits = saved
    else:
        np.savez_compressed(split_path, **splits)
    results = {}
    results["lightgbm"] = run_experiment("lightgbm", "lightgbm", frame, y, ids, splits, baseline["model"], config)
    # Xác minh đầy đủ OOF reference trước khi cân nhắc challenger.
    from src.cv_analysis import write_analysis
    write_analysis(results, config, y)
    if config["challenger"] == "xgboost" and versions["xgboost"] is not None:
        save_json(OUT / "run_state.json", {"status": "running", "experiment": "challenger", "phase": "resource_check", "fold": None, "completed_experiments": list(results)})
        require_memory("trước challenger", config["minimum_start_available_mib"])
        results["challenger"] = run_experiment("challenger", "xgboost", frame, y, ids, splits, config["challenger_parameters"], config)
        write_analysis(results, config, y)
    if config["targeted_ablation"]:
        save_json(OUT / "run_state.json", {"status": "running", "experiment": "lightgbm_no_scam", "phase": "resource_check", "fold": None, "completed_experiments": list(results)})
        require_memory("trước targeted ablation", config["minimum_start_available_mib"])
        reduced = frame.drop(columns="is_ai_generated_scam_attempt")
        results["lightgbm_no_scam"] = run_experiment("lightgbm_no_scam", "lightgbm", reduced, y, ids, splits, baseline["model"], config)
        del reduced
    del frame
    gc.collect()
    write_analysis(results, config, y, final=True)
    verify_stage1()
    save_json(OUT / "run_state.json", {"status": "complete", "experiments": list(results), "completed_at_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "run_log.txt", encoding="utf-8"), logging.StreamHandler()], force=True)
    try:
        run_cv()
    except Exception as exc:
        state = read_json(OUT / "run_state.json") if (OUT / "run_state.json").exists() else {}
        state.update(status="blocked_memory" if isinstance(exc, MemoryError) else "failed", error=f"{type(exc).__name__}: {exc}", resources=resources())
        save_json(OUT / "run_state.json", state)
        logging.exception("Stage 2 dừng; các fold hoàn tất được giữ để tiếp tục")
        sys.exit(2 if isinstance(exc, MemoryError) else 1)
