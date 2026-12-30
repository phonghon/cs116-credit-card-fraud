"""Tiện ích nhỏ dùng chung cho Stage 1; không biến đổi dữ liệu gốc."""
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "2")

import numpy as np
import pandas as pd


def load_config(path=None):
    path = Path(path) if path else ROOT / "configs/baseline.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = Path(config["python_executable"]).resolve()
    if Path(sys.executable).resolve() != expected:
        raise RuntimeError(f"Hãy chạy bằng {expected}; hiện tại: {sys.executable}")
    return config


def save_json(path, value):
    def convert(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, (Path,)):
            return str(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(type(obj).__name__)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def setup_logging(name):
    folder = ROOT / "results/logs"
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(folder / f"{name}.log", encoding="utf-8"), logging.StreamHandler()], force=True)


def load_data():
    """Suy luận dtype từ CSV; chỉ nén kiểu không mất giá trị, chưa fit preprocessing."""
    frames = []
    for name in ("train", "test", "sample_submission"):
        frame = pd.read_csv(ROOT / f"data/raw/{name}.csv")
        for col in frame.select_dtypes(include=["str", "object"]).columns:
            frame[col] = frame[col].astype("category")
        # Giữ float64 để audit/duplicate kiểm tra đúng giá trị đã đọc; giảm integer an toàn.
        for col in frame.select_dtypes(include=["integer"]).columns:
            frame[col] = pd.to_numeric(frame[col], downcast="integer")
        frames.append(frame)
    return tuple(frames)


def categorical_columns(frame):
    return frame.select_dtypes(include=["category", "object", "str"]).columns.tolist()


def fit_schema(frame):
    """Vocabulary chỉ lấy từ các giá trị xuất hiện trong training split."""
    cats = categorical_columns(frame)
    return {"features": frame.columns.tolist(), "categories": {
        col: sorted(frame[col].dropna().astype(str).unique().tolist()) for col in cats}}


def transform(frame, schema):
    if frame.columns.tolist() != schema["features"]:
        raise ValueError("Schema hoặc thứ tự feature không khớp")
    out = frame.copy()
    for col, categories in schema["categories"].items():
        out[col] = pd.Categorical(out[col], categories=categories)
    # Unknown category -> NaN; LightGBM xử lý missing trực tiếp, không fit imputer/scaler.
    return out


def check_raw_schema(train, test, sample, config):
    target, identifier = config["target"], config["id_column"]
    if set(train[target].unique()) != {0, 1} or train[target].isna().any():
        raise ValueError("Target phải có đúng hai lớp 0/1, không missing")
    if train.drop(columns=target).columns.tolist() != test.columns.tolist():
        raise ValueError("Schema train/test không khớp")
    if sample.columns.tolist() != [identifier, target] or len(sample) != len(test):
        raise ValueError("Sample submission không khớp")
    if not np.array_equal(sample[identifier].to_numpy(), test[identifier].to_numpy()):
        raise ValueError("ID/thứ tự sample submission không khớp test")
    if not train[identifier].is_unique or not test[identifier].is_unique:
        raise ValueError("ID không unique")
    return [c for c in test.columns if c != identifier]
