"""Prepare three fixed, unscored blends of existing test predictions; never submit.

This is a separate public-prediction diagnostic requested on 2026-11-30.
It does not change E17--E27 protocols or the self-generated finalist registry.
"""
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "2"

import hashlib
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/evaluations/public_blend_diagnostic_20261130"
DOWNLOADS = Path(r"C:\Users\ADMIN\Downloads")
N = 299984
SOURCES = {
    "public_download_1": {
        "path": DOWNLOADS / "submission.csv",
        "sha256": "5c7e5518ac4beae1680675c585f006a7956d220338abf72a6951ae83f81579b8",
        "public_auc_user_reported": 0.95560,
        "identity": "First tab/download; associated with areebbb by user-reported order; exact notebook version unverified",
    },
    "dennis": {
        "path": DOWNLOADS / "submission (1).csv",
        "sha256": "742eb5d06a9d34f2fd4e065f5afd2410a0f3400ef39175c835a109f05fde0a4d",
        "public_auc_user_reported": 0.95794,
        "identity": "SHA256 matches saved output proof in the supplied Dennis notebook",
    },
    "monya": {
        "path": DOWNLOADS / "submission (2).csv",
        "sha256": "543afaa70222b5ada69c6976437e7cf1c544a078f4f5d41d883d7d8b8cd0026e",
        "public_auc_user_reported": 0.95792,
        "identity": "SHA256 matches monya reference replay assertion in the supplied areebbb notebook",
    },
    "own_R21_E27": {
        "path": ROOT / "results/submissions/submission_final_r21_01_e27.csv",
        "sha256": "181341f450dac201ebaacbd977dd0c2b10867c33356eec2b81c895598768694c",
        "public_auc_user_reported": None,
        "identity": "Self-generated R21-01 GB75/B325 finalist; matches E27 submission_validation.json",
    },
}
# Freeze these hypotheses before inspecting candidate rank diagnostics.
# These weights are not learned or justified as optimal by test correlation.
RECIPES = {
    "B01_public50_50": {"dennis": 0.50, "monya": 0.50},
    "B02_public98_own02": {"dennis": 0.98, "own_R21_E27": 0.02},
    "B03_public95_own05": {"dennis": 0.95, "own_R21_E27": 0.05},
}
NOTEBOOKS = {
    "dennis": "s6e11-fraud-signal-rank-fusion-four-refinements.ipynb",
    "areebbb": "s6e11-the-small-rank-shift-that-hit-0-95799.ipynb",
    "monya": "s6e11-zero-fraud-zones-and-rank-extrapolation.ipynb",
}
URLS = {
    "dennis": "https://www.kaggle.com/code/dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements",
    "areebbb": "https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799?scriptVersionId=375799803",
    "monya": "https://www.kaggle.com/code/monya1/s6e11-zero-fraud-zones-and-rank-extrapolation",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def rank01(values):
    return (rankdata(values, method="average") - 0.5) / len(values)


def load_aligned(path, ids):
    frame = pd.read_csv(path)
    require(list(frame.columns) == ["id", "is_fraud"], f"Wrong columns: {path}")
    require(len(frame) == N and frame.id.is_unique, f"Wrong row count or duplicate IDs: {path}")
    require(pd.api.types.is_integer_dtype(frame.id.dtype), f"Noninteger IDs: {path}")
    require(set(frame.id) == set(ids), f"Wrong test ID set: {path}")
    values = frame.set_index("id").loc[ids, "is_fraud"].to_numpy(dtype=np.float64)
    require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), f"Invalid scores: {path}")
    require(np.unique(values).size > 2, f"Degenerate scores: {path}")
    return values


def movement(candidate, reference):
    delta = np.abs(rankdata(candidate) - rankdata(reference))
    k = max(1, int(0.01 * len(candidate)))
    top_c = set(np.argpartition(candidate, -k)[-k:])
    top_r = set(np.argpartition(reference, -k)[-k:])
    return {
        "rows_reordered": int(np.count_nonzero(delta)),
        "median_abs_rank_change": float(np.median(delta)),
        "p99_abs_rank_change": float(np.quantile(delta, 0.99)),
        "top_1pct_overlap": len(top_c & top_r) / k,
        "spearman_vs_dennis": float(np.corrcoef(rank01(candidate), rank01(reference))[0, 1]),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inputs").mkdir(exist_ok=True)
    (OUT / "candidates").mkdir(exist_ok=True)
    sample_path = ROOT / "data/raw/sample_submission.csv"
    test_path = ROOT / "data/raw/test.csv"
    own_validation_path = ROOT / "results/evaluations/experiment27_final_submission/submission_validation.json"
    own_validation = json.loads(own_validation_path.read_text(encoding="utf-8"))
    require(own_validation["passed"] and own_validation["SHA256"] == SOURCES["own_R21_E27"]["sha256"], "E27 manifest mismatch")
    sample = pd.read_csv(sample_path)
    test_ids = pd.read_csv(test_path, usecols=["id"])["id"]
    require(len(sample) == N and sample.id.is_unique and sample.id.equals(test_ids), "Sample/test ID mismatch")
    ids = sample.id.to_numpy()
    original_paths = [sample_path, test_path, own_validation_path] + [s["path"] for s in SOURCES.values()]
    original_paths += [DOWNLOADS / name for name in NOTEBOOKS.values()]
    original_hashes = {str(p): sha(p) for p in original_paths}

    source_records = {}
    for name, source in SOURCES.items():
        snapshot = OUT / "inputs" / (name + ".csv")
        if not snapshot.exists():
            require(sha(source["path"]) == source["sha256"], f"Source changed: {source['path']}")
            shutil.copyfile(source["path"], snapshot)
        require(sha(snapshot) == source["sha256"], f"Snapshot changed: {snapshot}")
        source_records[name] = {**source, "path": str(source["path"]), "snapshot": str(snapshot.relative_to(OUT))}

    provenance = {}
    for name, filename in NOTEBOOKS.items():
        path = DOWNLOADS / filename
        notebook = json.loads(path.read_text(encoding="utf-8"))
        metadata = notebook.get("metadata", {})
        provenance[name] = {
            "url": URLS[name], "local_path": str(path), "sha256": sha(path),
            "kaggle_inputs": metadata.get("kaggle", {}).get("dataSources", []),
            "public_notebook_executed": False,
        }
    protocol = {
        "name": "public_blend_diagnostic_20261130", "sources": source_records,
        "notebook_provenance": provenance, "recipes": RECIPES,
        "score_attribution": "Public scores are user-reported left-to-right, mapped to download order. No Kaggle API verification. Own finalist Public score is unassigned.",
        "transformation": "u(x)=(average_tie_rank(x)-0.5)/n; candidate=u(sum(weight*u(member)))",
        "selection": "Three fixed hypotheses. No fitting, OOF weight optimization, public-score forecasting or test-label access.",
        "priorities": ["B02_public98_own02", "B01_public50_50", "B03_public95_own05"],
        "priority_reason": "Small own-model contribution tests independent signal with limited movement; this is a heuristic testing order, not evidence of improved AUC.",
        "provenance_policy": "Contains external public predictions by the current explicit blend request; separate from historical self-generated-only experiments and finalist registry.",
        "original_inputs_sha256": original_hashes,
        "resources": {"threads_max": 2, "learner_fits": 0, "gpu": False},
        "submission": "Prepared locally only; no external upload or submission.",
    }
    frozen = OUT / "frozen_protocol.json"
    if frozen.exists():
        require(json.loads(frozen.read_text(encoding="utf-8")) == protocol, "Frozen protocol changed; refusing to overwrite")
    else:
        save_json("frozen_protocol.json", protocol)

    values = {n: load_aligned(OUT / s["snapshot"], ids) for n, s in source_records.items()}
    ranks = {n: rank01(v) for n, v in values.items()}
    correlation = pd.DataFrame(ranks).corr()
    correlation.to_csv(OUT / "spearman_correlations.csv", index_label="source")
    reference = values["dennis"]
    source_diagnostics = [{"source": n, **movement(v, reference)} for n, v in values.items()]
    pd.DataFrame(source_diagnostics).to_csv(OUT / "source_rank_diagnostics.csv", index=False)

    candidate_rows = []
    validations = []
    candidates = {}
    for name, weights in RECIPES.items():
        require(abs(sum(weights.values()) - 1) < 1e-12 and all(w > 0 for w in weights.values()), "Invalid weights")
        score = sum(w * ranks[member] for member, w in weights.items())
        predictions = rank01(score)
        path = OUT / "candidates" / (name + ".csv")
        # Serialize in memory first to avoid overwriting a changed existing output.
        frame = pd.DataFrame({"id": ids, "is_fraud": predictions})
        serialized = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
        expected_hash = hashlib.sha256(serialized).hexdigest()
        if path.exists():
            require(sha(path) == expected_hash, f"Existing candidate changed: {path}")
        else:
            path.write_bytes(serialized)
        loaded = load_aligned(path, ids)
        require(pd.read_csv(path).id.equals(sample.id), f"Output ID order mismatch: {name}")
        error = float(np.max(np.abs(loaded - predictions)))
        require(error <= 1e-15, f"Serialization mismatch: {name}")
        require(np.array_equal(rankdata(loaded), rankdata(score)), f"Serialization rank mismatch: {name}")
        require(not np.array_equal(rankdata(loaded), rankdata(reference)), f"Unchanged candidate: {name}")
        candidates[name] = loaded
        validations.append({"candidate": name, "rows": N, "schema": "id,is_fraud", "passed": True,
                            "finite": True, "range_0_1": True, "id_alignment": True,
                            "serialization_max_abs_error": error, "serialization_rank_parity": True,
                            "sha256": sha(path), "path": str(path.relative_to(OUT))})
        candidate_rows.append({"candidate": name, "weights": json.dumps(weights),
                               "public_auc": None, "evaluation_status": "unscored",
                               **movement(loaded, reference)})
    for a, b in combinations(candidates, 2):
        require(not np.array_equal(rankdata(candidates[a]), rankdata(candidates[b])), f"Duplicate candidate ranks: {a}, {b}")
    pd.DataFrame(candidate_rows).to_csv(OUT / "candidate_diagnostics.csv", index=False)
    require(all(sha(Path(p)) == h for p, h in original_hashes.items()), "A source/historical input changed")
    save_json("validation.json", {"passed": True, "candidates": validations,
                                 "input_files_unchanged": len(original_hashes), "no_duplicate_candidate_ranks": True,
                                 "learner_fits": 0, "public_predictions_executed": False,
                                 "Kaggle_uploaded": False, "test_labels_accessed": False})
    save_json("run_state.json", {"status": "candidates_ready_unscored", "candidate_count": len(RECIPES),
                                "Kaggle_uploaded": False, "confirmed_auc_improvement": False})
    report = f"""# Public blend diagnostic — 30/11/2026

Đã tạo ba giả thuyết ensemble cố định từ predictions có sẵn; không train và chưa submit.
Public AUC người dùng báo: download 1 = 0.95560; Dennis = 0.95794; monya = 0.95792.
Mapping điểm theo thứ tự người dùng và downloads; file Dennis/monya còn được đối chiếu hashes từ notebooks.
Không gán Public AUC cho file R21/E27 vì chưa có score gắn với hash này trong lượt hiện tại.

## Kết quả kiểm tra thực tế

- 299.984 IDs khớp sample và test cho cả bốn nguồn; đủ số dòng và scores hữu hạn trong [0,1].
- Spearman Dennis–monya: {correlation.loc['dennis', 'monya']:.8f}.
- Spearman Dennis–own R21/E27: {correlation.loc['dennis', 'own_R21_E27']:.8f}.
- File download 1 không khớp hash winner 0.95799 ghi trong notebook areebbb đã cung cấp.
- Hai nguồn public mạnh nhất rất giống nhau; model tự train khác hơn. Khác nhau không chứng minh tăng AUC.

## Ba candidates

| File trong candidates/ | Công thức trên percentile ranks | Public AUC |
|---|---|---|
| B01_public50_50.csv | 50% Dennis + 50% monya | Chưa chấm |
| B02_public98_own02.csv | 98% Dennis + 2% R21/E27 | Chưa chấm |
| B03_public95_own05.csv | 95% Dennis + 5% R21/E27 | Chưa chấm |

Từng member được chuyển về u(x)=(rank(x)-0.5)/n trước khi cộng. Sau đó rerank kết quả về (0,1).
Không trộn trực tiếp percentile ranks của public với xác suất raw của model mình.
Không thêm zero-fraud rule hoặc tối ưu/tune weights; giữ ba công thức trên.
Thứ tự thử mang tính giả thuyết: B02, B01, rồi mới B03 nếu cần. Không dự báo hoặc đảm bảo tăng điểm.
Nguồn 0.95560 được giữ để chẩn đoán, không đưa vào ba blends đầu.

## Giới hạn và nguồn gốc

Không có matched OOF đầy đủ cho final public pipelines, nên không tính được local AUC/CI cho blends.
Test correlation, top-1% overlap và rank movement không cho biết lỗi nào đúng hay sai.
Các sources có chung tổ tiên; đây không phải ba model độc lập.
Public feedback không chứng minh Private AUC; chọn theo nhiều submissions có selection bias.
Các CSV này chứa public predictions theo yêu cầu ensemble hiện tại, không phải submission tự train hoàn toàn.
E17–E27, models, source files và finalist registry được giữ nguyên.

## Tái lập

```powershell
Set-Location 'D:\\UIT\\CS116\\Credit_Card_Fraud'
& 'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe' scripts/prepare_public_blend_diagnostic.py
```

Lần chạy lại xác minh frozen protocol, hashes nguồn/snapshots và candidates; không fit hoặc tự submit.
Xem validation.json, spearman_correlations.csv, source_rank_diagnostics.csv và candidate_diagnostics.csv.
"""
    (OUT / "analysis_vi.md").write_text(report, encoding="utf-8")
    manifest = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob("*"))
                if p.is_file() and p.name != "artifact_manifest.json"}
    save_json("artifact_manifest.json", {"files": manifest, "runner_sha256": sha(Path(__file__))})
    print(json.dumps({"status": "candidates_ready_unscored", "output": str(OUT),
                      "spearman_dennis_monya": float(correlation.loc["dennis", "monya"]),
                      "spearman_dennis_own": float(correlation.loc["dennis", "own_R21_E27"]),
                      "candidate_files": [v["path"] for v in validations], "validation_passed": True,
                      "Kaggle_uploaded": False}, indent=2))


if __name__ == "__main__":
    main()
