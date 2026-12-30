"""Test protocol bằng dữ liệu nhỏ/mocks; không train model khi thiếu RAM."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common import ROOT, fit_schema, transform
from src.cv_analysis import paired_bootstrap
from scripts.run_cv import (OUT, make_splits, read_json, require_memory, run_fold,
                            validate_oof, validate_splits, verify_stage1)


class Stage2Tests(unittest.TestCase):
    def setUp(self):
        self.config = dict(read_json(ROOT / "configs/cv.json"), minimum_phase_available_mib=0)
        self.y = np.tile([0, 1], 150).astype("uint8")
        self.splits = make_splits(self.y, self.config)

    def test_partitions_and_seed(self):
        self.assertTrue(np.all(validate_splits(self.splits, self.y) == 1))
        other = make_splits(self.y, self.config)
        for key in self.splits:
            np.testing.assert_array_equal(self.splits[key], other[key])
        corrupt = {k:v.copy() for k,v in self.splits.items()}
        corrupt["inner_train_1"][0] = corrupt["outer_valid_1"][0]
        with self.assertRaises(ValueError):
            validate_splits(corrupt, self.y)

    def test_outer_labels_do_not_reach_fitting(self):
        fold = 1
        outer, valid, inner, early = [self.splits[f"{k}_{fold}"] for k in ["outer_train", "outer_valid", "inner_train", "inner_valid"]]
        frame = pd.DataFrame({"number": np.arange(len(self.y)), "category": pd.Categorical(["common"] * len(self.y))})
        frame["category"] = frame.category.cat.add_categories(["outer_only", "inner_validation_only"])
        frame.loc[valid, "category"] = "outer_only"
        frame.loc[early, "category"] = "inner_validation_only"
        calls = []
        def select(kind, train_x, train_y, early_x, early_y, parameters, patience):
            np.testing.assert_array_equal(train_x.index, inner)
            np.testing.assert_array_equal(early_x.index, early)
            np.testing.assert_array_equal(train_y, self.y[inner])
            np.testing.assert_array_equal(early_y, self.y[early])
            self.assertEqual(list(train_x.category.cat.categories), ["common"])
            self.assertTrue(early_x.category.isna().all())
            calls.append("inner")
            return 5, 0., .5
        def refit(kind, outer_x, outer_y, valid_x, parameters, trees):
            np.testing.assert_array_equal(outer_x.index, outer)
            np.testing.assert_array_equal(outer_y, self.y[outer])
            np.testing.assert_array_equal(valid_x.index, valid)
            self.assertNotIn("outer_only", outer_x.category.cat.categories)
            self.assertTrue(valid_x.category.isna().all())
            self.assertEqual(trees, 5)
            calls.append("outer_refit_without_valid_y")
            return np.linspace(.01, .99, len(valid)), 0., .6
        with patch("scripts.run_cv.select_iterations", side_effect=select), patch("scripts.run_cv.refit_predict", side_effect=refit):
            result, _ = run_fold(frame, self.y, self.splits, fold, "lightgbm", {}, self.config)
        self.assertEqual(calls, ["inner", "outer_refit_without_valid_y"])
        self.assertEqual(result["unknown_outer_categories"]["category"], len(valid))

    def test_oof_corruptions_rejected(self):
        fold_ids = np.zeros(len(self.y), dtype=int)
        prediction = np.linspace(.01, .99, len(self.y))
        records = []
        for fold in [1, 2, 3]:
            idx = self.splits[f"outer_valid_{fold}"]
            fold_ids[idx] = fold
            records.append({"fold": fold, "roc_auc": roc_auc_score(self.y[idx], prediction[idx]), "average_precision": average_precision_score(self.y[idx], prediction[idx])})
        oof = pd.DataFrame({"row_index": np.arange(len(self.y)), "fold": fold_ids, "y_true": self.y, "prediction": prediction})
        validate_oof(oof, self.y, self.splits, records)
        for value in [np.nan, np.inf, -.1, 1.1]:
            with self.subTest(prediction=value):
                bad = oof.copy()
                bad.loc[0, "prediction"] = value
                with self.assertRaises(ValueError):
                    validate_oof(bad, self.y, self.splits, records)
        for bad in [oof.iloc[::-1], oof.iloc[:-1], oof.assign(fold=1), oof.assign(y_true=1-self.y)]:
            with self.assertRaises(ValueError):
                validate_oof(bad, self.y, self.splits, records)
        with self.assertRaises(ValueError):
            validate_oof(oof, self.y, self.splits, records[:-1])

    def test_bootstrap_ties_matches_explicit_resampling(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        a = np.array([.1, .1, .5, .7, .2, .5, .7, .7])
        b = np.array([.1, .3, .3, .4, .2, .8, .8, .9])
        actual = paired_bootstrap(y, a, b, repetitions=20, seed=42)
        rng = np.random.default_rng(42)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        delta = []
        for _ in range(20):
            indices = np.r_[pos[rng.integers(len(pos), size=len(pos))], neg[rng.integers(len(neg), size=len(neg))]]
            delta.append(roc_auc_score(y[indices], b[indices]) - roc_auc_score(y[indices], a[indices]))
        np.testing.assert_allclose(actual["conditional_95pct_interval"], np.quantile(delta, [.025, .975]), atol=1e-12)

    def test_memory_guard_stops_before_training(self):
        with patch("scripts.run_cv.resources", return_value={"available_mib": 400, "rss_mib": 100}):
            with self.assertRaises(MemoryError):
                require_memory("test", 1536)

    def test_stage1_preserved(self):
        self.assertTrue(verify_stage1()["unchanged"])

    def test_real_oof_if_available(self):
        if not (OUT / "cv_summary.json").exists():
            self.skipTest("Chưa có CV thực tế; thiếu RAM. Không coi test synthetic là kết quả CV.")
        report = read_json(OUT / "cv_summary.json")
        train = pd.read_csv(ROOT / "data/raw/train.csv", usecols=["id", "is_fraud"])
        splits = dict(np.load(OUT / "cv_splits.npz"))
        validate_splits(splits, train.is_fraud.to_numpy())
        for name, summary in report["experiments"].items():
            oof = pd.read_csv(OUT / f"oof_{name}.csv")
            actual = validate_oof(oof, train.is_fraud.to_numpy(), splits, read_json(OUT / f"fold_results_{name}.json"))
            np.testing.assert_array_equal(oof.id, train.id)
            self.assertAlmostEqual(actual["pooled_oof_auc"], summary["pooled_oof_auc"], places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
