"""Kiểm tra ranh giới Leakage, submission sai và artifact huấn luyện thực tế."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.common import ROOT, fit_schema, load_config, transform
from scripts.run_baseline import validate_submission, verify_saved_run


class Stage1Tests(unittest.TestCase):
    def test_vocabulary_excludes_unused_validation_level(self):
        frame = pd.DataFrame({"loai": pd.Categorical(["a", "b"], categories=["a", "b", "validation_only"]), "so": [1, 2]})
        schema = fit_schema(frame)
        self.assertEqual(schema["categories"]["loai"], ["a", "b"])
        validation = pd.DataFrame({"loai": ["validation_only", "a"], "so": [3, 4]})
        result = transform(validation, schema)
        self.assertTrue(pd.isna(result.loai.iloc[0]))
        self.assertEqual(result.loai.iloc[1], "a")

    def test_feature_order_is_enforced(self):
        frame = pd.DataFrame({"a": [1], "b": [2]})
        with self.assertRaises(ValueError):
            transform(frame[["b", "a"]], fit_schema(frame))

    def test_corrupted_submission_is_rejected(self):
        config = load_config()
        identifier, target = config["id_column"], config["target"]
        sample = pd.DataFrame({identifier: np.arange(200), target: np.linspace(.001, .999, 200)})
        test = sample[[identifier]]
        cases = {}
        cases["missing_row"] = sample.iloc[:-1].copy()
        cases["reversed_ids"] = sample.iloc[::-1].copy()
        for name, value in [("nan", np.nan), ("infinity", np.inf), ("above_one", 1.1), ("below_zero", -.1)]:
            frame = sample.copy()
            frame.loc[0, target] = value
            cases[name] = frame
        cases["binary_labels"] = sample.assign(**{target: np.arange(200) % 2})
        cases["constant_probability"] = sample.assign(**{target: .02})
        cases["wrong_column_order"] = sample[[target, identifier]]
        cases["extra_index"] = sample.assign(**{"Unnamed: 0": np.arange(200)})
        with tempfile.TemporaryDirectory(prefix="stage1_submission_") as folder:
            path = Path(folder) / "submission.csv"
            sample.to_csv(path, index=False)
            self.assertTrue(validate_submission(path, test, sample, config)["valid"])
            for name, frame in cases.items():
                with self.subTest(case=name):
                    frame.to_csv(path, index=False)
                    with self.assertRaises(ValueError):
                        validate_submission(path, test, sample, config)

    def test_saved_run_and_independent_auc(self):
        metrics = verify_saved_run(load_config())
        pred = pd.read_csv(ROOT / "results/evaluations/validation_predictions.csv")
        n1 = int(pred.y_true.sum())
        n0 = len(pred) - n1
        auc = (rankdata(pred.prediction)[pred.y_true == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        self.assertAlmostEqual(auc, metrics["validation_roc_auc"], places=12)

    def test_saved_split_matches_original_labels(self):
        split = np.load(ROOT / "results/evaluations/split_indices.npz")
        train = pd.read_csv(ROOT / "data/raw/train.csv", usecols=["id", "is_fraud"])
        pred = pd.read_csv(ROOT / "results/evaluations/validation_predictions.csv")
        fit_idx, val_idx = split["training"], split["validation"]
        self.assertEqual(len(np.intersect1d(fit_idx, val_idx)), 0)
        self.assertEqual(len(np.union1d(fit_idx, val_idx)), len(train))
        np.testing.assert_array_equal(val_idx, pred.row_index)
        np.testing.assert_array_equal(train.iloc[val_idx].id.to_numpy(), pred.id.to_numpy())
        np.testing.assert_array_equal(train.iloc[val_idx].is_fraud.to_numpy(), pred.y_true.to_numpy())
        self.assertLess(abs(train.iloc[fit_idx].is_fraud.mean() - train.iloc[val_idx].is_fraud.mean()), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
