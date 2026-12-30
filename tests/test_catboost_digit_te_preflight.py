"""Tests thật cho các gates có thể kiểm trước CatBoost; không giả lập API fit."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scripts import run_catboost_digit_te as runner


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.truth = pd.DataFrame({'id': np.arange(10, 16), 'is_fraud': [0, 1, 0, 1, 0, 1]})
        self.oof = pd.DataFrame(dict(row_index=np.arange(6), id=self.truth.id, fold=[1, 1, 2, 2, 3, 3],
                                     y_true=self.truth.is_fraud, prediction=[.1, .8, .2, .7, .3, .6]))
        self.splits = {f'outer_valid_{fold}': np.flatnonzero(self.oof.fold == fold) for fold in [1, 2, 3]}
        self.records = []
        for fold in [1, 2, 3]:
            subset = self.oof.loc[self.oof.fold == fold]
            self.records.append(dict(fold=fold, roc_auc=roc_auc_score(subset.y_true, subset.prediction),
                average_precision=average_precision_score(subset.y_true, subset.prediction)))

    def check(self, oof):
        return runner.validate_alignment(oof, self.truth, self.splits, self.records)

    def test_valid_alignment(self):
        self.assertEqual(self.check(self.oof)['rows'], 6)

    def test_reordered_ids_rejected(self):
        bad = self.oof.copy(); bad.loc[[0, 1], 'id'] = [11, 10]
        with self.assertRaises(ValueError): self.check(bad)

    def test_duplicate_ids_rejected(self):
        bad = self.oof.copy(); bad.loc[1, 'id'] = 10
        with self.assertRaises(ValueError): self.check(bad)

    def test_wrong_labels_rejected(self):
        bad = self.oof.copy(); bad.loc[0, 'y_true'] = 1
        with self.assertRaises(ValueError): self.check(bad)

    def test_wrong_fold_rejected(self):
        bad = self.oof.copy(); bad.loc[0, 'fold'] = 2
        with self.assertRaises(ValueError): self.check(bad)

    def test_missing_or_invalid_probability_rejected(self):
        for value in [np.nan, np.inf, -.1, 1.1]:
            bad = self.oof.copy(); bad.loc[0, 'prediction'] = value
            with self.assertRaises(ValueError): self.check(bad)
        with self.assertRaises(ValueError): self.check(self.oof.iloc[:-1])

    def test_changed_predictions_fail_metric_recompute(self):
        bad = self.oof.copy(); bad.loc[0, 'prediction'] = .9
        with self.assertRaises(ValueError): self.check(bad)

    def test_missing_dependency_is_explicit_blocker(self):
        with patch.object(runner.importlib, 'import_module', side_effect=ModuleNotFoundError("No module named 'catboost'")):
            result = runner.dependency_check()
        self.assertEqual(result['status'], 'dependency_blocked')
        self.assertFalse(result['runtime_compatibility_verified'])
        self.assertFalse(result['imported'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
