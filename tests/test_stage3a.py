"""Kiểm tra Stage 3A mà không huấn luyện lại reference seed 42."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts import run_stage3a as s


class Stage3ATests(unittest.TestCase):
    def test_plan_only_changes_splits_and_one_feature(self):
        original=s.cv.read_json(s.ROOT/'configs/cv.json')
        for name,seed,excluded in s.PLAN:
            cfg=s.experiment_config(original,seed)
            self.assertEqual(cfg['minimum_start_available_mib'],original['minimum_start_available_mib'])
            self.assertEqual(cfg['minimum_phase_available_mib'],original['minimum_phase_available_mib'])
            self.assertEqual(cfg['early_stopping_rounds'],original['early_stopping_rounds'])
            self.assertIsNone(cfg['challenger'])
            self.assertIn(excluded,[[],[s.SCAM]])
            self.assertNotEqual(name,'lightgbm_seed42')
        self.assertEqual(s.PLAN[0],('lightgbm_seed2026',2026,[]))

    def test_memory_guard_unchanged(self):
        with patch('scripts.run_cv.resources',return_value={'available_mib':800,'rss_mib':150}):
            with self.assertRaises(MemoryError):s.cv.require_memory('Stage 3A test',1536)

    def test_real_completed_artifacts(self):
        truth=pd.read_csv(s.ROOT/'data/raw/train.csv',usecols=['id','is_fraud'])
        params=s.load_config()['model']
        features=s.cv.read_json(s.ROOT/'results/evaluations/dataset_audit.json')['features']
        completed=0
        for name,seed,exclude in s.PLAN:
            path=s.OUT/f'oof_{name}.csv'
            if not path.exists():continue
            completed+=1
            records=s.cv.read_json(s.OUT/f'fold_results_{name}.json')
            split_path=s.OLD/'cv_splits.npz' if seed==42 else s.OUT/'cv_splits_seed2026.npz'
            splits=dict(np.load(split_path))
            s.cv.validate_splits(splits,truth.is_fraud.to_numpy())
            oof=pd.read_csv(path)
            s.cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,records)
            np.testing.assert_array_equal(oof.id,truth.id)
            for r in records:
                self.assertEqual(r['parameters'],params)
                self.assertEqual(r['inner_seed'],seed+r['fold'])
                self.assertEqual(r['inner_schema']['features'],[f for f in features if f not in exclude])
                self.assertEqual(r['outer_schema']['features'],[f for f in features if f not in exclude])
        if not completed:self.skipTest('Chưa có experiment Stage 3A hoàn tất')
        if s.cv.read_json(s.OUT/'run_state.json')['status']=='complete':self.assertEqual(completed,3)

    def test_prior_stages_unchanged(self):
        self.assertTrue(s.preserve()['unchanged'])


if __name__=='__main__':unittest.main(verbosity=2)
