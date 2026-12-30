"""Kiểm tra median, calibration splits và final model/submission thật."""
import unittest
import numpy as np
import pandas as pd
import joblib
from scripts import train_final_s2 as s


class FinalS2Tests(unittest.TestCase):
    def test_median_ignores_fold_scores_and_does_not_scale(self):
        rows=[dict(fold=i,best_iteration=n,roc_auc=score,cap_limited=False) for i,n,score in [(1,100,.7),(2,200,.8),(3,900,.99),(4,400,.9),(5,300,.6)]]
        self.assertEqual(s.select_rounds(rows)['final_rounds'],300)
        self.assertEqual(s.select_rounds(rows)['median'],300)
        with self.assertRaises(ValueError):s.select_rounds(rows[:-1])

    def test_s2_and_old_artifacts(self):
        config=s.cv.read_json(s.OUT/'calibration_config.json')
        p=config['parameters'];self.assertEqual((p['num_leaves'],p['max_depth'],p['min_child_samples'],p['n_estimators']),(4,2,50,6000))
        self.assertEqual(len(config['features']),24);self.assertNotIn('id',config['features']);self.assertNotIn('is_fraud',config['features'])
        s.preserve()

    def test_real_calibration_and_median(self):
        path=s.OUT/'final_rounds_selection.json'
        if not path.exists():self.skipTest('Calibration chưa hoàn tất')
        truth=pd.read_csv(s.ROOT/'data/raw/train.csv',usecols=['is_fraud']).is_fraud.to_numpy();splits=dict(np.load(s.OUT/'calibration_splits.npz'));seen=np.zeros(len(truth),dtype=int)
        rows=[]
        for fold in range(1,6):
            ti,vi=splits[f'train_{fold}'],splits[f'validation_{fold}'];self.assertEqual(len(np.intersect1d(ti,vi)),0)
            np.testing.assert_array_equal(np.union1d(ti,vi),np.arange(len(truth)));seen[vi]+=1
            self.assertEqual(set(truth[vi]),{0.,1.});rows.append(s.cv.read_json(s.OUT/f'calibration_fold{fold}.json'))
            curve=s.cv.read_json(s.OUT/f'calibration_curve{fold}.json')['validation_auc']
            self.assertAlmostEqual(max(curve),rows[-1]['roc_auc'],places=10)
        self.assertTrue(np.all(seen==1));self.assertEqual(s.select_rounds(rows),s.cv.read_json(path))

    def test_final_reload_and_submission(self):
        if not s.MODEL.exists():self.skipTest('Final model chưa train')
        status=s.validate_saved();self.assertTrue(status['valid'])
        model=joblib.load(s.MODEL);selection=s.cv.read_json(s.OUT/'final_rounds_selection.json')
        self.assertEqual(model['model'].booster_.num_trees(),selection['final_rounds'])
        self.assertEqual(model['schema'],s.cv.read_json(s.SCHEMA))
        self.assertEqual(model['config']['n_estimators'],selection['final_rounds'])


if __name__=='__main__':unittest.main(verbosity=2)
