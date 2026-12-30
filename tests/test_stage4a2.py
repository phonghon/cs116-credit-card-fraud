import unittest
import numpy as np
import pandas as pd
from scripts import run_stage4a2 as s
from src.risk_interactions import add_interactions,NEW_FEATURES


class InteractionTests(unittest.TestCase):
    def test_exact_features_and_no_mutation(self):
        x=pd.DataFrame(dict(cvv_retry_count=[0,2,3],is_new_merchant=[True,False,True],velocity_score=[1.,2.5,4.],txn_count_last_24h=[0,3,5],other=pd.Categorical(['a','b','a'])))
        before=x.copy(deep=True);out=add_interactions(x)
        pd.testing.assert_frame_equal(x,before);pd.testing.assert_frame_equal(out[x.columns],x)
        self.assertEqual(out.columns.tolist(),x.columns.tolist()+NEW_FEATURES)
        np.testing.assert_array_equal(out.cvv_x_newmerchant,[0.,0.,3.]);np.testing.assert_array_equal(out.velocity_x_count24,[0.,7.5,20.])

    def test_invalid_types_missing_and_overflow(self):
        x=pd.DataFrame(dict(cvv_retry_count=[1.],is_new_merchant=[True],velocity_score=[2.],txn_count_last_24h=[3.]))
        for bad in [x.drop(columns='velocity_score'),x.assign(is_new_merchant='False'),x.assign(is_new_merchant=2),x.assign(velocity_score=np.nan),x.assign(velocity_score=np.inf),x.assign(velocity_score=1e308,txn_count_last_24h=1e308)]:
            with self.assertRaises((ValueError,TypeError,FloatingPointError)):add_interactions(bad)

    def test_locked_protocol_and_decision_boundaries(self):
        p=s.cv.read_json(s.PROTOCOL);self.assertEqual(p['outer_seeds'],[42,2026]);self.assertFalse(p['final_rounds_2249_used'])
        self.assertEqual(s.sha256(s.PROTOCOL),s.cv.read_json(s.OUT/'experiment_config.json')['protocol_sha256'])
        result={str(seed):dict(comparison=dict(delta_mean_cv_auc=.0005,folds_improved=2,fold_auc_differences=[.001,.0015,-.001])) for seed in [42,2026]}
        rows=[dict(cap_limited=False,early_stopping_triggered=True)]*6
        self.assertEqual(s.decide(result,rows,p)['selected'],'A1')
        result['42']['comparison']['delta_mean_cv_auc']=.000499
        self.assertEqual(s.decide(result,rows,p)['selected'],'A0')

    def test_actual_original_features_splits_oof_and_params(self):
        p=s.cv.read_json(s.PROTOCOL);raw=pd.read_csv(s.ROOT/'data/raw/train.csv');features=p['original_features'];self.assertEqual(len(features),24)
        out=add_interactions(raw[features]);self.assertEqual(len(out.columns),26);pd.testing.assert_frame_equal(out[features],raw[features]);self.assertTrue(np.isfinite(out[NEW_FEATURES]).all().all())
        completed=0
        for seed in [42,2026]:
            path=s.OUT/f'oof_interactions_seed{seed}.csv'
            if not path.exists():continue
            completed+=1;splits,base_rows,base=s.reference_s2(seed);rows=s.cv.read_json(s.OUT/f'fold_results_interactions_seed{seed}.json');oof=pd.read_csv(path)
            s.cv.validate_splits(splits,raw.is_fraud.to_numpy());s.cv.validate_oof(oof,raw.is_fraud.to_numpy(),splits,rows);np.testing.assert_array_equal(oof.id,raw.id)
            actual=s.comparison_metrics(base,oof,base_rows,rows);saved=s.cv.read_json(s.OUT/'experiment_summary.json')['seeds'][str(seed)]['comparison']
            self.assertAlmostEqual(actual['delta_mean_cv_auc'],saved['delta_mean_cv_auc'],places=12)
            for r in rows:
                self.assertEqual(r['parameters'],p['parameters']);self.assertEqual(r['inner_seed'],seed+r['fold'])
                for k in ['inner_schema','outer_schema']:self.assertEqual(r[k]['features'],features+NEW_FEATURES)
                curve=s.cv.read_json(r['learning_curve'])['inner_validation_auc'];self.assertAlmostEqual(max(curve),r['inner_best_auc'],places=10)
        if not completed:self.skipTest('Chưa có A1 hoàn tất')
        if s.cv.read_json(s.OUT/'run_state.json')['status']=='complete':self.assertEqual(completed,2)

    def test_old_models_submissions_preserved(self):s.preserve()


if __name__=='__main__':unittest.main(verbosity=2)
