"""Test nested selection, bounds, resume và OOF thật của Stage 3B."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts import run_hpo as h


class HPOTests(unittest.TestCase):
    def test_custom_output_does_not_touch_old_stages(self):
        with self.assertRaises(ValueError):h.prepare_output(h.ROOT/'results/evaluations/stage2/new_run')
        with tempfile.TemporaryDirectory() as folder:
            path=h.prepare_output(Path(folder)/'new_run')
            self.assertTrue((path/'prior_stages_snapshot.json').exists())

    def test_candidates_bounds_fixed_parameters_and_determinism(self):
        base=h.load_config()['model']
        for fold in [1,2,3]:
            params=h.candidates(base,12,fold)
            self.assertEqual(params,h.candidates(base,12,fold))
            self.assertEqual(len({str(p) for p in params}),12)
            for p in params:
                self.assertTrue(15<=p['num_leaves']<=63)
                self.assertIn(p['max_depth'],h.SPACE['max_depth'])
                if p['max_depth']>0:self.assertLessEqual(p['num_leaves'],2**p['max_depth'])
                for k,(lo,hi) in [(k,v) for k,v in h.SPACE.items() if k!='max_depth']:
                    self.assertTrue(lo<=p[k]<=hi)
                for k,v in base.items():
                    if k not in h.SPACE:self.assertEqual(p[k],v)

    def test_selection_uses_inner_only_and_deterministic_ties(self):
        rows=[dict(status='complete',trial_id=0,inner_auc=.8,outer_auc=.99),dict(status='complete',trial_id=1,inner_auc=.9,outer_auc=.1),dict(status='complete',trial_id=2,inner_auc=.9,outer_auc=1.)]
        self.assertEqual(h.choose_trial(rows)['trial_id'],1)
        rows[0]['outer_auc']=1.;rows[1]['outer_auc']=0.
        self.assertEqual(h.choose_trial(rows)['trial_id'],1)

    def test_search_resume_never_refits_completed_trial(self):
        base=h.load_config()['model'];params=h.candidates(base,3,1)
        frame=pd.DataFrame({'x':np.arange(20)})
        with tempfile.TemporaryDirectory() as folder,patch.object(h,'OUT',Path(folder)),patch.object(h.cv,'select_iterations',return_value=(10,.01,.8)) as fit:
            args=(frame.iloc[:10],np.tile([0,1],5),frame.iloc[10:],np.tile([0,1],5),params,42,1,dict(minimum_phase_available_mib=0,early_stopping_rounds=100))
            a,_=h.search_inner(*args);b,_=h.search_inner(*args)
            self.assertEqual(fit.call_count,3)
            self.assertEqual(a,b)
            self.assertEqual(len(list((Path(folder)/'trials').glob('*.json'))),3)

    def test_fold_boundaries_selection_and_refit(self):
        frame=pd.DataFrame({'row_marker':np.arange(300)})
        y=np.tile([0,1],150)
        cfg=dict(n_splits=3,seed=42,inner_validation_fraction=.2,minimum_phase_available_mib=0,early_stopping_rounds=100)
        splits=h.cv.make_splits(y,cfg);it,iv,ot,ov=[splits[f'{k}_1'] for k in ['inner_train','inner_valid','outer_train','outer_valid']]
        params=h.candidates(h.load_config()['model'],2,1)
        def select(kind,tx,ty,ex,ey,p,patience):
            np.testing.assert_array_equal(tx.index,it);np.testing.assert_array_equal(ex.index,iv)
            np.testing.assert_array_equal(ty,y[it]);np.testing.assert_array_equal(ey,y[iv])
            self.assertFalse(np.intersect1d(tx.index,ov).size)
            return (17,.01,.8 if p==params[0] else .9)
        def refit(kind,tx,ty,vx,p,trees):
            np.testing.assert_array_equal(tx.index,ot);np.testing.assert_array_equal(vx.index,ov);np.testing.assert_array_equal(ty,y[ot])
            self.assertEqual(p,params[1]);self.assertEqual(trees,17)
            return np.linspace(.01,.99,len(ov)),.01,.9
        with tempfile.TemporaryDirectory() as folder,patch.object(h,'OUT',Path(folder)),patch.object(h.cv,'select_iterations',side_effect=select),patch.object(h.cv,'refit_predict',side_effect=refit) as fit:
            r,_=h.fold_run(frame,y,splits,42,1,params,cfg)
            self.assertEqual(fit.call_count,1);self.assertEqual(r['selected_trial'],1)

    def test_completed_oof_and_selected_parameters(self):
        truth=pd.read_csv(h.ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);seen=0
        budget=h.cv.read_json(h.OUT/'hpo_config.json')['trials_per_fold']
        features=h.cv.read_json(h.OUT/'preflight.json')['features']
        for seed in [42,2026]:
            path=h.OUT/f'fold_results_seed{seed}.json'
            if not path.exists():continue
            seen+=1;splits,_,_=h.reference(seed);rows=h.cv.read_json(path);oof=pd.read_csv(h.OUT/f'oof_lightgbm_hpo_seed{seed}.csv')
            h.cv.validate_splits(splits,truth.is_fraud.to_numpy());h.cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,rows)
            np.testing.assert_array_equal(oof.id,truth.id)
            for r in rows:
                trial=h.cv.read_json(h.OUT/'trials'/f'seed{seed}_fold{r["fold"]}_trial{r["selected_trial"]:02d}.json')
                self.assertEqual(r['parameters'],trial['parameters']);self.assertEqual(r['best_iteration'],trial['best_iteration'])
                self.assertEqual(r['inner_schema']['features'],features);self.assertEqual(r['outer_schema']['features'],features)
                trial_rows=[h.cv.read_json(p) for p in sorted((h.OUT/'trials').glob(f'seed{seed}_fold{r["fold"]}_trial*.json'))]
                self.assertEqual(len(trial_rows),budget)
                self.assertEqual({t['trial_id'] for t in trial_rows},set(range(budget)))
                self.assertEqual(h.choose_trial(trial_rows)['trial_id'],r['selected_trial'])
                expected=h.candidates(h.load_config()['model'],budget,r['fold'])
                for t in trial_rows:self.assertEqual(t['parameters'],expected[t['trial_id']])
            summary=h.cv.read_json(h.OUT/'experiment_summary.json')['seeds'][str(seed)]['tuned']
            actual=h.summarize(rows,oof)
            for metric in ['mean_cv_auc','std_cv_auc','pooled_oof_auc','mean_ap']:
                self.assertAlmostEqual(summary[metric],actual[metric],places=12)
        if not seen:self.skipTest('Chưa có seed HPO hoàn tất')

    def test_previous_stages_preserved(self):h.preserve()


if __name__=='__main__':unittest.main(verbosity=2)
