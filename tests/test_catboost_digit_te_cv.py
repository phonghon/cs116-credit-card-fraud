"""Experiment12: selection, schema, paired blend và API evidence tests; no extra fits."""
import unittest
import inspect
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from src.common import ROOT
from src.catboost_digit_te import OUT, CATS, native_frame, select_inner, blend, practical_gate, bootstrap_seed, weighted_rank_auc


class CoreTests(unittest.TestCase):
    def row(self,depth,auc,best=11,converged=True):
        return dict(depth=depth,best_auc=auc,best_iteration_index=best,converged=converged)

    def test_depth_selection_tie_and_inner_only(self):
        for difference,expected in [(0,2),(.000009,2),(.000011,4),(-.1,2)]:
            selection=select_inner([self.row(2,.8),self.row(4,.8+difference)])
            self.assertEqual(selection['depth'],expected)
        self.assertEqual(list(inspect.signature(select_inner).parameters),['rows'])

    def test_best_index_plus_one_not_tree_count(self):
        chosen=select_inner([self.row(2,.9,0),self.row(4,.8,60)])
        self.assertEqual(chosen['rounds'],1)
        chosen=select_inner([self.row(2,.9,5998),self.row(4,.8,70)])
        self.assertEqual(chosen['rounds'],5999)

    def test_cap_hit_or_missing_depth_rejected(self):
        with self.assertRaises(RuntimeError):select_inner([self.row(2,.9,converged=False),self.row(4,.8)])
        with self.assertRaises(ValueError):select_inner([self.row(2,.9)])

    def test_exact_fixed_blend(self):
        np.testing.assert_array_equal(blend([0.,.4,1.],[1.,.8,0.]),[.5,.6000000000000001,.5])
        for a,b in [([0],[0,1]),([np.nan],[.2]),([1.1],[.2])]:
            with self.assertRaises(ValueError):blend(a,b)

    def test_practical_gate_requires_both_seeds_and_all_conditions(self):
        good=dict(mean_delta_auc=.0005,positive_folds=2,worst_delta_auc=-.001)
        self.assertTrue(practical_gate({'42':good,'2026':good})['passed'])
        self.assertFalse(practical_gate({'42':good})['evaluated'])
        self.assertFalse(practical_gate({'42':good,'2026':dict(good,mean_delta_auc=.000499)})['passed'])
        self.assertFalse(practical_gate({'42':good,'2026':good},valid=False)['passed'])

    def test_native_categories_are_strings_te_numeric_order_unchanged(self):
        schema=json.loads((OUT/'feature_schema.json').read_text(encoding='utf-8'))
        features=schema['features'];frame=pd.DataFrame({c:np.array([.1,.2],dtype='float64') for c in features})
        for c in CATS:frame[c]=pd.Categorical(['alpha','beta'])
        native=native_frame(frame,features)
        self.assertEqual(native.columns.tolist(),features)
        self.assertEqual(Pool(native,cat_features=CATS,thread_count=2).get_cat_feature_indices(),[features.index(c) for c in CATS])
        for c in CATS:self.assertTrue(native[c].map(lambda v:isinstance(v,str)).all())
        with self.assertRaises(ValueError):native_frame(frame[features[::-1]],features)

    def test_actual_api_smoke_reload_and_label_perturbation_evidence(self):
        info=json.loads((OUT/'api_compatibility.json').read_text(encoding='utf-8'))
        self.assertTrue(info['passed']);self.assertEqual(info['catboost_version'],'1.2.10')
        self.assertEqual(info['reload_max_abs_difference'],0)
        self.assertTrue(info['outer_label_perturbation_fixed_rounds_passed'])
        self.assertTrue(info['best_index_plus_one_verified'])
        self.assertLess(info['early_stopping_evaluated_iterations'],300)

    def test_paired_bootstrap_zero_identical_models_and_resume(self):
        oof=pd.DataFrame(dict(fold=np.repeat([1,2,3],4),y_true=[0,1,0,1]*3,a1=[.1,.7,.4,.9]*3))
        oof['catboost']=oof.a1;oof['blend']=oof.a1
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            path=Path(folder)/'bootstrap.json'
            first=bootstrap_seed(oof,path,replicates=10)
            second=bootstrap_seed(oof,path,replicates=10)
            self.assertEqual(first,second)
            self.assertEqual(first['primary_ci95'],[0.,0.])

    def test_weighted_bootstrap_auc_matches_sklearn_with_ties(self):
        from sklearn.metrics import roc_auc_score
        y=np.array([0,1,0,1,0,1]);p=np.array([.1,.3,.3,.8,.8,.9]);w=np.array([2,1,0,3,2,1])
        _,code=np.unique(p,return_inverse=True);positive=np.flatnonzero(y==1);negative=np.flatnonzero(y==0)
        actual=weighted_rank_auc(code,positive,negative,w[positive],w[negative],int(code.max())+1)
        self.assertAlmostEqual(actual,roc_auc_score(y,p,sample_weight=w),places=14)


class CompletedTests(unittest.TestCase):
    def test_completed_oof_and_checkpoints(self):
        from src.catboost_digit_te_reporting import validate
        result=validate()
        self.assertTrue(result['valid']);self.assertEqual(result['folds'],6)


if __name__=='__main__':unittest.main(verbosity=2)
