import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.frequency_encoding import FrequencyEncoder,select_columns
from src.exact_value_audit import audit_exact_values,canonical_decimal
from src.frequency_training import prepare_phase,index_hash
from src.common import fit_schema, transform
from scripts import run_stage4b as s


class EncoderTests(unittest.TestCase):
    def test_loo_singleton_repeated_unseen_and_original(self):
        train=pd.DataFrame({'x':[2.,2.,3.,9.], 'category':pd.Categorical(['a','b','a','a'])})
        before=train.copy(deep=True);enc=FrequencyEncoder(['x']);tx=enc.fit_transform(train)
        vx=enc.transform(pd.DataFrame({'x':[2.,3.,7.], 'category':pd.Categorical(['a','a','b'])}))
        np.testing.assert_allclose(tx.x_loo_frequency,[1/3,1/3,0,0])
        np.testing.assert_allclose(vx.x_loo_frequency,[.5,.25,0])
        pd.testing.assert_frame_equal(train,before);pd.testing.assert_frame_equal(tx[train.columns],train)
        self.assertEqual(tx.x_loo_frequency.dtype,np.dtype('float64'))
        with self.assertRaises(ValueError):enc.transform(tx)

    def test_invalid_denominator_and_finite(self):
        for a in [[1.],[],[1.,np.nan],[1.,np.inf]]:
            with self.assertRaises(ValueError):FrequencyEncoder(['x']).fit_transform(pd.DataFrame({'x':a}))
        with self.assertRaises(ValueError):FrequencyEncoder(['is_fraud'])
        with self.assertRaises(ValueError):FrequencyEncoder(['id'])
        with self.assertRaises(ValueError):FrequencyEncoder(['x']).transform(pd.DataFrame({'x':[1.,2.]}))

    def test_no_target_dependency(self):
        frame=pd.DataFrame({'x':[1.,1.,2.],'is_fraud':[0,0,1]})
        a=FrequencyEncoder(['x']).fit_transform(frame).x_loo_frequency
        b=FrequencyEncoder(['x']).fit_transform(frame.assign(is_fraud=[1,1,0])).x_loo_frequency
        pd.testing.assert_series_equal(a,b)
        with self.assertRaises(ValueError):audit_exact_values(['is_fraud'],{},Path('.'))

    def test_phase_isolation_category_vocabulary_and_shift(self):
        frame=pd.DataFrame({'x':[1.,1.,2.,9.,9.],'category':pd.Categorical(['a','a','b','z','z'])})
        ti=np.array([0,1,2]);vi=np.array([3,4])
        tx,vx,schema,diag=prepare_phase(frame,ti,vi,['x'],'inner')
        np.testing.assert_allclose(tx.x_loo_frequency,[.5,.5,0]);np.testing.assert_array_equal(vx.x_loo_frequency,0.)
        self.assertEqual(schema['categories']['category'],['a','b']);self.assertTrue(vx.category.isna().all())
        changed=frame.copy();changed.loc[vi,'x']=1.
        tx2,_,_,_=prepare_phase(changed,ti,vi,['x'],'inner')
        pd.testing.assert_frame_equal(tx,tx2)
        self.assertEqual(diag[0]['unseen_validation_rows'],2);self.assertEqual(diag[0]['zero_training_rows'],1)
        self.assertEqual(diag[0]['encoder_fit_index_sha256'],index_hash(ti))
        with self.assertRaises(ValueError):prepare_phase(frame,ti,np.array([1]),['x'],'outer')

    def test_unsupervised_audit_reads_only_features_and_exact_tokens(self):
        rules=s.cv.read_json(s.RULES)
        calls=[]
        def fake_csv(path,**kwargs):
            calls.append(kwargs['usecols'])
            # CSV literal .10/.1 represent equal decimals, .10000000000000001 does not.
            values=['0.1','0.10','0.10000000000000001','0.2','0.3']
            return pd.DataFrame({'x':values if kwargs.get('dtype') is str else [.1,.1,.1,.2,.3]})
        with tempfile.TemporaryDirectory() as temp,patch('src.exact_value_audit.pd.read_csv',side_effect=fake_csv):
            table,selected=audit_exact_values(['x'],rules,Path(temp))
        self.assertTrue(all(c==['x'] for c in calls));self.assertEqual(selected,[])
        self.assertEqual(table.numeric_parser_collisions.iloc[0],1)
        self.assertEqual(canonical_decimal('1.00'),canonical_decimal('1.0'))
        self.assertNotEqual(canonical_decimal('0.1'),canonical_decimal('0.10000000000000001'))

    def test_deterministic_selection_and_criteria_boundaries(self):
        rules=s.cv.read_json(s.RULES)
        table=pd.DataFrame({'feature':['z','c','b','a','other'],'eligible':[True]*5,
                            'repeated_row_ratio':[1.,1.,1.,1.,.09],'n_unique':[10,20,20,30,999]})
        self.assertEqual(select_columns(table,rules),['a','b','c'])
        from scripts.run_stage4a2 import decide
        p=s.cv.read_json(s.PROTOCOL)
        result={str(seed):dict(comparison=dict(delta_mean_cv_auc=.0005,folds_improved=2,fold_auc_differences=[.001,.0015,-.001])) for seed in [42,2026]}
        rows=[dict(cap_limited=False,early_stopping_triggered=True)]*6
        self.assertEqual(decide(result,rows,p)['selected'],'A1')
        result['2026']['comparison']['folds_improved']=1
        self.assertEqual(decide(result,rows,p)['selected'],'A0')


class CompletedExperimentTests(unittest.TestCase):
    def test_protocol_source_and_pretraining_lock(self):
        from datetime import datetime
        p=s.cv.read_json(s.PROTOCOL);used=s.cv.read_json(s.OUT/'experiment_config.json')
        self.assertEqual(s.sha256(s.PROTOCOL),used['protocol_sha256'])
        for path,h in used['source_sha256'].items():self.assertEqual(s.sha256(s.ROOT/path),h)
        self.assertEqual(p['parameters'],s.parameters(s.cv.read_json(s.ROOT/'configs/stage4_protocol.json'),'S2'))
        self.assertFalse(p['final_rounds_2249_used']);self.assertEqual(p['outer_seeds'],[42,2026])
        selected=s.cv.read_json(s.OUT/'selected_columns.json')['columns']
        self.assertEqual(selected,p['selected_columns'])
        self.assertEqual(select_columns(pd.read_csv(s.OUT/'exact_value_audit.csv'),s.cv.read_json(s.RULES)),selected)
        self.assertEqual(s.sha256(s.OUT/'exact_value_audit.csv'),p['audit_sha256'])
        self.assertLess(datetime.fromisoformat(p['locked_at_utc']).timestamp(),(s.OUT/'folds/frequency_seed42_1.npy').stat().st_mtime)

    def test_actual_splits_oof_metrics_schema_and_fit_scope(self):
        from src.cv_analysis import comparison_metrics,summarize
        p=s.cv.read_json(s.PROTOCOL)
        train,_,_=s.load_data();frame=train[p['original_features']];before=frame.copy(deep=True)
        summary=s.cv.read_json(s.OUT/'experiment_summary.json')
        for seed in [42,2026]:
            splits,brows,base=s.reference_s2(seed)
            expected=s.cv.make_splits(train.is_fraud.to_numpy(),dict(s.cv.read_json(s.ROOT/'configs/cv.json'),seed=seed))
            for k in splits:np.testing.assert_array_equal(splits[k],expected[k])
            rows=s.cv.read_json(s.OUT/f'fold_results_frequency_seed{seed}.json');oof=pd.read_csv(s.OUT/f'oof_frequency_seed{seed}.csv')
            self.assertEqual(len(rows),3);self.assertEqual(len(oof),699960)
            s.cv.validate_oof(oof,train.is_fraud.to_numpy(),splits,rows);np.testing.assert_array_equal(oof.id,train.id)
            actual=comparison_metrics(base,oof,brows,rows);saved=summary['seeds'][str(seed)]
            self.assertAlmostEqual(actual['delta_mean_cv_auc'],saved['comparison']['delta_mean_cv_auc'],places=12)
            recomputed=summarize(rows,oof)
            for metric in ['mean_cv_auc','std_cv_auc','pooled_oof_auc','mean_ap','pooled_oof_ap','mean_train_validation_auc_gap']:
                self.assertAlmostEqual(recomputed[metric],saved['A1'][metric],places=12)
            for r in rows:
                fold=r['fold'];self.assertEqual(r['parameters'],p['parameters'])
                self.assertEqual(r['inner_seed'],seed+fold)
                for phase in ['inner','outer']:
                    ti,vi=[splits[f'{phase}_{which}_{fold}'] for which in ['train','valid']]
                    tx,vx,schema,diagnostics=prepare_phase(frame,ti,vi,p['selected_columns'],phase)
                    pd.testing.assert_frame_equal(tx[p['original_features']],transform(frame.iloc[ti],fit_schema(frame.iloc[ti])))
                    pd.testing.assert_frame_equal(vx[p['original_features']],transform(frame.iloc[vi],fit_schema(frame.iloc[ti])))
                    # Native categories vocabulary đúng subset; original values giữ nguyên trừ unseen -> NaN theo S2.
                    self.assertEqual(schema,r[f'{phase}_schema']);self.assertEqual(schema['features'],p['original_features']+p['new_features'])
                    for col in frame.select_dtypes(exclude=['category','str','object']).columns:
                        np.testing.assert_array_equal(tx[col],frame.iloc[ti][col])
                    actual_diag=[d for d in r['encoding_diagnostics'] if d['phase']==phase]
                    self.assertEqual(diagnostics,actual_diag)
                    self.assertTrue(np.isfinite(tx[p['new_features']]).all().all());self.assertTrue(np.isfinite(vx[p['new_features']]).all().all())
                    self.assertTrue(tx[p['new_features']].ge(0).all().all());self.assertTrue(vx[p['new_features']].le(1).all().all())
                curve=s.cv.read_json(r['learning_curve'])['inner_validation_auc']
                self.assertAlmostEqual(max(curve),r['inner_best_auc'],places=10)
                self.assertEqual(len(curve),r['evaluated_rounds']);self.assertEqual(r['outer_model']['tree_count'],r['best_iteration'])
        pd.testing.assert_frame_equal(frame,before)

    def test_old_stages_preserved(self):
        self.assertTrue(s.preserve()['unchanged'])


if __name__=='__main__':unittest.main(verbosity=2)
