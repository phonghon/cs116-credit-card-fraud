"""CPU-only correctness tests; tiny unit fits riêng, không main estimator fits."""
import json,tempfile,time,threading,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.pipeline import Pipeline
from src.classical_ml_preprocessing import preprocessor,preprocessing_metadata
from scripts import run_classical_ml_benchmark as s


def fixture(missing=False):
    frame=pd.DataFrame(dict(a=[1.,2.,3.,4.,5.,6.,7.,8.],b=[0.,1.,0.,1.,0.,1.,0.,1.],category=['a','b']*4,flag=[False,True]*4))
    if missing:frame.loc[0,'a']=np.nan
    schema=dict(numeric=['a','b'],categorical=['category'],boolean=['flag'],numeric_missing=missing,categorical_missing=False,boolean_missing=False)
    return frame,np.array([0,0,0,0,1,1,1,1]),schema


class PreprocessingTests(unittest.TestCase):
    def test_train_only_scaler_and_unknown_categories(self):
        x,y,schema=fixture();prep=preprocessor('logreg',schema);tx=prep.fit_transform(x)
        old=preprocessing_metadata(prep);validation=x.iloc[:2].copy();validation['a']=999.;validation['category']='unseen'
        vx=prep.transform(validation);self.assertTrue(sparse.issparse(tx));self.assertTrue(sparse.issparse(vx))
        self.assertEqual(preprocessing_metadata(prep),old)
        np.testing.assert_allclose(old['scaler_mean'],x[['a','b']].mean())
        self.assertEqual(old['categories'],[['a','b']]);self.assertTrue((vx.toarray()[:,2:4]==0).all())

    def test_imputation_statistics_training_only(self):
        x,y,schema=fixture(True);prep=preprocessor('logreg',schema);prep.fit(x)
        self.assertEqual(preprocessing_metadata(prep)['numeric_imputer_statistics'][0],5.)
        vx=x.iloc[:2].copy();vx['a']=[np.nan,10000.];self.assertTrue(np.isfinite(prep.transform(vx).data).all())
        self.assertEqual(preprocessing_metadata(prep)['numeric_imputer_statistics'][0],5.)

    def test_tree_original_scales_and_xgb_explicit_zero(self):
        x,y,schema=fixture();tree=preprocessor('decision_tree',schema);a=tree.fit_transform(x)
        np.testing.assert_array_equal(a.toarray()[:,0],x.a)
        self.assertNotIn('scaler_mean',preprocessing_metadata(tree))
        xgb=preprocessor('xgboost',schema);b=xgb.fit_transform(x)
        self.assertIsInstance(b,np.ndarray);self.assertEqual(b.dtype,np.float32)
        np.testing.assert_array_equal(b[:,1],x.b);self.assertFalse(np.isnan(b).any())

    def test_pipeline_probabilities_and_matrix_memory(self):
        x,y,schema=fixture();pipeline=Pipeline([('preprocess',preprocessor('logreg',schema)),('model',s.factory('logreg'))])
        pipeline.fit(x,y);p=pipeline.predict_proba(x)[:,1]
        self.assertTrue(np.isfinite(p).all());self.assertTrue(((p>=0)&(p<=1)).all())
        prep=pipeline.named_steps['preprocess'];matrix=prep.transform(x);meta=preprocessing_metadata(prep)
        self.assertEqual(meta['training_rows'],len(x));self.assertEqual(meta['training_matrix_bytes'],matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes)
        self.assertEqual(len(meta['encoded_feature_names']),matrix.shape[1])

    def test_dummy_actual_prior_auc_and_ap(self):
        x,y,_=fixture();model=s.factory('dummy');model.fit(x,y);p=model.predict_proba(x)[:,1]
        np.testing.assert_array_equal(p,np.full(len(x),y.mean()))
        self.assertEqual(s.metric(y,p)['roc_auc'],.5);self.assertEqual(s.metric(y,p)['average_precision'],y.mean())

    def test_exact_fixed_configs_and_no_supervised_preprocessing(self):
        for name in ['dummy','logreg','decision_tree','random_forest']:
            model=s.factory(name)
            for key,value in s.CONFIGS[name].items():self.assertEqual(model.get_params()[key],value)
        self.assertEqual(s.CONFIGS['random_forest']['n_jobs'],2)
        self.assertEqual(s.CONFIGS['xgboost']['device'],'cpu')
        self.assertEqual(s.CONFIGS['xgboost']['n_estimators'],1500)
        x,y,schema=fixture();a=preprocessor('logreg',schema);b=preprocessor('logreg',schema)
        np.testing.assert_array_equal(a.fit_transform(x,y).toarray(),b.fit_transform(x,1-y).toarray())

    def test_xgb_indexing_and_cap_convergence(self):
        model=types.SimpleNamespace(best_iteration=19,evals_result=lambda:{'validation_0':{'auc':[.6]*120}})
        r=s.xgb_selection(model);self.assertEqual(r['selected_rounds'],20);self.assertEqual(r['status'],'early_stopped')
        model.best_iteration=1499;model.evals_result=lambda:{'validation_0':{'auc':[.6]*1500}}
        self.assertEqual(s.xgb_selection(model)['status'],'cap_hit_inconclusive')
        self.assertEqual(s.xgb_selection(model)['selected_rounds'],1500)

    def test_start_and_runtime_guard_boundaries(self):
        base=dict(available_ram_bytes=3*1024**3,rss_bytes=3*1024**3)
        self.assertIsNone(s.memory_reason(base,start=True))
        self.assertIsNotNone(s.memory_reason(dict(base,available_ram_bytes=3*1024**3-1),start=True))
        self.assertIsNone(s.memory_reason(dict(base,available_ram_bytes=2*1024**3)))
        self.assertIsNotNone(s.memory_reason(dict(base,available_ram_bytes=2*1024**3-1)))
        self.assertIsNotNone(s.memory_reason(dict(base,rss_bytes=3*1024**3+1)))

    def test_atomic_checkpoint_failure_preserves_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.joblib';s.atomic_model(path,{'complete':1})
            with patch.object(s.os,'replace',side_effect=PermissionError('locked')):
                with self.assertRaises(PermissionError):s.atomic_model(path,{'complete':2})
            self.assertEqual(s.joblib.load(path)['complete'],1);self.assertFalse(list(Path(tmp).glob('*.tmp')))

    def test_worker_watchdog_fails_closed_on_dead_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);job=dict(parent_pid=99999999,parent_create_time=0,worker_started_unix=time.time(),remaining_seconds=60)
            with patch.object(s.os,'_exit',side_effect=SystemExit):
                with self.assertRaises(SystemExit):s.worker_watchdog(job,folder,threading.Event())
            failure=s.read(folder/'worker_failure.json');self.assertEqual(failure['status'],'runtime_blocked')


if __name__=='__main__':unittest.main()
