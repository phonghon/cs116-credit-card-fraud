"""E27 zero-fit synthetic contracts and actual persisted artifact checks."""
import ast,inspect,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from src.final_submission import *

class UnitTests(unittest.TestCase):
    def test_01_E25_finalist(self):
        p=read(E25/'locked_finalist_recipe.json');self.assertEqual(p['finalist'],'R21-01');self.assertEqual(p['weights'],dict(GB=.75,B3=.25));self.assertEqual(p['epsilon'],1e-6)
    def test_02_E25_hash(self):self.assertEqual(sha256(ROOT/'configs/experiment25_final_ensemble_protocol.json'),E25_SHA)
    def test_03_E26_lock(self):
        self.assertEqual(sha256(ROOT/'configs/experiment26_locked_confirmation_protocol.json'),E26_SHA);self.assertEqual(read(E26/'run_state.json')['status'],'confirmation_completed')
    def test_04_recipe_hash(self):self.assertEqual(read(CONFIG)['recipe_sha256'],RECIPE_SHA)
    def test_05_probability_representation(self):self.assertEqual(read(CONFIG)['submission_representation'],'probability from frozen production_blend')
    def test_06_frozen_rounds(self):self.assertEqual(read(CONFIG)['members']['GB']['selected_rounds'],279);self.assertEqual(read(CONFIG)['members']['B3']['selected_rounds'],1110)
    def test_07_exact_historical_math(self):
        a=np.array([0.,.01,.4,1.]);b=np.array([1.,.8,.2,0.]);np.testing.assert_array_equal(production_blend(a,b),expit(.75*historical_logit(a)+.25*historical_logit(b)))
    def test_08_scipy_math(self):
        a=np.linspace(0,1,1001);b=np.linspace(.9,.01,1001);expected=expit(.75*logit(np.clip(a,1e-6,1-1e-6))+.25*logit(np.clip(b,1e-6,1-1e-6)));np.testing.assert_allclose(production_blend(a,b),expected,rtol=0,atol=1e-12)
    def test_09_not_probability_blend(self):self.assertGreater(np.max(np.abs(production_blend([.01],[.8])-(.75*.01+.25*.8))),.01)
    def test_10_bad_probabilities(self):
        for bad in [np.nan,np.inf,-.1,1.1]:
            with self.assertRaises(ValueError):production_blend([bad],[.2])
    def test_11_shapes(self):
        with self.assertRaises(ValueError):production_blend([.1,.2],[.3])
    def test_12_chunk_blend(self):
        a=np.linspace(0,1,123);b=a[::-1];whole=production_blend(a,b);np.testing.assert_array_equal(whole,np.concatenate([production_blend(a[i:i+7],b[i:i+7]) for i in range(0,123,7)]))
    def test_13_GLM_added_once(self):
        z=np.array([-2.,1.]);c=np.array([.4,.8]);self.assertGreater(np.max(np.abs(expit(z+c)-expit(c))),.1);self.assertGreater(np.max(np.abs(expit(z+c)-expit(2*z+c))),.01)
    def test_14_no_fitting(self):
        with inference_only():
            for fn,args in [(LogisticRegression().fit,([[0],[1]],[0,1])),(StandardScaler().fit,([[0],[1]],)),(OneHotEncoder().fit,([['a'],['b']],)),(lgb.LGBMClassifier().fit,([[0],[1]],[0,1])),(lgb.train,({},None)),(lgb.Booster.update,(None,))]:
                with self.assertRaises(RuntimeError):fn(*args)
    def test_15_no_fit_source_calls(self):
        for name in NEW_SOURCES[:3]:
            for node in ast.walk(ast.parse((ROOT/name).read_text(encoding='utf8'))):
                if isinstance(node,ast.Call):self.assertNotIn(ast.unparse(node.func).split('.')[-1],['fit','fit_glm','train','partial_fit','fit_transform','competition_submit','submit','urlopen','run_experiment28'])
    def test_16_no_memory_gate(self):
        p=read(CONFIG)['resources'];self.assertIsNone(p['minimum_Available_RAM']);self.assertIsNone(p['maximum_RSS']);self.assertIsNone(p['wall_time_limit']);self.assertEqual(p['threads'],2)
    def test_17_raw_feature_order(self):self.assertEqual(len(ORIGINAL),24);self.assertEqual(len(FEATURES),42);self.assertEqual(read(CONFIG)['tree_features'],FEATURES)
    def test_18_unordered_raw_rejected(self):
        raw=pd.read_csv(ROOT/'data/raw/test.csv',nrows=10)[ORIGINAL[::-1]]
        with self.assertRaises(ValueError):validate_frame(raw)
    def test_19_no_test_target(self):self.assertNotIn('is_fraud',pd.read_csv(ROOT/'data/raw/test.csv',nrows=0).columns)
    def test_20_exact_parity(self):self.assertTrue(difference([.1,.2],[.1,.2],[1,2],[1,2])['exact_equal'])
    def test_21_ID_mismatch_rejected(self):
        with self.assertRaises(ValueError):difference([.1,.2],[.1,.2],[1,2],[2,1])
    def test_22_small_mismatch_not_silently_accepted(self):
        with self.assertRaises(ValueError):difference([.1],[np.nextafter(.1,.2)],[1],[1],0)
    def test_23_nonfinite_parity_rejected(self):
        with self.assertRaises(ValueError):difference([np.nan],[.2],[1],[1])
    def test_24_submission_schema(self):self.assertTrue(validate_submission(pd.DataFrame(dict(id=[1,2],is_fraud=[.1,.2])),np.array([1,2]))['passed'])
    def test_25_wrong_column_order(self):
        with self.assertRaises(ValueError):validate_submission(pd.DataFrame(dict(is_fraud=[.1,.2],id=[1,2])),np.array([1,2]))
    def test_26_duplicate_IDs(self):
        with self.assertRaises(ValueError):validate_submission(pd.DataFrame(dict(id=[1,1],is_fraud=[.1,.2])),np.array([1,2]))
    def test_27_missing_IDs(self):
        with self.assertRaises(ValueError):validate_submission(pd.DataFrame(dict(id=[1],is_fraud=[.1])),np.array([1,2]))
    def test_28_CSV_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'x.csv';values=np.array([1e-12,.12345678901234567,.9999999999999]);csv_save(path,pd.DataFrame(dict(id=[1,2,3],is_fraud=values)));np.testing.assert_array_equal(pd.read_csv(path,float_precision='round_trip').is_fraud,values)
    def toy_chunk(self,folder):
        ids=np.array([1,2]);z=np.array([-2.,1.]);c=np.array([.2,.4]);atomic_npz(folder/'predictions.npz',dict(id=ids,glm_margin=z,correction_margin=c,final_margin=z+c,prediction=expit(z+c)));key=dict(protocol='a');save(folder/'complete.json',dict(identity=key,npz_sha256=sha256(folder/'predictions.npz')));return key,ids
    def test_29_chunk_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp);key,ids=self.toy_chunk(f);validate_chunk(f,key,ids);(f/'predictions.npz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):validate_chunk(f,key,ids)
    def test_30_protocol_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp);key,ids=self.toy_chunk(f)
            with self.assertRaises(ValueError):validate_chunk(f,dict(protocol='b'),ids)
    def test_31_chunk_ID_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp);key,ids=self.toy_chunk(f)
            with self.assertRaises(AssertionError):validate_chunk(f,key,ids[::-1])
    def test_32_report_only_source(self):
        tree=ast.parse((ROOT/NEW_SOURCES[1]).read_text(encoding='utf8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):self.assertNotIn(ast.unparse(node.func).split('.')[-1],['fit','predict','member_inference','assemble','run','submit'])
    def test_33_frozen_before_inference(self):self.assertEqual(sha256(CONFIG),read(OUT/'protocol_manifest.json')['sha256'])
    def test_34_wrong_blend_weights(self):
        from src import r21_frozen_inference as module
        with patch.dict(module.RECIPES,{'R21-01':{'GB':.5,'B3':.5}}):
            with self.assertRaises(ValueError):production_blend([.1],[.2])

class RealArtifactTests(unittest.TestCase):
    def test_real_01_frozen_integrity(self):self.assertEqual(verify()['finalist'],'R21-01')
    def test_real_02_bundle_scope(self):
        for label,b in read(OUT/'model_bundle_integrity.json')['bundles'].items():self.assertEqual(b['train_rows'],699960);self.assertEqual(b['estimator_fits'],0);self.assertTrue(b['persisted']['eligible'])
    def test_real_03_schema(self):
        s=read(OUT/'test_schema_validation.json');self.assertEqual(s['test_rows'],299984);self.assertEqual(s['sample_columns'],['id','is_fraud']);self.assertFalse(s['target_in_test']);self.assertTrue(s['ID_order_equals_template'])
    def test_real_04_components_and_chunk_parity(self):
        for model in ['GB','B3']:
            parity=read(OUT/'members'/model/'parity.json');self.assertEqual(parity['fresh_inference_rows'],299984)
            for r in parity['checks'].values():self.assertTrue(r['passed']);self.assertEqual(r['maximum_absolute_difference'],0)
    def test_real_05_checkpoint_hashes(self):
        for label in ['GB','B3']:checked(read(OUT/'members'/label/'complete.json')['files'])
    def test_real_06_full_row_reconstruction(self):
        for model in ['GB','B3']:
            folder=OUT/'members'/model;z=np.load(folder/'glm_margin.npy');c=np.load(folder/'correction_margin.npy');np.testing.assert_array_equal(z+c,np.load(folder/'final_margin.npy'));np.testing.assert_array_equal(expit(z+c),np.load(folder/'prediction.npy'))
    def test_real_07_exact_frozen_blend(self):np.testing.assert_array_equal(production_blend(np.load(OUT/'gb_probability.npy'),np.load(OUT/'b3_probability.npy')),np.load(OUT/'r21_probability.npy'))
    def test_real_08_historical_submission(self):self.assertEqual(read(OUT/'inference_parity.json')['historical_submission_probability']['maximum_absolute_difference'],0)
    def test_real_09_CSV_reload(self):
        frame=pd.read_csv(SUBMISSION,float_precision='round_trip');ids=pd.read_csv(ROOT/'data/raw/test.csv',usecols=['id']).id.to_numpy();validate_submission(frame,ids);np.testing.assert_array_equal(frame.is_fraud,np.load(OUT/'r21_probability.npy'))
    def test_real_10_checksum(self):self.assertEqual(sha256(SUBMISSION),(OUT/'submission_sha256.txt').read_text().strip())
    def test_real_11_historical_CSV_values(self):
        a=pd.read_csv(SUBMISSION,float_precision='round_trip');b=pd.read_csv(HISTORICAL,float_precision='round_trip');np.testing.assert_array_equal(a.to_numpy(),b.to_numpy())
    def test_real_12_zero_fit_and_no_upload(self):
        p=read(OUT/'submission_validation.json');self.assertFalse(p['Kaggle_uploaded']);self.assertIsNone(p['Kaggle_accepted']);self.assertIsNone(p['Public_score_for_this_file'])
