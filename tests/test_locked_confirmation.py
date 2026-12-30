"""E26 protocol, init-score, resume and actual-artifact acceptance tests."""
import inspect,tempfile,unittest,ast
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logit,expit
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import StratifiedKFold,train_test_split
from src.locked_confirmation import *

class ConfirmationTests(unittest.TestCase):
    def test_01_finalist(self):self.assertEqual(read(E25/'locked_finalist_recipe.json')['finalist'],'R21-01')
    def test_02_E25_hash(self):self.assertEqual(sha256(ROOT/'configs/experiment25_final_ensemble_protocol.json'),E25_SHA)
    def test_03_train_hash(self):self.assertEqual(sha256(ROOT/'data/raw/train.csv'),TRAIN_SHA)
    def test_04_exact_original_splits(self):
        y=np.tile([0,0,0,0,1],60);s=make_splits(y,SPLIT_CONFIG)
        for fold,(t,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=3407).split(np.zeros(len(y)),y),1):
            i,j=train_test_split(t,test_size=.2,stratify=y[t],random_state=3407+fold)
            for role,idx in [('outer_train',t),('outer_valid',v),('inner_train',i),('inner_valid',j)]:np.testing.assert_array_equal(s[f'{role}_{fold}'],idx)
    def test_05_overlap_rejected(self):
        y=np.tile([0,1],150);s=make_splits(y,SPLIT_CONFIG);s['inner_valid_1']=s['inner_train_1'][:60]
        with self.assertRaises(ValueError):validate_splits(s,y)
    def test_06_coverage(self):
        y=np.tile([0,1],150);s=make_splits(y,SPLIT_CONFIG);self.assertTrue((validate_splits(s,y)==1).all())
    def test_07_stratified(self):
        y=np.tile([0,0,0,0,1],60);s=make_splits(y,SPLIT_CONFIG)
        for a in s.values():self.assertLess(abs(y[a].mean()-y.mean()),.02)
    def test_08_model_configs(self):
        p=read(CONFIG);self.assertEqual(p['GB']['GLM'],ARMS['G5']);self.assertEqual(p['B3']['GLM'],GLM_CONFIGS['B2']);self.assertEqual(p['booster_parameters']['random_state'],42);self.assertEqual(p['booster_parameters']['n_jobs'],2)
    def test_09_no_V_labels_in_training_API(self):
        for fn in [prepare,crossfit,glm_fit,tree_fit]:self.assertNotIn('outer_y',inspect.signature(fn).parameters)
        text=inspect.getsource(populations);self.assertIn("if phase=='inner' else None",text)
    def test_10_G5_registry(self):self.assertEqual(len(NAMES),60);self.assertEqual(ARMS['G5']['smoothing'],50);self.assertTrue(ARMS['G5']['joint'])
    def test_11_features(self):self.assertEqual(len(FEATURES),42);self.assertEqual(FEATURES,read(ROOT/'configs/experiment10_digit_te_protocol.json')['original_features']+read(ROOT/'configs/experiment10_digit_te_protocol.json')['new_features'])
    def test_12_B3(self):self.assertEqual(GLM_CONFIGS['B2']['max_iter'],1000);self.assertEqual(GLM_CONFIGS['B2']['C'],.3)
    def test_13_convergence_policy(self):self.assertIn('GLM nonconvergence',read(CONFIG)['failure_conditions'])
    def test_14_init_score_synthetic(self):
        from tests.test_glm_initialized_lightgbm import init_score_probe
        self.assertTrue(init_score_probe()['passed'])
    def test_15_eval_init_score(self):self.assertIn('eval_init_score=[zb]',inspect.getsource(tree_fit))
    def test_16_no_outer_eval(self):self.assertIn('if inner:kwargs.update',inspect.getsource(tree_fit))
    def test_17_clipped_logit(self):
        a=np.array([0.,.001,.2,1.]);b=np.array([1.,.7,.01,0.]);np.testing.assert_array_equal(score(a,b),.75*logit(np.clip(a,1e-6,1-1e-6))+.25*logit(np.clip(b,1e-6,1-1e-6)))
    def test_18_not_probability_blend(self):self.assertGreater(abs(expit(score([.01],[.8]))[0]-(.75*.01+.25*.8)),.01)
    def test_19_invalid_scores(self):
        for a,b in [([np.nan],[.2]),([2.],[.3]),([.1,.2],[.3])]:
            with self.assertRaises(ValueError):score(a,b)
    def test_20_metrics(self):
        y=[0,1,0,1];s=[.1,.2,.3,.4];m=metrics(y,s);self.assertEqual(m['roc_auc'],roc_auc_score(y,s));self.assertEqual(m['average_precision'],average_precision_score(y,s))
    def test_21_pooled_separate(self):self.assertIn('pooled_OOF_AUC',inspect.getsource(evaluate));self.assertIn('a.mean()',inspect.getsource(evaluate))
    def test_22_checkpoint_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp);atomic_array(f/'v.npy',np.arange(10));identity=dict(protocol='a');atomic_json(f/'complete.json',dict(identity=identity,files={'v.npy':sha256(f/'v.npy')}));check_stage(f,identity);atomic_array(f/'v.npy',np.arange(11))
            with self.assertRaises(ValueError):check_stage(f,identity)
    def test_23_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp);atomic_json(f/'complete.json',dict(identity=dict(protocol='a'),files={}))
            with self.assertRaises(ValueError):check_stage(f,dict(protocol='b'))
    def test_24_no_weight_search(self):self.assertEqual(read(CONFIG)['weights'],dict(GB=.75,B3=.25));self.assertNotIn('optuna',inspect.getsource(run_training))
    def test_25_model_allowlist(self):self.assertIn("[('GB',wide),('B3',cache)]",inspect.getsource(run_training))
    def test_26_no_network_submission(self):
        for path in [ROOT/n for n in SOURCES[:3]]:
            tree=ast.parse(path.read_text(encoding='utf8'))
            for node in ast.walk(tree):
                if isinstance(node,ast.Call):self.assertNotIn(ast.unparse(node.func).split('.')[-1],['submit','competition_submit','run_experiment27','requests','urlopen'])
    def test_27_report_only(self):
        text=(ROOT/'src/locked_confirmation_reporting.py').read_text(encoding='utf8');tree=ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):self.assertNotIn(ast.unparse(node.func).split('.')[-1],['fit','fit_glm','run_training','run'])
    def test_28_no_RAM_guard(self):
        r=read(CONFIG)['resources'];self.assertIsNone(r['minimum_available_ram']);self.assertIsNone(r['RSS_limit']);self.assertIsNone(r['wall_limit']);self.assertEqual(r['threads'],2)
    def test_29_no_cross_seed(self):
        f=pd.DataFrame(dict(id=[1,2],fold=[1,2],seed=[42,3407],prediction=[.1,.2]))
        with self.assertRaises(ValueError):validate_oof(f,np.array([1,2]),np.array([1,2]))
    def test_30_duplicate_missing_nonfinite(self):
        for ids,preds in [([1,1],[.1,.2]),([1],[.1]),([1,2],[np.nan,.2])]:
            f=pd.DataFrame(dict(id=ids,fold=np.arange(len(ids))+1,seed=3407,prediction=preds))
            with self.assertRaises(ValueError):validate_oof(f,np.array([1,2]),np.array([1,2]))
    def test_31_verified_resume_skips(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            fake=Path(tmp);folder=fake/'checkpoints/fold1_inner_toy';folder.mkdir(parents=True);identity={'key':'valid'};atomic_json(folder/'complete.json',dict(identity=identity,files={},metadata={}))
            import src.locked_confirmation as module
            with patch.object(module,'OUT',fake),patch.object(module,'stage_identity',return_value=identity):
                _,c=module.stage('toy',1,'inner',[],lambda f:self.fail('Completed fit must not rerun'))
                self.assertEqual(c['identity'],identity)
    def test_32_frozen_before_scores(self):self.assertLess(read(CONFIG)['freeze_unix'],time.time());self.assertEqual(sha256(CONFIG),(OUT/'protocol_sha256.txt').read_text().strip())

class RealArtifactTests(unittest.TestCase):
    def test_real_01_protocol(self):self.assertEqual(verify_protocol()['finalist'],'R21-01')
    def test_real_02_split(self):
        s=split_arrays();y=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['is_fraud']).is_fraud.to_numpy();self.assertEqual(len(validate_splits(s,y)),699960)
    def test_real_03_complete_24_fits(self):
        rows=read(OUT/'training_stage_manifest.json');self.assertEqual(len(rows),36);self.assertEqual(sum(r['metadata'].get('estimator_fits',0) for r in rows),24)
    def test_real_04_GB_B3_parity(self):
        p=read(OUT/'init_score_parity.json');self.assertTrue(p['passed']);self.assertTrue(p['historical']['passed']);self.assertEqual(len(p['fresh_stage_checks']),24)
    def test_real_05_no_leakage(self):
        p=read(OUT/'preprocessing_integrity.json');self.assertEqual(len(p['checks']),12);self.assertTrue(all(r['self_label_excluded'] and not r['validation_labels_available'] for r in p['checks']))
    def test_real_06_convergence_budgets(self):
        f=pd.read_csv(OUT/'fold_training_summary.csv');self.assertTrue(f.converged.all())
        for model in ['GB','B3']:
            rows=f[f.model.eq(model)&f.rounds.notna()];a=rows[rows.phase.eq('inner')].sort_values('fold');b=rows[rows.phase.eq('outer')].sort_values('fold');np.testing.assert_array_equal(a.rounds,b.rounds)
    def test_real_07_OOF(self):
        truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);s=split_arrays();folds=np.zeros(len(truth),int)
        for i in [1,2,3]:folds[s[f'outer_valid_{i}']]=i
        for model in ['gb','b3','r21']:
            f=pd.read_csv(OUT/f'{model}_oof_seed3407.csv',float_precision='round_trip');validate_oof(f,truth.id.to_numpy(),folds);np.testing.assert_array_equal(f.target,truth.is_fraud)
    def test_real_08_metrics(self):
        m=read(OUT/'confirmation_metrics.json');folds=pd.read_csv(OUT/'fold_metrics.csv')
        for model in ['GB','B3','R21']:
            f=pd.read_csv(OUT/f'{model.lower()}_oof_seed3407.csv',float_precision='round_trip');g=folds[folds.model.eq(model)]
            for row in g.itertuples():
                q=f[f.fold.eq(row.fold)];self.assertAlmostEqual(metrics(q.target,q.prediction)['roc_auc'],row.roc_auc,places=14);self.assertAlmostEqual(metrics(q.target,q.prediction)['average_precision'],row.average_precision,places=14)
            self.assertAlmostEqual(g.roc_auc.mean(),m['models'][model]['mean_fold_AUC'],places=14)
    def test_real_09_history(self):verify_files(read(OUT/'historical_input_manifest.json'));self.assertTrue(read(OUT/'historical_integrity.json')['passed'])
    def test_real_10_bundle_reference(self):self.assertTrue(read(OUT/'full_data_bundle_integrity.json')['reference_only'])
    def test_real_11_checkpoint_hashes(self):self.assertEqual(len(read(OUT/'checkpoint_integrity.json')['checks']),36)
