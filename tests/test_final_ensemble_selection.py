"""E25 mathematical, alignment, frozen-recipe and no-training integration contracts."""
import ast,inspect,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score
import src.final_ensemble_core as c
from src.final_ensemble_analysis import bootstrap_checkpoint,restore_bootstrap,frozen_source_cnn_function

class ScoreTests(unittest.TestCase):
    def test_R21_exact_clipping_and_formula(self):
        gb=np.array([0.,.1,.5,1.]);b3=np.array([1.,.7,.4,0.]);expected=.75*logit(np.clip(gb,1e-6,1-1e-6))+.25*logit(np.clip(b3,1e-6,1-1e-6));np.testing.assert_array_equal(c.r21_score(gb,b3),expected)
    def test_score_direction_not_flipped(self):
        y=np.tile([0,0,1,1],3);p=np.tile([.1,.4,.35,.8],3);fold=np.repeat([1,2,3],4);s,_=c.evaluate(y,p,fold,42);r,_=c.evaluate(y,-p,fold,42)
        self.assertEqual(s['mean_fold_AUC'],.75);self.assertEqual(r['mean_fold_AUC'],.25)
    def test_AP_and_mean_fold_metric(self):
        y=np.tile([0,0,1,1],3);p=np.tile([.1,.4,.35,.8],3);fold=np.repeat([1,2,3],4);s,fs=c.evaluate(y,p,fold,42);self.assertEqual(s['mean_fold_AUC'],.75);self.assertAlmostEqual(s['mean_fold_AP'],5/6);self.assertAlmostEqual(s['pooled_OOF_AP'],average_precision_score(y,p))
    def test_mean_fold_not_pooled_AUC(self):
        y=np.tile([0,1],3);p=np.array([.1,.2,.6,.7,.8,.9]);fold=np.repeat([1,2,3],2);s,_=c.evaluate(y,p,fold,42);self.assertEqual(s['mean_fold_AUC'],1.);self.assertLess(s['pooled_OOF_AUC'],1.)
    def test_invalid_probabilities_rejected(self):
        for bad in ([.1,np.nan],[.1,np.inf],[-.1,.5],[.1,1.1]):
            with self.assertRaises(ValueError):c.probabilities(bad)
    def test_weights_are_not_optimized_or_renormalized(self):
        with self.assertRaises(ValueError):c.weighted_logit({'A':np.array([.1])},{'A':.9})
    def test_E21_formula_matches_original(self):
        from src.self_generated_ensemble import blend
        rng=np.random.default_rng(25);bank={m:rng.uniform(0,1,51) for m in c.MODELS};recipes=c.read(c.E21/'frozen_ensemble_recipes.json')
        for weights in recipes.values():np.testing.assert_array_equal(c.weighted_logit(bank,weights),blend(bank,weights))
    def test_E22_nested_logit_and_rank_matches_frozen_source(self):
        ref=np.array([0.,.3,.3,1.,.4,.5]);cnn=np.array([1.,.7,.6,0.,.8,.2]);fold=np.repeat([1,2,3],2);expected=frozen_source_cnn_function()(ref,cnn,fold);actual=c.cnn_blends(ref,cnn,fold)
        for name in expected:np.testing.assert_array_equal(actual[name],expected[name])
        np.testing.assert_array_equal(actual['R22-A'],expit(.9*logit(np.clip(ref,1e-6,1-1e-6))+.1*logit(np.clip(cnn,1e-6,1-1e-6))))
    def test_actual_R21_known_metrics_after_protocol_lock(self):
        if not c.PROTOCOL.exists():self.skipTest('Actual OOF metric test requires frozen protocol first')
        p=c.read(c.PROTOCOL)
        for seed in c.SEEDS:
            gb=pd.read_csv(c.ROOT/p['OOF_registry']['GB_'+str(seed)]['path'],usecols=['id','y_true','fold','prediction'],float_precision='round_trip');b3=pd.read_csv(c.ROOT/p['OOF_registry']['B3_'+str(seed)]['path'],usecols=['id','y_true','fold','prediction'],float_precision='round_trip')
            np.testing.assert_array_equal(gb.id,b3.id);np.testing.assert_array_equal(gb.y_true,b3.y_true);np.testing.assert_array_equal(gb.fold,b3.fold);mean=np.mean([roc_auc_score(gb.y_true.to_numpy()[gb.fold==f],c.r21_score(gb.prediction,b3.prediction)[gb.fold==f]) for f in (1,2,3)]);self.assertLessEqual(abs(mean-c.REFERENCE[seed]),1e-10)

class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.truth=pd.DataFrame(dict(id=[11,12,13,14,15,16],is_fraud=[0,1,0,1,0,1]));self.fold=np.repeat([1,2,3],2);self.frame=pd.DataFrame(dict(id=self.truth.id,y_true=self.truth.is_fraud,fold=self.fold,prediction=[.1,.8,.2,.7,.3,.6],split_seed=42))
    def test_duplicate_IDs_rejected(self):
        self.frame.loc[1,'id']=11
        with self.assertRaises(ValueError):c.align_oof(self.frame,self.truth,self.fold,42)
    def test_missing_IDs_rejected(self):
        with self.assertRaises(ValueError):c.align_oof(self.frame.iloc[:-1],self.truth,self.fold,42)
    def test_extra_wrong_ID_rejected(self):
        self.frame.loc[1,'id']=999
        with self.assertRaises(ValueError):c.align_oof(self.frame,self.truth,self.fold,42)
    def test_target_mismatch_rejected(self):
        self.frame.loc[0,'y_true']=1
        with self.assertRaises(ValueError):c.align_oof(self.frame,self.truth,self.fold,42)
    def test_fold_mismatch_rejected(self):
        self.frame.loc[0,'fold']=2
        with self.assertRaises(ValueError):c.align_oof(self.frame,self.truth,self.fold,42)
    def test_explicit_cross_seed_source_rejected(self):
        with self.assertRaises(ValueError):c.align_oof(self.frame,self.truth,self.fold,2026)
    def test_cross_seed_ensemble_rejected(self):
        bank=c.ScoreBank(42,self.truth.id.to_numpy(),self.truth.is_fraud.to_numpy(),self.fold,{'GB':self.frame.prediction.to_numpy()},{'GB':2026})
        with self.assertRaises(ValueError):bank.validate()
    def test_row_order_is_explicitly_aligned(self):
        shuffled=self.frame.iloc[[5,3,1,0,4,2]];a=c.align_oof(shuffled,self.truth,self.fold,42);np.testing.assert_array_equal(a.prediction,self.frame.prediction)
    def test_NaN_in_OOF_rejected(self):
        self.frame.loc[0,'prediction']=np.nan
        with self.assertRaises(ValueError):c.align_oof(self.frame,self.truth,self.fold,42)
    def test_seed3407_is_never_loaded(self):
        with self.assertRaises(ValueError):c.seed_guard(3407)
    def test_repeated_partition_not_independent_pool(self):
        with self.assertRaises(ValueError):c.classify(np.ones((6,1))*.0006)
        with self.assertRaises(ValueError):c.evaluate([0,1],[.1,.8],[1,1],42)

class BootstrapAndPairsTests(unittest.TestCase):
    def scopes(self,identical=False):
        y=np.tile([0,0,1,1],3);fold=np.repeat([1,2,3],4);p=np.tile([.1,.2,.2,.7],3);other=p.copy() if identical else np.tile([.15,.8,.1,.7],3);return c.bootstrap_scopes({'R21-01':p,'C':other},y,fold)
    def test_weighted_tie_AUC_matches_expanded_resample(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.4,.4,.8]);code,size=c.rank_code(p);pos=np.array([2,3]);neg=np.array([0,1]);pw=np.array([3,1]);nw=np.array([2,2]);indices=np.r_[np.repeat(pos,pw),np.repeat(neg,nw)];self.assertAlmostEqual(c.weighted_auc(code,pos,neg,pw,nw,size),roc_auc_score(y[indices],p[indices]),places=14)
    def test_bootstrap_preserves_both_class_counts(self):
        pos=np.arange(7);neg=np.arange(31);pw,nw=c.draw_weights(pos,neg,np.random.default_rng(25));self.assertEqual(pw.sum(),7);self.assertEqual(nw.sum(),31)
    def test_pairing_identical_predictions_yields_zero_delta(self):
        for i in range(12):self.assertEqual(c.bootstrap_rep(self.scopes(True),np.random.default_rng(i))['C'],0.)
    def test_deterministic_bootstrap(self):
        a=np.random.default_rng(np.random.SeedSequence([250731,42]));b=np.random.default_rng(np.random.SeedSequence([250731,42]));self.assertEqual([c.bootstrap_rep(self.scopes(),a) for _ in range(12)],[c.bootstrap_rep(self.scopes(),b) for _ in range(12)])
    def test_committed_bootstrap_resume_RNG_exact(self):
        scopes=self.scopes();a=np.random.default_rng(251);b=np.random.default_rng(251);expected=[c.bootstrap_rep(scopes,a)['C'] for _ in range(12)];values={'C':[c.bootstrap_rep(scopes,b)['C'] for _ in range(5)]};identity={'toy':True}
        with tempfile.TemporaryDirectory(prefix='cs116_e25_boot_') as folder:
            folder=Path(folder);bootstrap_checkpoint(folder,identity,values,b);r=np.random.default_rng(1);old=restore_bootstrap(folder,identity,['C'],r);old['C'] += [c.bootstrap_rep(scopes,r)['C'] for _ in range(7)];np.testing.assert_array_equal(old['C'],expected)
    def test_corrupt_bootstrap_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory(prefix='cs116_e25_corrupt_') as folder:
            folder=Path(folder);path=bootstrap_checkpoint(folder,{'toy':1},{'C':[.1]},np.random.default_rng(1));path.write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):restore_bootstrap(folder,{'toy':1},['C'],np.random.default_rng(1))
    def test_sampled_pair_partition_and_ties(self):
        ref=np.array([.9,.5,.2,.5]);other=np.array([.1,.6,.7,.6]);pos=np.array([0,0,1,1]);neg=np.array([2,3,2,3]);r=c.pair_statistics(ref,other,pos,neg);self.assertEqual(r['pairs'],4);self.assertEqual(sum(r[n] for n in ['both_correct','R21_correct_other_wrong','R21_wrong_other_correct','both_wrong','either_tied']),4)

class SelectionTests(unittest.TestCase):
    def row(self,name,d,**kw):return dict(recipe=name,physical_predictors=kw.pop('cost',4),existing_full_bundle=kw.pop('bundle',True),**c.classify(d,**kw))
    def test_strict_gate(self):self.assertTrue(c.classify(np.full((2,3),.0006))['strict_promoted'])
    def test_both_seeds_must_pass(self):self.assertFalse(c.classify([[.0006]*3,[.0004]*3])['strict_promoted'])
    def test_worst_negative_fold_blocks(self):self.assertFalse(c.classify([[.003,.003,-.0011],[.001]*3])['strict_promoted'])
    def test_convergence_and_readiness_block(self):
        self.assertFalse(c.classify(np.full((2,3),.0006),reliable=False)['strict_promoted']);self.assertFalse(c.classify(np.full((2,3),.0006),ready=False)['strict_promoted'])
    def test_small_gain_not_promoted(self):
        row=c.classify(np.full((2,3),.00006));self.assertEqual(row['status'],'exploratory_small_gain_not_promoted');self.assertFalse(row['strict_promoted'])
    def test_rank_diagnostic_cannot_promote(self):self.assertFalse(c.classify(np.full((2,3),.005),promotable=False)['strict_promoted'])
    def test_single_fold_driven_gain_fails_exploratory(self):self.assertFalse(c.classify(np.array([[1,1,-1.5],[1,-1.5,4]])/32768)['exploratory_numeric'])
    def test_default_incumbent_for_small_gain(self):self.assertEqual(c.select_one([self.row('R22-A',np.full((2,3),.00007))]),'R21-01')
    def test_tie_break_min_seed_gain_then_complexity(self):
        a=self.row('A',np.full((2,3),.0007),cost=9);b=self.row('B',np.full((2,3),.0006),cost=1);self.assertEqual(c.select_one([b,a]),'A');a=self.row('A',np.full((2,3),.0006),cost=9);self.assertEqual(c.select_one([a,b]),'B')
    def test_existing_bundle_tie_break(self):
        a=self.row('A',np.full((2,3),.0006),bundle=False);b=self.row('B',np.full((2,3),.0006),bundle=True);self.assertEqual(c.select_one([a,b]),'B')
    def test_Public_and_CI_are_not_selection_inputs(self):
        a=self.row('A',np.full((2,3),.0006));b=self.row('B',np.full((2,3),.0007));a['Public_score']=1.;a['best_CI']=100.;b['Public_score']=0.;b['best_CI']=-100.;self.assertEqual(c.select_one([a,b]),'B')

class OperationTests(unittest.TestCase):
    def test_new_analysis_sources_have_no_training_or_submission_calls(self):
        paths=[c.ROOT/p for p in ['scripts/run_final_ensemble_selection.py','src/final_ensemble_core.py','src/final_ensemble_analysis.py','src/final_ensemble_readiness.py','src/final_ensemble_reporting.py']]
        for path in paths:
            tree=ast.parse(path.read_text(encoding='utf8'));bad=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('fit','fit_transform','partial_fit','train','competition_submit','submit')];self.assertEqual(bad,[],path)
    def test_runtime_training_guard_blocks_before_fitting(self):
        from src.r21_frozen_inference import no_fitting
        from lightgbm import LGBMClassifier
        with no_fitting():
            with self.assertRaises(RuntimeError):LGBMClassifier(n_jobs=2).fit([[0],[1]],[0,1])
    def test_report_notebook_is_saved_artifacts_only(self):
        from src.final_ensemble_reporting import notebook
        nb=notebook();source='\n'.join(cell.source for cell in nb.cells if cell.cell_type=='code');self.assertNotIn('.fit(',source);self.assertNotIn('--run',source);self.assertNotIn('subprocess',source);self.assertEqual(sum(cell.cell_type=='markdown' for cell in nb.cells)-1,20)
    def test_resume_skips_work_and_checks_outputs(self):
        with tempfile.TemporaryDirectory(prefix='cs116_e25_stage_') as name:
            root=Path(name);out=root/'out';out.mkdir();p=out/'value.json';p.write_text('{}')
            with patch.multiple(c,ROOT=root,OUT=out):
                ledger=c.StageLedger(out/'ledger.json');calls=[];ledger.execute('toy',lambda:(calls.append(1) or [p]));ledger.execute('toy',lambda:(_ for _ in ()).throw(AssertionError('Repeated completed work')));self.assertEqual(calls,[1]);p.write_text('corrupt')
                with self.assertRaises(AssertionError):ledger.execute('toy',lambda:[])
    def test_historical_inputs_untouched(self):
        manifest=c.read(c.OUT/'historical_input_manifest.json')
        for relative in ['notebooks/24_original_data_provenance.ipynb','results/evaluations/experiment24_original_data/final_validation.json','results/submissions/submission_r21_01_gb75_b325.csv']:
            key=next(n for n in manifest if Path(n)==Path(relative));self.assertEqual(c.sha256(c.ROOT/key),manifest[key])

if __name__=='__main__':unittest.main()
