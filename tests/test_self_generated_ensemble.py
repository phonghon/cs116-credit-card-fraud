"""E21 synthetic statistical/provenance/nesting/operations tests; no estimator fits."""
import inspect,json,tempfile,unittest,gc
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from src.self_generated_ensemble import *
from src.public_methods_math import align_oof,verify_splits
from src.catboost_digit_te import weighted_rank_auc
from src.self_generated_ensemble_sources import load_aligned,split_path,population_proof
import scripts.run_self_generated_ensemble as r


def toy():
    n=120;y=(np.arange(n)%4==0).astype(np.uint8);fold=np.repeat([1,2,3],40);truth=pd.DataFrame(dict(id=np.arange(n)*7+100,is_fraud=y));s={}
    for f in [1,2,3]:s[f'outer_valid_{f}']=np.flatnonzero(fold==f);s[f'outer_train_{f}']=np.flatnonzero(fold!=f)
    frame=pd.DataFrame(dict(row_index=np.arange(n),id=truth.id,fold=fold,y_true=y,prediction=expit(np.random.default_rng(9).normal(size=n)),split_seed=42));return y,fold,truth,s,frame


class AlignmentTests(unittest.TestCase):
    def test_canonical_ID_reordering(self):
        y,f,t,s,x=toy();a=align_oof(x.sample(frac=1,random_state=7),t,s,42);np.testing.assert_array_equal(a.id,t.id);np.testing.assert_array_equal(a.prediction,x.prediction)
    def test_duplicate_ID_rejected(self):
        y,f,t,s,x=toy();x.loc[1,'id']=x.loc[0,'id']
        with self.assertRaises(AssertionError):align_oof(x,t,s,42)
    def test_missing_ID_rejected(self):
        y,f,t,s,x=toy()
        with self.assertRaises(AssertionError):align_oof(x.iloc[:-1],t,s,42)
    def test_wrong_target_rejected(self):
        y,f,t,s,x=toy();x.loc[0,'y_true']=1-y[0]
        with self.assertRaises(AssertionError):align_oof(x,t,s,42)
    def test_wrong_fold_rejected(self):
        y,f,t,s,x=toy();x.loc[0,'fold']=2
        with self.assertRaises(AssertionError):align_oof(x,t,s,42)
    def test_wrong_seed_rejected(self):
        y,f,t,s,x=toy();x['split_seed']=2026
        with self.assertRaises(AssertionError):align_oof(x,t,s,42)
    def test_nonfinite_and_nonprobability_rejected(self):
        for value in [np.nan,np.inf,-.01,1.01]:
            y,f,t,s,x=toy();x.loc[0,'prediction']=value
            with self.assertRaises(AssertionError):align_oof(x,t,s,42)
    def test_split3407_rejected(self):
        with self.assertRaises(ValueError):split_path(3407)
    def test_encoder_scope_proof(self):
        t,v=np.arange(6),np.arange(6,9);proof=dict(self_label_excluded=True,validation_labels_available_to_encoder=False,training_hash=index_hash(t),validation_hash=index_hash(v));population_proof(proof,t,v)
        proof['validation_labels_available_to_encoder']=True
        with self.assertRaises(AssertionError):population_proof(proof,t,v)
    def test_prediction_loader_preserves_float64_identity(self):
        y,f,t,s,x=toy()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'oof.csv';x.to_csv(path,index=False);loaded=load_aligned(path,t,s,42);np.testing.assert_array_equal(loaded.prediction,x.prediction)


class MathTests(unittest.TestCase):
    def test_exact_eight_recipes(self):
        expected=[{'GB':.75,'B3':.25},{'GB':.5,'B3':.5},{'GB':.5,'CAT':.25,'TAB':.25},{'GB':.6,'CAT':.2,'TAB':.2},{'GB':.5,'B3':.25,'CAT':.125,'TAB':.125},{'GB':.5,'G5':.25,'CAT':.25},{'GB':.65,'CAT':.2,'X1':.15},{'GB':.6,'CAT':.2,'TAB':.1,'X1':.1}];self.assertEqual(list(RECIPES.values()),expected)
        for w in RECIPES.values():self.assertAlmostEqual(sum(w.values()),1.);self.assertTrue(all(x>=0 for x in w.values()))
    def test_blend_eps_sigmoid_and_no_probability_average(self):
        a=np.array([0.,.1,1.]);b=np.array([1.,.6,0.]);q=blend({'a':a,'b':b},{'a':.75,'b':.25});np.testing.assert_array_equal(q,expit(.75*logit(a)+.25*logit(b)));self.assertGreater(np.max(np.abs(q-(.75*a+.25*b))),.01);self.assertTrue(np.isfinite(q).all())
    def test_invalid_blend_weights(self):
        for w in [{'a':-.1,'b':1.1},{'a':.4,'b':.4},{'a':np.nan,'b':1.},{}]:
            with self.assertRaises(ValueError):blend({'a':np.array([.1,.2]),'b':np.array([.3,.4])},w)
    def test_bad_probability_and_shape(self):
        with self.assertRaises(ValueError):blend({'a':[.1,.2],'b':[.3]},{'a':.5,'b':.5})
        with self.assertRaises(ValueError):blend({'a':[np.nan]},{'a':1.})
    def test_recipe_hash_order_invariance(self):self.assertEqual(recipe_hash({'GB':.75,'B3':.25}),recipe_hash({'B3':.25,'GB':.75}))
    def test_mean_fold_not_pooled_selection(self):
        y,f,t,s,x=toy();summary,rows=evaluate(y,x.prediction.to_numpy(),f);self.assertAlmostEqual(summary['mean_auc'],np.mean([roc_auc_score(y[f==i],x.prediction.to_numpy()[f==i]) for i in [1,2,3]]));self.assertEqual(len(rows),3)
    def test_R18_unclipped_B3_margin(self):
        a=np.array([.1,.9]);z=np.array([-20.,20.])
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t);np.save(folder/'B3_unclipped_margin.npy',z);got=r.historical_predictions({'A1':a,'B3':expit(z)},folder)['R18'];np.testing.assert_array_equal(got,expit(.5*logit(a)+.5*z));self.assertGreater(np.max(np.abs(got-blend({'a':a,'b':expit(z)},{'a':.5,'b':.5}))),1e-5)
    def test_historical_R20_E20R(self):
        values={m:np.array([.01*(i+1),.1*(i+1)]) for i,m in enumerate(MODELS)}
        with tempfile.TemporaryDirectory() as t:
            np.save(Path(t)/'B3_unclipped_margin.npy',logit(values['B3']));h=r.historical_predictions(values,Path(t));np.testing.assert_array_equal(h['R20'],blend(values,{'A1':.5,'CAT':.25,'TAB':.25}));np.testing.assert_array_equal(h['E20-R'],blend(values,{'B3':.75,'G5':.25}));np.testing.assert_array_equal(h['E16-R19'],.5*values['A1']+.25*values['CAT']+.25*values['TAB'])
    def test_selection_tie_fewer_members_before_larger_delta(self):
        summary=[];paired=[]
        for arm,delta in [('R21-01',.0001),('R21-03',.00015)]:
            for seed in [42,2026]:
                summary.append(dict(arm=arm,seed=seed,eligible=True,delta_vs_GB=delta,pooled_auc=1. if arm=='R21-03' else .5))
                paired +=[dict(arm=arm,seed=seed,reference='GB',delta_auc=delta,fold=f) for f in [1,2,3]]
        selected=select_finalists(summary,paired);self.assertEqual(selected['primary']['recipe_id'],'R21-01');self.assertEqual(len(selected['finalists']),2);self.assertEqual(selected['status'],'exploratory_ensemble_candidate')
    def test_strict_gate_and_negative_decision(self):
        for d,expected in [(.0006,'strong_ensemble_candidate_found'),(-.0001,'fixed_ensemble_no_material_gain')]:
            summary=[dict(arm='R21-01',seed=s,delta_vs_GB=d) for s in [42,2026]];paired=[dict(arm='R21-01',seed=s,reference='GB',delta_auc=d,fold=f) for s in [42,2026] for f in [1,2,3]];self.assertEqual(select_finalists(summary,paired)['status'],expected)
    def test_missing_seed_excludes_candidate(self):self.assertEqual(select_finalists([dict(arm='R21-01',seed=42,delta_vs_GB=.01)],[])['status'],'incomplete_oof_provenance')
    def test_weighted_bootstrap_equals_identical_resampled_IDs(self):
        y=np.array([0,1,0,1,0,1]);p=np.array([.1,.3,.3,.8,.8,.8]);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);pw=np.array([2,0,1]);nw=np.array([0,2,1]);u,c=np.unique(p,return_inverse=True);ids=np.r_[np.repeat(pos,pw),np.repeat(neg,nw)];self.assertAlmostEqual(weighted_rank_auc(c,pos,neg,pw,nw,len(u)),roc_auc_score(y[ids],p[ids]),places=15)
    def test_ranking_pairs_deterministic_and_shared(self):
        y,f,t,s,x=toy();p=x.prediction.to_numpy();one=ranking(p,1-p,y,np.arange(120),n=5000,seed=17);two=ranking(p,p,y,np.arange(120),n=5000,seed=17);self.assertEqual(one['pair_index_sha256'],two['pair_index_sha256']);self.assertEqual(two['GB_errors_corrected'],0);self.assertEqual(two['GB_correct_damaged'],0);self.assertEqual(one['pairs'],sum(one[k] for k in ['both_correct','GB_errors_corrected','GB_correct_damaged','both_wrong','any_ties']))


class NestingTests(unittest.TestCase):
    def test_valid_nested_population(self):
        y,f,t,s,x=toy();T,V=s['outer_train_1'],s['outer_valid_1'];plan=nested_plan(y,T,V,21731);held=np.concatenate([p['held'] for p in plan]);np.testing.assert_array_equal(np.sort(held),T)
        for p in plan:self.assertTrue(validate_nested_origin(p['train'],p['held'],T,V))
    def test_same_row_meta_evaluation_rejected(self):
        with self.assertRaises(ValueError):validate_meta_evaluation([1,2],[2,3])
        self.assertTrue(validate_meta_evaluation([1,2],[3,4]))
    def test_base_trained_on_held_rows_rejected(self):
        with self.assertRaises(ValueError):validate_nested_origin([0,1],[1,2],[0,1,2],[3])
    def test_outerV_in_base_fit_rejected(self):
        with self.assertRaises(ValueError):validate_nested_origin([0,3],[1],[0,1,2],[3])
    def test_outerV_in_preprocessing_rejected(self):
        with self.assertRaises(ValueError):validate_nested_origin([0],[1],[0,1,2],[3],preprocessing=[0,3])
    def test_outerV_in_target_encoding_rejected(self):
        with self.assertRaises(ValueError):validate_nested_origin([0],[1],[0,1,2],[3],label_statistics=[0,3])
    def test_outerV_in_early_stop_selection_rejected(self):
        with self.assertRaises(ValueError):validate_nested_origin([0],[1],[0,1,2],[3],selection_labels=[3])
    def test_naive_global_OOF_metaCV_detected(self):
        # A meta-T feature was produced by a base model using a label in meta-V.
        with self.assertRaises(ValueError):validate_nested_origin([0,3],[1],[0,1,2],[3])


class OperationsTests(unittest.TestCase):
    def test_resource_guards(self):
        self.assertEqual((r.START,r.MIN,r.RSS),(3*1024**3,2*1024**3,3*1024**3));self.assertIsNone(r.reason(dict(available_ram_bytes=r.MIN,rss_bytes=r.RSS)));self.assertIsNotNone(r.reason(dict(available_ram_bytes=r.MIN-1,rss_bytes=0)))
    def test_resume_skips_completed_before_RAM(self):
        with patch.object(r,'verify'),patch.object(r,'ledger',return_value=[dict(stage_id='audit_seed42',status='complete',folder='old')]),patch.object(r,'checkpoint'),patch.object(r,'sample',side_effect=AssertionError('No new resource probe')),patch.object(r,'supervise_pilot',side_effect=AssertionError('No worker')):self.assertEqual(r.execute('audit',42),r.ROOT/'old')
    def test_RAM_block_no_worker(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'verify'),patch.object(r,'ledger',return_value=[]),patch.object(r,'sample',return_value=dict(available_ram_bytes=r.MIN-1,rss_bytes=0)),patch.object(r,'supervise_pilot',side_effect=AssertionError('No worker')):
            self.assertIsNone(r.execute('audit',42));self.assertEqual(r.read(Path(t)/'run_state.json')['status'],'code_ready_analysis_pending')
    def test_hash_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a';p.write_text('old');h=r.sha256(p);r.verified_hash(p,h);p.write_text('changed')
            with self.assertRaises(AssertionError):r.verified_hash(p,h)
    def test_report_cli_no_analysis_or_freeze(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'report') as report,patch.object(r,'freeze',side_effect=AssertionError('No freeze/tests')),patch.object(r,'run',side_effect=AssertionError('No analysis')),patch('sys.argv',['runner','--report']):r.main();report.assert_called_once()
    def test_validate_cli(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'validate',return_value=dict(passed=True)) as validate,patch.object(r,'run',side_effect=AssertionError('No analysis')),patch('sys.argv',['runner','--validate']):r.main();validate.assert_called_once()
    def test_no_training_submission_or_test_inference_calls(self):
        source=inspect.getsource(r)
        for token in ['.fit(','.predict_proba(','.decision_function(','kaggle.api','subprocess.run(["git"']:self.assertNotIn(token,source)
    def test_notebook_report_module_reads_saved_outputs(self):
        import src.self_generated_ensemble_reporting as report
        source=inspect.getsource(report)
        for token in ['.fit(','G5BoostBundle(','supervise_pilot(']:self.assertNotIn(token,source)
    def test_synthetic_evaluation_stage(self):
        y,fold,truth,split,frame=toy();rng=np.random.default_rng(12)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);audit=root/'audit';out=root/'evaluate';audit.mkdir();out.mkdir();(root/'data/raw').mkdir(parents=True);truth.to_csv(root/'data/raw/train.csv',index=False)
            np.save(audit/'target.npy',y);np.save(audit/'fold.npy',fold);np.save(audit/'B3_unclipped_margin.npy',np.linspace(-8,1,len(y)))
            for i,m in enumerate(MODELS):np.save(audit/(m+'.npy'),expit(rng.normal(size=len(y))*.3+2*y-3))
            with patch.object(r,'ROOT',root),patch.object(r,'checkpoint'),patch.object(r,'splits',return_value=split),patch.object(r,'historical_parity',return_value=None):r.evaluate_worker(dict(seed=42,audit_folder=str(audit)),out,lambda:None)
            results=pd.read_csv(out/'results.csv');self.assertEqual(sum(results.arm.str.startswith('R21-')),8);self.assertTrue(results.eligible.all());self.assertEqual(len(pd.read_csv(out/'fold_results.csv')),60);self.assertEqual(len(pd.read_csv(out/'paired_deltas.csv')),120)
            bank=r.bank(audit);np.testing.assert_array_equal(np.load(out/'R21-01.npy'),blend(bank,RECIPES['R21-01']))
            for value in bank.values():value._mmap.close()
            del bank
            gc.collect()  # Mock call histories may retain memmaps until cycle collection on Windows.
    def test_bootstrap_checkpoint_resume_without_resampling(self):
        y,fold,truth,s,frame=toy()
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);audit=out/'audit';evaluation=out/'evaluation';first=out/'first';second=out/'second'
            for p in [audit,evaluation,first,second]:p.mkdir()
            proto=out/'protocol';proto.write_text('{}');selection=out/'candidate_selection.json';r.publish(selection,dict(finalists=[dict(recipe_id='R21-01'),dict(recipe_id='R21-02')]))
            base=frame.prediction.to_numpy();np.save(audit/'target.npy',y);np.save(audit/'fold.npy',fold);np.save(audit/'GB.npy',base)
            summaries=[]
            for i,name in enumerate(['R21-01','R21-02']):
                p=expit(logit(base)+(.05+i*.02)*y);np.save(evaluation/(name+'.npy'),p);m,_=evaluate(y,p,fold);b,_=evaluate(y,base,fold);summaries.append(dict(arm=name,delta_vs_GB=m['mean_auc']-b['mean_auc']))
            pd.DataFrame(summaries).to_csv(evaluation/'results.csv',index=False);job=dict(seed=42,selection_sha256=r.sha256(selection),audit_folder=str(audit),evaluate_folder=str(evaluation),dependencies={})
            with patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',proto),patch.object(r,'checkpoint'),patch('builtins.print'):
                r.bootstrap_worker(job,first,lambda:None)
                with patch.object(r,'weighted_rank_auc',side_effect=AssertionError('Completed bootstrap must not resample')):r.bootstrap_worker(job,second,lambda:None)
            for name in ['R21-01','R21-02']:np.testing.assert_array_equal(np.load(first/(name+'_deltas.npy')),np.load(second/(name+'_deltas.npy')))
            self.assertEqual(len(pd.read_csv(first/'bootstrap_intervals.csv')),2)
    def test_finalists_selected_before_bootstrap(self):
        source=inspect.getsource(r.run);self.assertLess(source.index('select_finalists('),source.index("execute('bootstrap'"));self.assertNotIn('bootstrap_intervals',source[:source.index('select_finalists(')])
    def test_CAT_timing_ignores_auxiliary_JSON(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'fits').mkdir()
            records={'seed42_fold1_refit_depth2.json':dict(mode='refit',probability_sha256='hash',training_seconds=123.),'seed42_fold1_refit_depth2_before_fit.json':dict(mode='refit',training_rows=100),'seed42_fold1_refit_depth2_curve.json':dict(learn=[]),'seed42_fold1_refit_depth2_resources.json':dict(worker_wall_seconds=200)}
            for name,value in records.items():r.publish(root/'fits'/name,value)
            with patch.dict(r.DIRS,{'CAT':root}):self.assertEqual(r.historical_fit_seconds('CAT'),[123.])
    def test_historical_resource_estimates_are_labeled(self):
        rows=r.historical_resource_estimates();self.assertEqual(len(rows),7)
        for row in rows:
            self.assertEqual(row['future_RAM_hard_minimum_gib'],2);self.assertEqual(row['future_RSS_cap_gib'],3)
            if row['model'] in ['CAT','TAB','X1']:self.assertTrue(row['full_fit_estimate_only']);self.assertIsNotNone(row['missing_full_fit_estimated_peak_high_gib'])
            else:self.assertTrue(row['full_bundle_available']);self.assertEqual(row['missing_full_refit_training_seconds_estimate'],0.)


if __name__=='__main__':unittest.main()
