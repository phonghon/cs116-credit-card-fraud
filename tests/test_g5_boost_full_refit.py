"""M20.5 synthetic workers and operational tests; no competition training."""
import inspect,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import joblib
from scipy.special import expit
from src.common import ROOT,sha256,save_json
from src.plain_joint_glm import ARMS,REGISTRY,NAMES,model_parameters,crossfit,fixed_ensemble
from src.per_value_hierarchical_te import prepare
from src.digit_key_target_encoder import index_hash
from src.glm_initialized_lightgbm import FEATURES,probability
from src.g5_boost_full_inference import G5BoostBundle,select_rounds,validate_submission
from tests.test_plain_joint_glm import raw_frame
from tests.test_glm_initialized_lightgbm import init_score_probe
import scripts.run_g5_boost_full_refit as r


class ProtocolTests(unittest.TestCase):
    def test_exact_g5_config(self):
        p=model_parameters('G5');self.assertEqual(p,dict(C=.01,solver='lbfgs',max_iter=3000,tol=1e-6,fit_intercept=True,class_weight=None,random_state=42));self.assertEqual(ARMS['G5']['smoothing'],50);self.assertTrue(ARMS['G5']['log1p'] and ARMS['G5']['joint'])
    def test_registry_frozen_parity(self):
        old=json.loads((r.E20/'frozen_protocol.json').read_text());self.assertEqual(REGISTRY,old['registry']);self.assertEqual(len(NAMES),60);self.assertEqual(FEATURES,old['tree_inputs'])
    def test_rounds_median_not_max_or_scaled(self):
        rows=[dict(fold=i+1,best_iteration=n,converged=True,glm_converged=True,cap_limited=False) for i,n in enumerate([500,28,389,41,106])]
        self.assertEqual(select_rounds(rows)['selected_rounds'],106)
        for field in ['converged','glm_converged']:
            bad=[dict(x) for x in rows];bad[0][field]=False
            with self.assertRaises(ValueError):select_rounds(bad)
        with self.assertRaises(ValueError):select_rounds(rows[:4])
    def test_E20_R_standalone_not_boosted(self):
        b=np.array([0.,.2,1.]);g=np.array([.03,.4,.97]);q=fixed_ensemble(b,g);logit=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
        np.testing.assert_allclose(q,expit(.75*logit(b)+.25*logit(g)),rtol=0,atol=1e-15)
        self.assertIn("fixed_ensemble(frame.is_fraud.to_numpy(),g)",inspect.getsource(r.predictions))
    def test_init_score_native_API(self):self.assertTrue(init_score_probe()['passed'])
    def test_two_encoders_distinct_smoothing(self):
        a=raw_frame(150);b=raw_frame(30);y=(np.arange(150)%3==0).astype(np.uint8);ti=np.arange(150);vi=np.arange(200,230)
        ta,tb,wide,_,proof,assigned=crossfit(a,y,b,ti,vi,50,reference_indices=ti)
        tx,vx,tree,_,proof2,assigned2=prepare(a,y,b,ti,vi,'C0',reference_indices=ti)
        self.assertEqual(wide.smoothing,50)
        for table in tree.legacy.tables.values():np.testing.assert_array_equal(table.rate,(table['sum']+20*tree.legacy.prior)/(table['count']+20))
        self.assertEqual(tx.columns.tolist(),FEATURES);self.assertEqual(ta.shape,(150,60));np.testing.assert_array_equal(assigned,assigned2)
        self.assertTrue(proof['self_label_excluded'] and proof2['self_label_excluded']);self.assertFalse(proof['validation_labels_available_to_encoder'])


class OperationsTests(unittest.TestCase):
    def test_guards(self):
        self.assertEqual((r.START,r.MIN,r.RSS),(3*1024**3,2*1024**3,3*1024**3));self.assertIsNone(r.reason(dict(available_ram_bytes=r.MIN,rss_bytes=r.RSS)))
        self.assertIsNotNone(r.reason(dict(available_ram_bytes=r.MIN-1,rss_bytes=0)));self.assertIsNotNone(r.reason(dict(available_ram_bytes=r.START-1,rss_bytes=0),True));self.assertIsNotNone(r.reason(dict(available_ram_bytes=r.START,rss_bytes=r.RSS+1)))
    def test_completed_skip_before_RAM_or_worker(self):
        rows=[dict(stage_id='cal1_glm',status='complete',folder='valid')]
        with patch.object(r,'verify'),patch.object(r,'ledger',return_value=rows),patch.object(r,'checkpoint',return_value={'valid':True}),patch.object(r,'sample',side_effect=AssertionError('No resource probe')),patch.object(r,'supervise_pilot',side_effect=AssertionError('No new worker')):
            self.assertTrue(r.execute(dict(stage_id='cal1_glm'))[0]['valid'])
    def test_low_RAM_no_new_worker(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'verify'),patch.object(r,'ledger',return_value=[]),patch.object(r,'sample',return_value=dict(available_ram_bytes=r.MIN-1,rss_bytes=0)),patch.object(r,'supervise_pilot',side_effect=AssertionError('No fit')):
            self.assertEqual(r.execute(dict(stage_id='cal1_glm')), (None,None));self.assertEqual(r.read(Path(t)/'run_state.json')['status'],'code_ready_training_pending')
    def test_corrupted_hash_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'file';p.write_text('original');h=sha256(p);r.verified_hash(p,h);p.write_text('corrupt')
            with self.assertRaises(AssertionError):r.verified_hash(p,h)
    def test_wrong_scope_cache_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);proto=out/'proto';proto.write_text('{}');cache=out/'encoding/cal1/wide_m50';cache.mkdir(parents=True);save_json(cache/'complete.json',dict(key=dict(scope='full')))
            with patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',proto),patch.object(r,'population',return_value=(np.arange(10),np.arange(10,20))):
                with self.assertRaises(AssertionError):r.phase_cache(dict(scope='cal1',kind='glm'),lambda:None)
    def test_failed_convergence_no_round_selection(self):
        with patch.object(r,'train_stage',return_value=({'converged':False},None)),patch.object(r,'state') as state:
            self.assertFalse(r.calibration());self.assertEqual(state.call_args.args[0],'error_correctness')
    def test_cli_report_no_preflight_train(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'preflight',side_effect=AssertionError('No preflight')),patch.object(r,'calibration',side_effect=AssertionError('No fit')),patch.object(r,'report') as report,patch('sys.argv',['runner','--report']):r.main();report.assert_called_once()
    def test_cli_validate_no_fit(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'verify'),patch.object(r,'validate_existing_submissions',return_value={'valid':True}) as validate,patch.object(r,'train_stage',side_effect=AssertionError('No fits')),patch('sys.argv',['runner','--validate-submissions']):r.main();validate.assert_called_once()
    def test_inference_two_stages_before_CSV(self):
        with patch.object(r,'execute',side_effect=[({},ROOT/'reference'),(None,None)]),patch.object(r,'publish_prediction_csv',side_effect=AssertionError('No CSV before parity')):self.assertFalse(r.predictions())
    def test_report_module_no_training(self):
        import src.g5_boost_full_reporting as report
        s=inspect.getsource(report);self.assertNotIn('.fit(',s);self.assertNotIn('G5BoostBundle(',s);self.assertNotIn('supervise_pilot(',s)
    def test_full_population(self):
        a,b=r.population('full');self.assertEqual(len(a),699960);self.assertEqual(a[-1],699959);self.assertIsNone(b)


class WorkerTests(unittest.TestCase):
    def test_synthetic_calibration_full_workers_separate_maps_reload(self):
        a=raw_frame(150);b=raw_frame(1000);y=(np.arange(150)%3==0).astype(np.uint8);yv=(np.arange(1000)%3==0).astype(np.uint8);ti=np.arange(150);vi=np.arange(1000,2000)
        ta,tb,wide,_,proof,assigned=crossfit(a,y,b,ti,vi,50,reference_indices=ti)
        tx,vx,tree,_,proof2,assigned2=prepare(a,y,b,ti,vi,'C0',reference_indices=ti)
        p=dict(glm=model_parameters('G5'),booster=json.loads((r.E20/'booster_config.json').read_text()) if (r.E20/'booster_config.json').exists() else json.loads((r.E20/'frozen_protocol.json').read_text())['booster_parameters'])
        def watchdog(job,folder,stop):
            while not stop.wait(.01):pass
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);out=root/'out';(out/'stages').mkdir(parents=True);proto=out/'proto';proto.write_text('{}')
            for scope in ['cal1','full']:
                for name,enc,pr,assign in [('wide_m50',wide,proof,assigned),('tree_m20',tree,proof2,assigned2)]:
                    cache=out/'encoding'/scope/name;cache.mkdir(parents=True);joblib.dump(enc,cache/'encoder.joblib');joblib.dump(b,cache/'raw_probe.joblib');save_json(cache/'schema.json',tree.schema if name=='tree_m20' else dict(registry=NAMES));save_json(cache/'integrity.json',pr);np.save(cache/'encoder_folds.npy',assign)
                    save_json(cache/'complete.json',dict(key=dict(scope=scope,pipeline=name,train_sha256=index_hash(ti),valid_sha256=index_hash(vi) if scope=='cal1' else None),files={n:sha256(cache/n) for n in ['schema.json','integrity.json','encoder_folds.npy','encoder.joblib','raw_probe.joblib']}))
            def phase(job,check):
                wide=job['kind']=='glm';c=out/'encoding'/job['scope']/('wide_m50' if wide else 'tree_m20');valid=yv if job['scope']=='cal1' else None
                return (a,b,y,valid,ta,tb,c) if wide else (tx,vx,y,valid,c)
            with patch.object(r,'ROOT',root),patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',proto),patch.object(r,'verify',return_value=p),patch.object(r,'phase_cache',side_effect=phase),patch.object(r,'population',side_effect=lambda scope:(ti,vi if scope=='cal1' else None)),patch.object(r,'worker_watchdog',side_effect=watchdog),patch.object(r,'reason',return_value=None):
                rounds=None
                for scope,kind in [('cal1','glm'),('cal1','booster'),('full','glm'),('full','booster')]:
                    folder=out/'stages'/f'{scope}_{kind}';folder.mkdir();job=dict(stage_id=f'{scope}_{kind}',scope=scope,kind=kind,folder=str(folder),protocol_sha256=sha256(proto))
                    if kind=='booster':job['glm_folder']=str((out/'stages'/f'{scope}_glm').relative_to(root))
                    if scope=='full' and kind=='booster':job['rounds']=rounds
                    save_json(folder/'job.json',job);r.worker(folder/'job.json');meta=r.checkpoint(folder);self.assertTrue(meta['converged']);self.assertLessEqual(meta['reload_margin_max_error'],1e-12)
                    if scope=='cal1' and kind=='booster':rounds=meta['best_iteration'];self.assertEqual(meta['native_auc_error'],0.)
                    if scope=='full' and kind=='booster':self.assertEqual(meta['model_info']['tree_count'],rounds);self.assertFalse(meta['eval_set_used'])
                # Exercise the actual inference method with synthetic trained objects (no fake main manifest).
                predictor=G5BoostBundle.__new__(G5BoostBundle);predictor.wide=wide;predictor.tree=tree;predictor.design,predictor.glm=joblib.load(out/'stages/full_glm/glm.joblib');predictor.booster=r.lgb.Booster(model_file=str(out/'stages/full_booster/booster.txt'));predictor.rounds=rounds
                got=predictor.predict(b);expected=np.load(out/'stages/full_booster/prediction.npy');np.testing.assert_allclose(got['prediction'],expected,atol=1e-12,rtol=0);np.testing.assert_array_equal(got['prediction'],expit(got['glm_margin']+got['correction_margin']))
                chunked=np.concatenate([predictor.predict(b.iloc[i:i+31])['prediction'] for i in range(0,len(b),31)]);np.testing.assert_allclose(chunked,expected,atol=1e-12,rtol=0)
                bundle=out/'broken_bundle';bundle.mkdir();(bundle/'part').write_text('old');save_json(bundle/'model_bundle_manifest.json',dict(complete=True,self_trained=True,train_rows=699960,files={'part':sha256(bundle/'part')}));(bundle/'part').write_text('bad')
                with self.assertRaises(ValueError):G5BoostBundle(bundle)


if __name__=='__main__':unittest.main()
