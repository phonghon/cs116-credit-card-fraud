"""M18.5 synthetic correctness and resumable-stage invariants. No main/data fits."""
import json,tempfile,unittest,threading
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd,joblib,lightgbm as lgb
from scipy.special import expit
from src.common import ROOT,sha256,save_json
from src.b3_full_inference import select_rounds,fixed_r18,validate_submission,B3Bundle
from src.glm_initialized_lightgbm import te_logit,FEATURES,GLM_CONFIGS
from src.per_value_hierarchical_te import ORIGINAL,CATEGORICAL,prepare,native_frame
from src.digit_key_target_encoder import index_hash
from tests.test_glm_initialized_lightgbm import raw_frame,init_score_probe


class MathTests(unittest.TestCase):
    def test_median_all5(self):
        rows=[dict(fold=i+1,best_iteration=n,converged=True,glm_converged=True,cap_limited=False) for i,n in enumerate([900,300,800,1700,1200])]
        self.assertEqual(select_rounds(rows)['selected_rounds'],900)
    def test_incomplete_or_inconclusive_rejected(self):
        rows=[dict(fold=i+1,best_iteration=100,converged=True,glm_converged=True,cap_limited=False) for i in range(5)]
        with self.assertRaises(ValueError):select_rounds(rows[:4])
        rows[0]['cap_limited']=True
        with self.assertRaises(ValueError):select_rounds(rows)
        rows[0]['cap_limited']=False;rows[0]['glm_converged']=False
        with self.assertRaises(ValueError):select_rounds(rows)
    def test_invalid_rounds_and_duplicate_folds(self):
        rows=[dict(fold=i+1,best_iteration=7000,converged=True,glm_converged=True,cap_limited=False) for i in range(5)]
        with self.assertRaises(ValueError):select_rounds(rows)
        for r in rows:r['best_iteration']=100;r['fold']=1
        with self.assertRaises(ValueError):select_rounds(rows)
    def test_R18_exact_both_clipped(self):
        a=np.array([0,.1,.9,1]);b=np.array([1e-9,.4,.2,1-1e-9]);expected=expit(.5*te_logit(a)+.5*te_logit(b));np.testing.assert_array_equal(fixed_r18(a,b),expected)
        self.assertGreater(np.max(np.abs(expected-(a+b)/2)),.01)
    def test_R18_invalid_shape_or_nonfinite(self):
        with self.assertRaises(ValueError):fixed_r18(np.zeros(2),np.zeros(3))
        with self.assertRaises(ValueError):fixed_r18([np.nan],[.1])
    def test_submission_valid(self):
        frame=pd.DataFrame(dict(id=[10,11,12],is_fraud=[.1,.2,.9]));self.assertTrue(validate_submission(frame,[10,11,12])['passed'])
    def test_submission_errors(self):
        frame=pd.DataFrame(dict(id=[10,11,12],is_fraud=[.1,.2,.9]))
        for bad in [frame.iloc[:-1],frame.iloc[::-1],frame.assign(id=[10,10,12]),frame.assign(is_fraud=np.nan),frame.assign(is_fraud=np.inf),frame.assign(is_fraud=1.1),frame.assign(is_fraud=0),frame.assign(index=range(3)),frame.rename(columns={'is_fraud':'fraud'})]:
            with self.assertRaises((ValueError,AssertionError)):validate_submission(bad,[10,11,12])
    def test_native_init_and_serialization_semantics(self):self.assertTrue(init_score_probe()['passed'])


class OperationsTests(unittest.TestCase):
    def test_exact_resource_guards(self):
        from scripts.run_b3_full_refit_submission import reason
        self.assertIsNone(reason(dict(available_ram_bytes=3*1024**3,rss_bytes=1),True))
        for s,start in [(dict(available_ram_bytes=3*1024**3-1,rss_bytes=1),True),(dict(available_ram_bytes=2*1024**3-1,rss_bytes=1),False),(dict(available_ram_bytes=4*1024**3,rss_bytes=3*1024**3+1),False)]:self.assertIsNotNone(reason(s,start))
    def test_resume_completed_stage_no_resource_or_fit_call(self):
        import scripts.run_b3_full_refit_submission as r
        for stage in ['cal1_glm','cal1_booster','full_glm','full_booster','b3_test_inference']:
            with patch.object(r,'verify'),patch.object(r,'ledger',return_value=[dict(stage_id=stage,status='complete',folder='unused')]),patch.object(r,'checkpoint',return_value={'valid':True}),patch.object(r,'sample',side_effect=AssertionError('Must skip fit start')):
                self.assertTrue(r.execute({'stage_id':stage})[0]['valid'])
    def test_interrupted_calibration_or_refit_preserved(self):
        import scripts.run_b3_full_refit_submission as r
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'out';out.mkdir();rows=[]
            for name in ['cal2_booster','full_booster']:
                folder=root/name;folder.mkdir();(folder/'partial.txt').write_text('partial, not success');save_json(folder/'job.json',{'remaining_seconds':100});save_json(folder/'supervisor_result.json',{'wall_seconds':3});(folder/'estimator_fit_started.json').write_text('{}');rows.append(dict(stage_id=name,folder=name,status='started',estimator_started=False))
            save_json(out/'fit_ledger.json',rows)
            with patch.object(r,'ROOT',root),patch.object(r,'OUT',out):result=r.ledger()
            self.assertTrue(all(x['status']=='interrupted' and x['estimator_started'] for x in result));self.assertTrue((root/'full_booster/partial.txt').exists())
    def test_changed_input_hash_rejected(self):
        import scripts.run_b3_full_refit_submission as r
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a';p.write_text('abc');h=sha256(p);r.verified_hash(p,h);p.write_text('changed bytes')
            with self.assertRaises(AssertionError):r.verified_hash(p,h)
    def test_no_round_selection_after_failed_fold(self):
        import scripts.run_b3_full_refit_submission as r
        with patch.object(r,'train_stage',return_value=({'converged':False},Path('unused'))),patch.object(r,'state') as state:
            self.assertFalse(r.calibration());self.assertEqual(state.call_args.args[0],'error_correctness')
    def test_wrong_scope_cache_rejected(self):
        import scripts.run_b3_full_refit_submission as r
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);protocol=out/'p';protocol.write_text('{}');cache=out/'encoding/cal1';cache.mkdir(parents=True);save_json(cache/'complete.json',{'key':{'scope':'full'}})
            with patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',protocol),patch.object(r,'population',return_value=(np.arange(10),np.arange(10,15))),patch.object(r.joblib,'load',side_effect=AssertionError('Cannot load wrong cache')):
                with self.assertRaises(AssertionError):r.phase_cache({'scope':'cal1'},lambda:None)
    def test_report_cli_branch_does_not_preflight_or_train(self):
        import scripts.run_b3_full_refit_submission as r
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'OUT',Path(tmp)),patch.object(r,'preflight',side_effect=AssertionError('No preflight fits')),patch.object(r,'calibration',side_effect=AssertionError('No training')),patch.object(r,'report',return_value={}) as report,patch('sys.argv',['runner','--report']):r.main();report.assert_called_once()


class WorkerAndBundleTests(unittest.TestCase):
    def test_real_synthetic_calibration_full_refit_and_bundle(self):
        import scripts.run_b3_full_refit_submission as r
        raw=raw_frame(160);a,b=raw.iloc[:120],raw.iloc[120:];y=(np.arange(120)%3==0).astype(np.uint8);yv=(np.arange(120,160)%3==0).astype(np.uint8);ti,vi=np.arange(120),np.arange(120,160)
        tx,vx,encoder,_,proof,assigned=prepare(a,y,b,ti,vi,'C0',reference_indices=ti);params=json.loads((ROOT/'configs/experiment10_digit_te_protocol.json').read_text(encoding='utf8'))['parameters'];p=dict(glm=GLM_CONFIGS['B2'],booster=params)
        def watchdog(job,folder,stop):
            while not stop.wait(.01):pass
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'out';(out/'stages').mkdir(parents=True);protocol=out/'protocol';protocol.write_text('{}')
            for scope in ['cal1','full']:
                cache=out/'encoding'/scope;cache.mkdir(parents=True);joblib.dump(encoder,cache/'encoder.joblib');joblib.dump(b,cache/'raw_probe.joblib');save_json(cache/'schema.json',encoder.schema);np.save(cache/'encoder_folds.npy',assigned)
                save_json(cache/'integrity.json',proof);save_json(cache/'complete.json',dict(key=dict(train_sha256=index_hash(ti),valid_sha256=index_hash(vi) if scope=='cal1' else None),files={n:sha256(cache/n) for n in ['schema.json','encoder_folds.npy','integrity.json']}))
            def cache(job,check):return tx,vx,y,yv if job['scope']=='cal1' else None,out/'encoding'/job['scope']
            def population(scope):return (ti,vi) if scope=='cal1' else (ti,None)
            with patch.object(r,'ROOT',root),patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',protocol),patch.object(r,'verify',return_value=p),patch.object(r,'phase_cache',side_effect=cache),patch.object(r,'population',side_effect=population),patch.object(r,'worker_watchdog',side_effect=watchdog),patch.object(r,'reason',return_value=None):
                selected=None
                for scope,kind in [('cal1','glm'),('cal1','booster'),('full','glm'),('full','booster')]:
                    folder=out/'stages'/f'{scope}_{kind}';folder.mkdir();j=dict(stage_id=f'{scope}_{kind}',kind=kind,scope=scope,folder=str(folder),protocol_sha256=sha256(protocol))
                    if kind=='booster':j['glm_folder']=str((out/'stages'/f'{scope}_glm').relative_to(root))
                    if scope=='full' and kind=='booster':j['rounds']=selected
                    save_json(folder/'job.json',j);r.worker(folder/'job.json');m=r.checkpoint(folder);self.assertTrue(m['converged']);self.assertLessEqual(m['reload_margin_max_error'],1e-12)
                    if scope=='cal1' and kind=='booster':selected=m['best_iteration'];self.assertEqual(m['native_auc_error'],0.)
                    if scope=='full' and kind=='booster':self.assertEqual(m['model_info']['tree_count'],selected);self.assertFalse(m['eval_set_used'])
                dest=out/'bundle';dest.mkdir();sources={'encoder.joblib':out/'encoding/full/encoder.joblib','glm.joblib':out/'stages/full_glm/glm.joblib','booster.txt':out/'stages/full_booster/booster.txt'}
                for n,path in sources.items():(dest/n).write_bytes(path.read_bytes())
                save_json(dest/'model_bundle_manifest.json',dict(complete=True,selected_rounds=selected,files={n:sha256(dest/n) for n in sources}));bundle=B3Bundle(dest);outp=bundle.predict(b);expected=np.load(out/'stages/full_booster/prediction.npy');np.testing.assert_allclose(outp['prediction'],expected,atol=1e-12,rtol=0)
                np.testing.assert_allclose(outp['prediction'],expit(outp['glm_margin']+outp['correction_margin']),atol=0,rtol=0)
                # Chunking, fresh reload and unknown categorical identities do not alter inference schema.
                chunked=np.concatenate([B3Bundle(dest).predict(b.iloc[i:i+7])['prediction'] for i in range(0,len(b),7)]);np.testing.assert_allclose(chunked,expected,atol=1e-12,rtol=0)
                (dest/'booster.txt').write_text('corrupt')
                with self.assertRaises(ValueError):B3Bundle(dest)


if __name__=='__main__':unittest.main()
