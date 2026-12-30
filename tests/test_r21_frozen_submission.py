"""M21.5 zero-fit synthetic formula, chunk recovery, provenance and CLI tests."""
import json,inspect,tempfile,unittest,gc
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
from src.r21_frozen_inference import *
import src.r21_frozen_inference as core
import scripts.run_r21_frozen_submission as r


class FormulaTests(unittest.TestCase):
    def test_recipe_identity_matches_actual_E21(self):
        selection=read(E21/'candidate_selection.json');self.assertEqual(selection['primary']['recipe_sha256'],RECIPE_SHA);self.assertEqual(sha256(E21/'frozen_protocol.json'),E21_SHA);self.assertEqual(selection['primary']['weights'],{'GB':.75,'B3':.25});self.assertEqual(read(E21/'frozen_protocol.json')['clip_epsilon'],EPS)
    def test_exact_clipped_float64_formula(self):
        gb=np.array([0.,.01,.9,1.]);b3=np.array([1.,.8,.05,0.]);a=np.clip(gb,1e-6,1-1e-6);b=np.clip(b3,1e-6,1-1e-6);expected=expit(.75*(np.log(a)-np.log1p(-a))+.25*(np.log(b)-np.log1p(-b)));got=production_blend(gb,b3);np.testing.assert_array_equal(got,expected);self.assertEqual(got.dtype,np.float64)
    def test_not_probability_average(self):
        a,b=np.array([.01,.9]),np.array([.8,.02]);self.assertGreater(np.max(np.abs(production_blend(a,b)-(.75*a+.25*b))),.01)
    def test_wrong_weight_source_rejected(self):
        with patch.dict(core.RECIPES,{'R21-01':{'GB':.5,'B3':.5}}):
            with self.assertRaises(ValueError):production_blend([.2],[.3])
    def test_invalid_probability_rejected(self):
        for value in [np.nan,np.inf,-.1,1.1]:
            with self.assertRaises(ValueError):production_blend([value],[.3])
    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):production_blend([.1,.2],[.3])
    def test_vector_chunk_equivalence(self):
        a=np.linspace(0,1,101);b=np.linspace(.9,.01,101);whole=production_blend(a,b)
        for size in [1,7,25,100]:np.testing.assert_array_equal(whole,np.concatenate([production_blend(a[i:i+size],b[i:i+size]) for i in range(0,len(a),size)]))
    def test_no_baseline_omission_or_double_counting(self):
        z=np.array([-5.,-.2,2.]);d=np.array([.1,.7,-.4]);p=expit(z+d);self.assertGreater(np.max(np.abs(p-expit(d))),.1);self.assertGreater(np.max(np.abs(p-expit(2*z+d))),.01)
    def test_GB_secondary_never_G5(self):
        source=inspect.getsource(r.assemble_submissions);self.assertIn("('GB',data['gb_probability'])",source);self.assertNotIn('glm_probability',source)


class SubmissionTests(unittest.TestCase):
    def setUp(self):self.ids=np.array([11,22,33]);self.frame=pd.DataFrame(dict(id=self.ids,is_fraud=[.01,.5,.99]))
    def test_exact_schema_and_order(self):np.testing.assert_array_equal(canonical_prediction(self.frame,self.ids),self.frame.is_fraud)
    def test_wrong_order_rejected(self):
        with self.assertRaises(AssertionError):canonical_prediction(self.frame.iloc[::-1],self.ids)
    def test_duplicate_ID_rejected(self):
        self.frame.loc[1,'id']=11
        with self.assertRaises(ValueError):canonical_prediction(self.frame,self.ids)
    def test_extra_columns_rejected(self):
        self.frame['Unnamed: 0']=np.arange(3)
        with self.assertRaises(ValueError):canonical_prediction(self.frame,self.ids)
    def test_missing_rows_rejected(self):
        with self.assertRaises(ValueError):canonical_prediction(self.frame.iloc[:2],self.ids)
    def test_invalid_or_nonfinite_rejected(self):
        for value in [-.01,1.01,np.nan,np.inf]:
            frame=self.frame.copy();frame.loc[0,'is_fraud']=value
            with self.assertRaises(ValueError):canonical_prediction(frame,self.ids)
    def test_csv_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'submission.csv';p=np.array([1.2345678901234567e-9,.12345678901234567,.99999999999999]);r.publish_prediction_csv(path,self.ids,p);h=sha256(path);r.publish_prediction_csv(path,self.ids,p);self.assertEqual(sha256(path),h);np.testing.assert_array_equal(pd.read_csv(path,float_precision='round_trip').is_fraud,p)
            with self.assertRaises(AssertionError):r.publish_prediction_csv(path,self.ids,np.array([.01,.2,.8]))


class BundleAndOperationTests(unittest.TestCase):
    def test_invalid_full_bundle_scope_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);parent=root/'results/evaluations/milestone20_5_g5_boost_full_refit';bundle=parent/'model_bundle';bundle.mkdir(parents=True);r.publish(bundle/'model_bundle_manifest.json',dict(complete=False,self_trained=True,train_rows=699960));r.publish(parent/'model_bundle_manifest.json',dict(path=str(bundle.relative_to(root)),sha256=sha256(bundle/'model_bundle_manifest.json')))
            with patch.object(core,'ROOT',root):
                with self.assertRaises(AssertionError):audit_bundle('GB')
    def test_missing_model_component_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);parent=root/'results/evaluations/milestone20_5_g5_boost_full_refit';bundle=parent/'model_bundle';bundle.mkdir(parents=True);r.publish(bundle/'model_bundle_manifest.json',dict(complete=True,self_trained=True,train_rows=699960,selected_rounds=279,files={'missing.joblib':'hash'}));r.publish(parent/'model_bundle_manifest.json',dict(path=str(bundle.relative_to(root)),sha256=sha256(bundle/'model_bundle_manifest.json')))
            with patch.object(core,'ROOT',root):
                with self.assertRaises(FileNotFoundError):audit_bundle('GB')
    def test_training_APIs_blocked_without_executing_fit(self):
        from sklearn.linear_model import LogisticRegression
        before=LogisticRegression.fit
        with no_fitting():
            self.assertIsNot(LogisticRegression.fit,before)
            with self.assertRaisesRegex(RuntimeError,'forbids'):LogisticRegression.fit(None,None,None)
        self.assertIs(LogisticRegression.fit,before)
    def test_resource_guards_exact(self):
        self.assertEqual((r.START,r.MIN,r.RSS),(3*1024**3,2*1024**3,3*1024**3));self.assertIsNone(r.reason(dict(available_ram_bytes=r.MIN,rss_bytes=r.RSS)));self.assertIsNotNone(r.reason(dict(available_ram_bytes=r.MIN-1,rss_bytes=0)));self.assertIsNotNone(r.reason(dict(available_ram_bytes=r.START-1,rss_bytes=0),True))
    def test_completed_stage_resume_before_RAM(self):
        with patch.object(r,'verify'),patch.object(r,'ledger',return_value=[dict(stage_id='member_GB',status='complete',folder='old')]),patch.object(r,'checkpoint'),patch.object(r,'sample',side_effect=AssertionError('No new probe')),patch.object(r,'supervise_pilot',side_effect=AssertionError('No new worker')):self.assertEqual(r.execute('member',label='GB'),r.ROOT/'old')
    def test_RAM_block_no_worker(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'verify'),patch.object(r,'ledger',return_value=[]),patch.object(r,'sample',return_value=dict(available_ram_bytes=r.MIN-1,rss_bytes=0)),patch.object(r,'supervise_pilot',side_effect=AssertionError('No worker')):
            self.assertIsNone(r.execute('probe',label='GB'));self.assertEqual(r.read(Path(t)/'run_state.json')['status'],'code_ready_inference_pending')
    def test_source_hash_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'file';p.write_text('good');h=sha256(p);r.verified_hash(p,h);p.write_text('bad')
            with self.assertRaises(AssertionError):r.verified_hash(p,h)
    def test_report_CLI_never_preflights_or_infers(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'preflight',side_effect=AssertionError('No preflight')),patch.object(r,'run',side_effect=AssertionError('No inference')),patch.object(r,'report') as report,patch('sys.argv',['runner','--report']):r.main();report.assert_called_once()
    def test_validation_CLI_no_model_inference(self):
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'validate_submissions',return_value=dict(passed=True)) as validate,patch.object(r,'run',side_effect=AssertionError('No inference')),patch('sys.argv',['runner','--validate-submissions']):r.main();validate.assert_called_once()
    def test_no_direct_fit_calls_or_submission_API(self):
        source=inspect.getsource(r)
        for token in ['.fit(','.fit_transform(','kaggle.api','git push']:self.assertNotIn(token,source)
    def test_notebook_report_no_inference_functions(self):
        import src.r21_frozen_reporting as report
        source=inspect.getsource(report)
        for token in ['.predict(','production_blend(','G5BoostBundle(','B3Bundle(','supervise_pilot(']:self.assertNotIn(token,source)
    def test_bad_OOF_stops_before_probe(self):
        with patch.object(r,'execute',return_value=None),patch.object(r,'assemble_submissions',side_effect=AssertionError('No CSV')):r.run()


class ChunkAndReplayTests(unittest.TestCase):
    def test_chunk_recovery_corruption_and_protocol_binding(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);out=root/'out';gf=root/'GB';bf=root/'B3'
            for path in [out,gf,bf,root/'data/raw']:path.mkdir(parents=True,exist_ok=True)
            proto=out/'protocol';proto.write_text('{}');n=83;ids=np.arange(n)+500;z=np.linspace(-8,2,n);correction=np.linspace(-.2,.4,n);g=expit(z+correction);b=expit(.8*z-.1);pd.DataFrame(dict(id=ids)).to_csv(root/'data/raw/test.csv',index=False)
            for name,value in [('ids',ids),('glm_margin',z),('correction_margin',correction),('prediction',g)]:np.save(gf/(name+'.npy'),value)
            np.save(bf/'ids.npy',ids);np.save(bf/'prediction.npy',b);r.publish(gf/'complete.json',{});r.publish(bf/'complete.json',{})
            job=dict(gb_folder=str(gf),b3_folder=str(bf));protocol=dict(chunksize=17,test_rows=n);attempt=out/'attempt';attempt.mkdir();counter=[0]
            def stop_after_two():
                counter[0]+=1
                if counter[0]==3:raise MemoryError('simulated hard guard before next chunk')
            with patch.object(r,'ROOT',root),patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',proto),patch.object(r,'verify',return_value=protocol),patch.object(r,'checkpoint'):
                with self.assertRaises(MemoryError):r.chunks_worker(job,attempt,stop_after_two)
                completed=list((out/'chunks').glob('*/complete.json'));self.assertEqual(len(completed),2);hashes={str(p):sha256(p) for p in (out/'chunks').glob('*/*') if p.is_file()}
                r.chunks_worker(job,attempt,lambda:None);self.assertEqual(len(list((out/'chunks').glob('*/complete.json'))),5);self.assertTrue(all(sha256(Path(p))==h for p,h in hashes.items()))
                with patch.object(r,'atomic_npz',side_effect=AssertionError('Completed chunk must not be recomputed')):r.chunks_worker(job,attempt,lambda:None)
                ledger=pd.read_csv(out/'chunk_ledger.csv');self.assertEqual(ledger.rows.sum(),n);self.assertEqual(ledger.stop.iloc[-1],n)
                dest=out/'chunks/000000';meta=read(dest/'complete.json');key=meta['key'];validate_chunk(dest,key,ids[:17])
                wrong=dict(key,protocol_sha256='different')
                with self.assertRaises(ValueError):validate_chunk(dest,wrong,ids[:17])
                (dest/'predictions.npz').write_bytes(b'corrupt')
                with self.assertRaises(ValueError):validate_chunk(dest,key,ids[:17])
            gc.collect()
    def test_OOF_replay_pointwise_and_metrics(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);audit=root/'audit';evaluation=root/'evaluation';legacy=root/'E21';folder=root/'replay'
            for p in [audit,evaluation,legacy,folder,root/'data/raw']:p.mkdir(parents=True,exist_ok=True)
            n=90;ids=np.arange(n)*7+100;y=np.arange(n)%2;fold=np.repeat([1,2,3],30);gb=np.linspace(.4,.6,n);b3=np.where(y==1,.98,.02);pred=production_blend(gb,b3);pd.DataFrame(dict(id=ids,is_fraud=y)).to_csv(root/'data/raw/train.csv',index=False)
            for name,value in [('ids',ids),('target',y),('fold',fold),('GB',gb),('B3',b3)]:np.save(audit/(name+'.npy'),value)
            np.save(evaluation/'R21-01.npy',pred);records=[dict(arm='R21-01',seed=42,fold=f,roc_auc=roc_auc_score(y[fold==f],pred[fold==f]),average_precision=average_precision_score(y[fold==f],pred[fold==f])) for f in [1,2,3]];pd.DataFrame(records).to_csv(legacy/'fold_results.csv',index=False);pd.DataFrame([dict(arm='R21-01',seed=42,mean_auc=np.mean([r['roc_auc'] for r in records]))]).to_csv(legacy/'ensemble_results.csv',index=False)
            p=dict(OOF_sources={'42':dict(audit='audit',evaluate='evaluation')},parity_atol=1e-12,weights={'GB':.75,'B3':.25})
            with patch.object(r,'ROOT',root),patch.object(r,'E21',legacy),patch.object(r,'verify',return_value=p):
                r.oof_worker(dict(seed=42),folder,lambda:None);self.assertTrue(read(folder/'replay.json')['pointwise_parity']);np.save(evaluation/'R21-01.npy',np.full(n,.5))
                with self.assertRaises(AssertionError):r.oof_worker(dict(seed=42),folder,lambda:None)
            gc.collect()


if __name__=='__main__':unittest.main()
