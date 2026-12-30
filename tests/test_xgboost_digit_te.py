"""E19 tiny synthetic learner, scope/integrity, matched preprocessing and frozen recipes tests."""
import inspect,json,tempfile,threading,unittest
from contextlib import ExitStack,nullcontext
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd,joblib,xgboost as xgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from src.common import ROOT,sha256,save_json
from src.xgboost_digit_te import *
from src.digit_key_target_encoder import make_keys,SOURCE_COLUMNS,index_hash
from src.per_value_hierarchical_te import prepare,CATEGORICAL
from src.public_methods_math import align_oof,metrics
from src.catboost_digit_te import weighted_rank_auc
from tests.test_per_value_hierarchical_te import frame

SCHEMA=json.loads((ROOT/'results/evaluations/experiment15_classical_ml/feature_schema.json').read_text(encoding='utf8'))
PARAMS=json.loads((ROOT/'results/evaluations/experiment15_classical_ml/benchmark_protocol.json').read_text(encoding='utf8'))['model_configs']['xgboost']


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=frame(150);cls.b=frame(30);cls.ti=np.arange(150);cls.vi=np.arange(1000,1030);cls.y=(np.arange(150)%3==0).astype(np.uint8)
        cls.tx,cls.vx,*_=prepare(cls.a,cls.y,cls.b,cls.ti,cls.vi,'C0',reference_indices=cls.ti)
    def test_exact_E15_prefix_and_appended_TE(self):
        old=preprocessor('xgboost',SCHEMA).fit(self.a);d=XGBDesign(SCHEMA).fit(self.tx);a=d.transform(self.tx)
        np.testing.assert_array_equal(a[:,:-18],old.transform(self.a));np.testing.assert_array_equal(a[:,-18:],self.tx[FEATURE_NAMES].to_numpy(np.float32));self.assertEqual(a.dtype,np.float32);self.assertEqual(d.names[:-18],preprocessing_metadata(old)['encoded_feature_names'])
    def test_X0_prefix_same(self):
        x=XGBDesign(SCHEMA,'X0').fit(self.a);z=XGBDesign(SCHEMA).fit(self.tx);np.testing.assert_array_equal(x.transform(self.a),z.transform(self.tx)[:,:-18])
    def test_unknown_category_training_only(self):
        a=self.tx.copy();b=self.vx.copy()
        for c in CATEGORICAL:a[c]=a[c].astype(str);b[c]=['unseen']*len(b)
        d=XGBDesign(SCHEMA).fit(a);before=d.metadata();m=d.transform(b);self.assertEqual(d.metadata(),before);self.assertTrue(all('unseen' not in cats for cats in before['raw']['categories']));self.assertEqual(m.shape[1],len(d.names))
    def test_dense_zero_preserved(self):
        d=XGBDesign(SCHEMA).fit(self.tx);a=d.transform(self.tx);self.assertIsInstance(a,np.ndarray);self.assertGreater(np.sum(a==0),0);self.assertFalse(d.metadata()['matrix_sparse'])
    def test_schema_order_and_ID_target_rejected(self):
        for x in [self.tx[FEATURES[::-1]],self.tx.assign(id=range(len(self.tx))),self.tx.assign(is_fraud=self.y)]:
            with self.assertRaises(ValueError):XGBDesign(SCHEMA).fit(x)
    def test_nonfinite_TE_and_raw_rejected(self):
        for c in ['amount_usd',FEATURE_NAMES[0]]:
            for value in [np.nan,np.inf,-np.inf]:
                x=self.tx.copy();x.loc[x.index[0],c]=value
                with self.assertRaises(ValueError):XGBDesign(SCHEMA).fit(x)
    def test_TE_range_rejected(self):
        a=self.tx.copy();a[FEATURE_NAMES[0]]=1.1
        with self.assertRaises(ValueError):XGBDesign(SCHEMA).fit(a)
    def test_float64_keys_before_float32(self):
        d=frame(2)
        for c in SOURCE_COLUMNS:d[c]=[9.9999998,10.0000002]
        keys=make_keys(d);low=make_keys(d.assign(**{c:d[c].astype(np.float32) for c in SOURCE_COLUMNS}));self.assertFalse(keys.equals(low));self.assertEqual(d.amount_usd.dtype,np.float64)
    def test_saved_unsorted_order_legacy_parity(self):
        order=np.random.default_rng(12).permutation(len(self.a));a=self.a.iloc[order];y=self.y[order];ti=self.ti[order]
        tx,_,*_=prepare(a,y,self.b,ti,self.vi,'C0',reference_indices=ti)
        from src.digit_key_target_encoder import crossfit_encode
        expected,*_=crossfit_encode(a,y,self.b,ti,self.vi);np.testing.assert_array_equal(tx[FEATURE_NAMES],expected)


class MathTests(unittest.TestCase):
    def test_fixed_recipes_both_clipped(self):
        a=np.array([0,.01,.4,1]);b=np.array([1e-10,.8,.9,1-1e-10])
        for name,w in RECIPES.items():np.testing.assert_array_equal(logit_blend(a,b,w),expit((1-w)*te_logit(a)+w*te_logit(b)))
        self.assertGreater(np.max(np.abs(logit_blend(a,b,.25)-(.75*a+.25*b))),.01)
    def test_invalid_recipe(self):
        with self.assertRaises(ValueError):logit_blend([.2],[.3],.2)
        with self.assertRaises(ValueError):logit_blend([.2,.3],[.3],.25)
        with self.assertRaises(ValueError):logit_blend([np.nan],[.3],.25)
    def test_gate_strict_and_weak(self):
        self.assertTrue(gate([.0006,.0006,.0005]));self.assertFalse(gate([.0001,.0001,-.00001]));self.assertTrue(gate([.0001,.0001,-.00001],True,False));self.assertFalse(gate([.01,.01,-.002]));self.assertFalse(gate([.001]*3,False))
    def test_selection_tie(self):
        rows=[dict(candidate=c,seed=s,strict_gate=True,weak_gate=True,mean_delta_auc=d) for c,d in [('X1',.0006),('R19-A',.00065),('R19-B',.00068)] for s in [42,2026]];self.assertEqual(decision(rows)['selected'],'X1');rows[0]['strict_gate']=False;self.assertEqual(decision(rows)['selected'],'R19-A')
    def test_pairs_shared_bounded_and_exact_ties(self):
        y=np.array([0,0,1,1]);b=np.array([.1,.4,.3,.9]);x=np.array([.1,.2,.8,.9]);r=pair_disagreements(b,x,y,np.arange(4),n=200,rng_seed=3,chunk=13);self.assertEqual(r['pairs'],sum(r[k] for k in ['both_correct','b3_correct_x1_wrong','b3_wrong_x1_correct','both_wrong','any_ties']));self.assertGreater(r['b3_wrong_x1_correct'],0);other=pair_disagreements(b,x,y,np.arange(4),n=200,rng_seed=3,chunk=40);self.assertEqual({k:v for k,v in r.items() if k!='chunk'},{k:v for k,v in other.items() if k!='chunk'});self.assertFalse(r['exact_auc'])
    def test_pairs_ties(self):
        r=pair_disagreements(np.ones(4),np.ones(4),np.array([0,0,1,1]),np.arange(4),n=10);self.assertEqual(r['any_ties'],10)
    def test_weighted_bootstrap_rank_matches_expanded_ties(self):
        a=np.array([.1,.1,.3,.5,.5,.9]);y=np.array([0,1,0,1,0,1]);u,c=np.unique(a,return_inverse=True);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);pw=np.array([2,1,3]);nw=np.array([1,3,2]);ids=np.r_[np.repeat(pos,pw),np.repeat(neg,nw)];self.assertAlmostEqual(weighted_rank_auc(c,pos,neg,pw,nw,len(u)),roc_auc_score(y[ids],a[ids]))
    def test_convergence_policy_cap_exhausted_patience(self):
        class Fake:
            best_iteration=1399
            def evals_result(self):return {'validation_0':{'auc':[.7]*1500}}
        self.assertTrue(selection(Fake())['converged']);Fake.best_iteration=1400;self.assertFalse(selection(Fake())['converged']);self.assertEqual(selection(Fake())['selected_rounds'],1401)
    def test_score_diagnostics_no_calibration(self):
        d=scores(np.array([0,.2,.2,1]),np.array([0,0,1,1]));self.assertEqual(d['unique_scores'],3);self.assertEqual(d['saturation_ratio'],.5)
    def test_alignment_rejects_wrong_fold_target_id(self):
        truth=pd.DataFrame(dict(id=[10,11,12,13,14,15],is_fraud=[0,1,0,1,0,1]));splits={f'outer_valid_{f}':np.array([2*(f-1),2*(f-1)+1]) for f in [1,2,3]};a=pd.DataFrame(dict(row_index=range(6),id=truth.id,y_true=truth.is_fraud,fold=[1,1,2,2,3,3],prediction=[.1,.9]*3,split_seed=42));align_oof(a,truth,splits,42)
        for column,value in [('id',0),('fold',0),('y_true',1),('split_seed',2026)]:
            b=a.copy();b.loc[0,column]=value
            with self.assertRaises((AssertionError,ValueError)):align_oof(b,truth,splits,42)


class LearnerTests(unittest.TestCase):
    def test_native_constructor_earlystop_and_save_load_refit(self):
        rng=np.random.default_rng(9);a=rng.normal(size=(200,12)).astype(np.float32);b=rng.normal(size=(70,12)).astype(np.float32);y=rng.integers(0,2,200);v=rng.integers(0,2,70);params=dict(PARAMS,early_stopping_rounds=100);model=xgb.XGBClassifier(**params);model.fit(a,y,eval_set=[(b,v)],verbose=False);m=selection(model);self.assertEqual(m['selected_rounds'],model.best_iteration+1);self.assertTrue(m['converged']);pred=model.predict_proba(b)[:,1]
        np.testing.assert_array_equal(pred,model.predict_proba(b,iteration_range=(0,m['selected_rounds']))[:,1]);self.assertNotIn('early_stopping_rounds',inspect.signature(model.fit).parameters)
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'model.ubj';model.save_model(path);loaded=xgb.XGBClassifier();loaded.load_model(path);np.testing.assert_array_equal(pred,loaded.predict_proba(b)[:,1]);self.assertEqual(loaded.best_iteration,model.best_iteration)
        outer=xgb.XGBClassifier(**dict(PARAMS,n_estimators=m['selected_rounds']));outer.fit(np.r_[a,b],np.r_[y,v],verbose=False);self.assertEqual(outer.get_booster().num_boosted_rounds(),m['selected_rounds']);self.assertFalse(hasattr(outer,'evals_result_'));self.assertEqual(metrics(v,pred)['roc_auc'],roc_auc_score(v,pred));self.assertEqual(model.get_params()['n_jobs'],2);self.assertEqual(model.get_params()['tree_method'],'hist')


class OperationsTests(unittest.TestCase):
    def test_guards_exact(self):
        from scripts import run_xgboost_digit_te as r
        self.assertIsNone(r.memory_reason(dict(available_ram_bytes=3*1024**3,rss_bytes=100),True));self.assertIsNotNone(r.memory_reason(dict(available_ram_bytes=3*1024**3-1,rss_bytes=100),True));self.assertIsNotNone(r.memory_reason(dict(available_ram_bytes=2*1024**3-1,rss_bytes=100)));self.assertIsNotNone(r.memory_reason(dict(available_ram_bytes=9*1024**3,rss_bytes=3*1024**3+1)))
    def test_checked_corrupt_rejected(self):
        from scripts import run_xgboost_digit_te as r
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a';p.write_bytes(b'abc');h=sha256(p);r.checked(p,h);p.write_bytes(b'corrupted')
            with self.assertRaises(AssertionError):r.checked(p,h)
    def test_resume_completed_before_low_RAM(self):
        from scripts import run_xgboost_digit_te as r
        m=dict(selected_rounds=90);rows=[dict(fit_id='X1_seed42_fold1_inner',status='complete',folder='temp')];spec=dict(fit_id=rows[0]['fit_id'],arm='X1')
        with patch.object(r,'verify'),patch.object(r,'ledger',return_value=rows),patch.object(r,'checkpoint',return_value=m),patch.object(r,'memory_reason',side_effect=AssertionError('Must skip before resources')),patch.object(r,'supervise_pilot',side_effect=AssertionError('No duplicate worker')):self.assertEqual(r.execute(spec)[0],m)
    def test_low_RAM_no_new_fit(self):
        from scripts import run_xgboost_digit_te as r
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'verify'),patch.object(r,'ledger',return_value=[]),patch.object(r,'consumed',return_value=0),patch.object(r,'sample',return_value=dict(available_ram_bytes=1,rss_bytes=100)),patch.object(r,'supervise_pilot',side_effect=AssertionError('No worker')):
            self.assertEqual(r.execute(dict(fit_id='X1_seed42_fold1_inner',arm='X1')),(None,None));self.assertEqual(r.read(Path(t)/'run_state.json')['status'],'code_ready_training_pending')
    def test_report_CLI_does_not_run_or_preflight(self):
        from scripts import run_xgboost_digit_te as r
        with patch.object(r,'Lock',return_value=nullcontext()),patch.object(r,'report') as rp,patch.object(r,'run',side_effect=AssertionError('No train')),patch.object(r,'preflight',side_effect=AssertionError('No preflight')):r.main(['--report']);rp.assert_called_once()
    def test_worker_outer_has_no_validation_y_and_checkpoint_corruption(self):
        self.synthetic_worker('outer')
    def test_worker_inner_scope_rounds_and_fresh_parity(self):
        self.synthetic_worker('inner')
    def synthetic_worker(self,phase):
        from scripts import run_xgboost_digit_te as r
        rng=np.random.default_rng(77);a=frame(200);b=frame(50);ti=np.arange(200);vi=np.arange(1000,1050);y=rng.integers(0,2,200,dtype=np.uint8);v=rng.integers(0,2,50,dtype=np.uint8);tx,vx,encoder,diag,proof,assign=prepare(a,y,b,ti,vi,'C0',reference_indices=ti)
        for c in CATEGORICAL:tx[c]=a[c].to_numpy();vx[c]=b[c].to_numpy()
        with tempfile.TemporaryDirectory() as t,ExitStack() as stack:
            root=Path(t);out=root/'e19';out.mkdir();folder=out/'fits'/'synthetic';folder.mkdir(parents=True);cache=out/'encoding';cache.mkdir();proto=out/'frozen_protocol.json';save_json(proto,dict(parameters=PARAMS));e15=root/'e15';e15.mkdir();save_json(e15/'feature_schema.json',SCHEMA);save_json(out/'reference_verification.json',dict(X0_inner=dict(passed=False)))
            job=dict(folder=str(folder),arm='X1',seed=42,fold=1,phase=phase,fit_id='synthetic',protocol_sha256=sha256(proto),rounds=7);jobpath=folder/'job.json';save_json(jobpath,job)
            for n,obj in [('encoder.joblib',encoder),('raw_probe.joblib',b)]:joblib.dump(obj,cache/n)
            np.save(cache/'encoder_folds.npy',assign);save_json(cache/'integrity.json',dict(self_label_excluded=True,validation_labels_available_to_encoder=False));save_json(cache/'complete.json',dict(key=dict(train_sha256=index_hash(ti),valid_sha256=index_hash(vi)),files={n:sha256(cache/n) for n in ['integrity.json','encoder_folds.npy']}))
            def watchdog(j,f,stop):stop.wait(60)
            for name,value in [('ROOT',root),('OUT',out),('PROTOCOL',proto),('E15',e15)]:stack.enter_context(patch.object(r,name,value))
            stack.enter_context(patch.object(r,'verify',return_value=dict(parameters=PARAMS)));stack.enter_context(patch.object(r,'worker_watchdog',side_effect=watchdog));stack.enter_context(patch.object(r,'memory_reason',return_value=None));stack.enter_context(patch.object(r,'cache_phase',return_value=(tx,vx,y,v if phase=='inner' else None,cache)));stack.enter_context(patch.object(r,'cv_splits',return_value={f'{phase}_train_1':ti,f'{phase}_valid_1':vi}))
            r.worker(jobpath);m=r.checkpoint(folder);self.assertLessEqual(m['reload_parity'],1e-7);self.assertEqual(m['validation_labels_available'],phase=='inner');self.assertFalse(m['outer_eval_set_used']);self.assertEqual(m['logical_features'],42)
            if phase=='outer':self.assertEqual(m['stored_rounds'],7)
            else:self.assertEqual(m['selected_rounds'],m['best_iteration_zero_based']+1);self.assertTrue(m['converged'])
            p=folder/'prediction.npy';p.write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):r.checkpoint(folder)
            # Restore predictions then deliberately change cache scope: must reject, not reuse.
            model=xgb.XGBClassifier();model.load_model(folder/'model.ubj');design=joblib.load(folder/'design.joblib');np.save(p,model.predict_proba(design.transform(vx))[:,1]);m['files']['prediction.npy']=sha256(p);save_json(folder/'complete.json',m);cm=r.read(cache/'complete.json');cm['key']['train_sha256']='wrong';save_json(cache/'complete.json',cm);m['cache_sha256']=sha256(cache/'complete.json');save_json(folder/'complete.json',m)
            with self.assertRaises(AssertionError):r.checkpoint(folder)


if __name__=='__main__':unittest.main()
