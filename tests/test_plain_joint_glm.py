"""E20 synthetic statistical/CSR/offset/scoping/resume tests; no competition fitting."""
import inspect,json,tempfile,unittest,threading
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack,nullcontext
import numpy as np,pandas as pd,joblib
from scipy import sparse
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from src.common import ROOT,sha256,save_json
from src.plain_joint_glm import *
from src.glm_initialized_lightgbm import fit_glm,probability,GLM_CONFIGS
from src.per_value_hierarchical_te import prepare,CATEGORICAL
from src.digit_key_target_encoder import crossfit_encode,FEATURE_NAMES,SOURCE_COLUMNS
from tests.test_per_value_hierarchical_te import frame
from tests.test_glm_initialized_lightgbm import init_score_probe


def raw_frame(n=150):
    x=frame(n)
    for c in LOG_COLUMNS:x[c]=np.abs(x[c])
    return x


class EncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=raw_frame();cls.b=raw_frame(30);cls.y=(np.arange(150)%3==0).astype(np.uint8);cls.ti=np.arange(150);cls.vi=np.arange(1000,1030);cls.prepared={m:crossfit(cls.a,cls.y,cls.b,cls.ti,cls.vi,m,reference_indices=cls.ti) for m in [20,50]}
    def test_registry_no_aliases_or_crosses(self):
        self.assertEqual(len(REGISTRY),len(ORIGINAL)+6*len(SOURCE_COLUMNS));self.assertEqual(len(NAMES),len(set(NAMES)));self.assertEqual(len(JOINT_NAMES),len(NUMERIC)+6*len(SOURCE_COLUMNS));self.assertTrue(all(r['source'] in ORIGINAL for r in REGISTRY))
    def test_exact_float64_no_rounding(self):
        x=raw_frame(3);x.amount_usd=[1,np.nextafter(1.,2.),1.000001];self.assertEqual(keys(x).value__amount_usd.nunique(),3)
    def test_keys_legacy_parity(self):
        k=keys(self.a);old=make_keys(self.a)
        for c in SOURCE_COLUMNS:
            for kind in ['integer','tenths','cents']:np.testing.assert_array_equal(k[f'digit__{c}__{kind}'],old[f'{c}__{kind}'])
    def test_key_boundaries_signed_zero_leading(self):
        x=raw_frame(6);x.amount_usd=[-123.4,-.01,0.,8.,12.,9.9999999999];k=keys(x);self.assertEqual(k.digit__amount_usd__leading1.tolist(),[(-1,3,1),(-1,1,1),(0,1,0),(1,1,8),(1,2,1),(1,2,1)]);np.testing.assert_array_equal(k.digit__amount_usd__coarse,np.floor(x.amount_usd/10));self.assertEqual(k.digit__amount_usd__integer.iloc[-1],10)
    def test_nonfinite_extra_target_and_ID_rejected(self):
        for x in [self.a.assign(id=range(len(self.a))),self.a.assign(is_fraud=self.y),self.a[ORIGINAL[::-1]],self.a.assign(amount_usd=np.inf)]:
            with self.assertRaises(ValueError):keys(x)
    def test_cf_18_legacy_groups_exact(self):
        legacy,*_=crossfit_encode(self.a,self.y,self.b,self.ti,self.vi);a=self.prepared[20][0]
        for j,n in enumerate(FEATURE_NAMES):
            source,kind=n[len('digit_te__'):].rsplit('__',1);np.testing.assert_array_equal(a[:,NAMES.index(f'digit__{source}__{kind}')],legacy[:,j])
    def test_smoothing20_50_isolation_and_formula(self):
        a,b=[self.prepared[m][2] for m in [20,50]];self.assertEqual(a.smoothing,20);self.assertEqual(b.smoothing,50);name=NAMES[0]
        for encoder,m in [(a,20),(b,50)]:
            t=encoder.tables[name];np.testing.assert_allclose(t.rate,(t.positive+m*self.y.mean())/(t['count']+m))
        self.assertGreater(np.max(np.abs(self.prepared[20][0]-self.prepared[50][0])),0)
    def test_unseen_prior(self):
        enc=self.prepared[50][2];x=self.b.copy();x.amount_usd=1e8;p=enc.transform(x);np.testing.assert_array_equal(p[:,NAMES.index('value__amount_usd')],np.full(len(x),self.y.mean()))
    def test_complement_priors_held_label_exclusion(self):
        folds=list(StratifiedKFold(5,shuffle=True,random_state=731).split(np.zeros(len(self.y)),self.y));y=self.y.copy();held=folds[0][1];y[held]=1-y[held];changed=crossfit(self.a,y,self.b,self.ti,self.vi,50,folds=folds,reference_indices=self.ti);np.testing.assert_array_equal(changed[0][held],self.prepared[50][0][held])
        for row,(fit,held) in zip(self.prepared[50][4]['folds'],folds):self.assertEqual(row['prior'],self.y[fit].mean())
    def test_no_validation_y_API(self):
        self.assertNotIn('validation_y',inspect.signature(crossfit).parameters);self.assertEqual(list(inspect.signature(WideEncoder.transform).parameters),['self','raw']);self.assertFalse(self.prepared[20][4]['validation_labels_available_to_encoder'])
    def test_row_order_invariance_frozen_reference(self):
        perm=np.random.default_rng(4).permutation(len(self.a));q=crossfit(self.a.iloc[perm],self.y[perm],self.b,self.ti[perm],self.vi,20,reference_indices=self.ti);np.testing.assert_array_equal(q[0][np.argsort(perm)],self.prepared[20][0]);np.testing.assert_array_equal(q[1],self.prepared[20][1])
    def test_wrong_populations_rejected(self):
        for ti,vi,ref in [(np.zeros(len(self.a),int),self.vi,None),(self.ti,self.ti[:30],None),(self.ti,self.vi,self.ti[::-1][:-1])]:
            with self.assertRaises(ValueError):crossfit(self.a,self.y,self.b,ti,vi,20,reference_indices=ref)
    def test_save_reload_encoder(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'encoder';joblib.dump(self.prepared[50][2],p);np.testing.assert_array_equal(joblib.load(p).transform(self.b),self.prepared[50][1])


class GLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=raw_frame();cls.valid=raw_frame(30);cls.y=(np.arange(150)%3==0).astype(np.uint8);cls.ta,cls.tb,*_=crossfit(cls.raw,cls.y,cls.valid,np.arange(150),np.arange(1000,1030),50);cls.designs={a:SparseDesign(a).fit(cls.raw,cls.ta) for a in ARMS}
    def test_C_L2_solver_frozen(self):
        for arm in ARMS:
            p=model_parameters(arm);self.assertEqual(p['C'],.01 if arm in ['G4','G5'] else .3);self.assertEqual(p['max_iter'],3000);self.assertEqual(p['tol'],1e-6);self.assertEqual(p['solver'],'lbfgs')
    def test_raw_vs_log1p(self):
        raw=self.designs['G2'];log=self.designs['G3'];np.testing.assert_allclose(raw.numeric.mean_,self.raw[NUMERIC].mean());expected=self.raw[NUMERIC].copy()
        for c in LOG_COLUMNS:expected[c]=np.log1p(expected[c])
        np.testing.assert_allclose(log.numeric.mean_,expected.mean());self.assertEqual(raw.transform(self.raw,self.ta).shape,log.transform(self.raw,self.ta).shape)
    def test_invalid_log1p_no_clip(self):
        for value in [-1.,-2.]:
            x=self.raw.copy();x.loc[0,'amount_usd']=value
            with self.assertRaisesRegex(ValueError,'protocol_conflict'):SparseDesign('G3').fit(x,self.ta)
        x=self.raw.copy();x.loc[0,'amount_usd']=-.2;d=SparseDesign('G3').fit(x,self.ta);self.assertAlmostEqual(d.numeric_values(x)[0,0],np.log1p(-.2))
    def test_scalers_OHE_train_only(self):
        d=self.designs['G2'];before=d.metadata();x=self.valid.copy();x[CATEGORICAL[0]]='unseen';x.amount_usd=1e6;d.transform(x,self.tb);self.assertEqual(before,d.metadata());self.assertNotIn('unseen',d.ohe.categories_[0]);np.testing.assert_allclose(d.te.mean_,te_logit(self.ta).mean(axis=0))
    def test_G4_G5_exact_base_and_only_G5_adds(self):
        a=self.designs['G4'].transform(self.raw,self.ta);b=self.designs['G5'].transform(self.raw,self.ta);self.assertEqual((a!=b[:,:a.shape[1]]).nnz,0);self.assertGreater(b.shape[1],a.shape[1]);self.assertIsNone(self.designs['G4'].joint)
    def test_all_CSR_float64_finite(self):
        for d in self.designs.values():
            x=d.transform(self.raw,self.ta);self.assertTrue(sparse.isspmatrix_csr(x));self.assertEqual(x.dtype,np.float64);self.assertEqual(x.shape[1],len(d.names));self.assertTrue(np.isfinite(x.data).all())
    def test_G5_min5_trainonly_vocab_and_unknown(self):
        d=self.designs['G5'];self.assertEqual(d.joint.min_frequency,5);self.assertEqual(d.joint.handle_unknown,'ignore');x=self.valid.copy();x.amount_usd=1e8;before=[a.copy() for a in d.joint.categories_];d.transform(x,self.tb);self.assertTrue(all(np.array_equal(a,b) for a,b in zip(before,d.joint.categories_)));self.assertTrue(any(n>0 for n in d.metadata()['joint']['rare_category_counts']))
    def test_chunked_CSR_exact_all_arms(self):
        for d in self.designs.values():
            old=d._transform_chunk(self.raw,self.ta);new=d.transform(self.raw,self.ta);np.testing.assert_array_equal(new.data,old.data);np.testing.assert_array_equal(new.indices,old.indices);np.testing.assert_array_equal(new.indptr,old.indptr)
    def test_chunked_CSR_multichunk_unknown_no_full_hstack(self):
        d=self.designs['G5'];raw=pd.concat([self.valid]*701,ignore_index=True);te=np.tile(self.tb,(701,1));raw.loc[12000:13000,CATEGORICAL[0]]='unseen';expected=d._transform_chunk(raw,te);sizes=[];original=d._transform_chunk
        def chunk(a,b,check=lambda:None):sizes.append(len(a));return original(a,b,check)
        with patch.object(d,'_transform_chunk',side_effect=chunk):actual=d.transform(raw,te)
        self.assertGreater(len(sizes),1);self.assertLessEqual(max(sizes),10000);np.testing.assert_array_equal(actual.data,expected.data);np.testing.assert_array_equal(actual.indices,expected.indices);np.testing.assert_array_equal(actual.indptr,expected.indptr)
    def test_chunked_CSR_buffer_bound_and_guards(self):
        d=self.designs['G5'];calls=[];x=d.transform(self.raw,self.ta,lambda:calls.append(True));self.assertGreater(len(calls),2);self.assertEqual(x.indptr[-1],x.nnz);self.assertTrue(x.has_sorted_indices)
    def test_fit_finite_converged_and_serialization(self):
        from threadpoolctl import threadpool_limits
        for arm in ['G3','G5']:
            d=self.designs[arm];a=d.transform(self.raw,self.ta);b=d.transform(self.valid,self.tb)
            with threadpool_limits(2):model,fit=fit_glm(a,self.y,model_parameters(arm))
            self.assertTrue(fit['converged']);z=model.decision_function(b);self.assertTrue(np.isfinite(z).all());self.assertEqual(model.l1_ratio,0.)
            with tempfile.TemporaryDirectory() as t:
                path=Path(t)/'glm';joblib.dump((d,model),path);ld,lm=joblib.load(path);np.testing.assert_array_equal(z,lm.decision_function(ld.transform(self.valid,self.tb)))
    def test_nonconvergence_not_promoted(self):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(2):m,f=fit_glm(self.designs['G5'].transform(self.raw,self.ta),self.y,dict(model_parameters('G5'),max_iter=1))
        self.assertFalse(f['converged']);self.assertIsNone(select_glm([dict(arm='G5',roc_auc=.99,converged=False)]))
    def test_roundtrip_TE_schema_nonfinite(self):
        for a in [self.ta[:,:-1],self.ta*np.nan,self.ta*0+2]:
            with self.assertRaises(ValueError):SparseDesign('G2').fit(self.raw,a)


class ProtocolTests(unittest.TestCase):
    def test_selection_highest_AUC_simpler_tie_not_AP(self):
        rows=[dict(arm='G1',roc_auc=.95,average_precision=.1,converged=True),dict(arm='G5',roc_auc=.95005,average_precision=.9,converged=True)];self.assertEqual(select_glm(rows),'G1');rows[1]['roc_auc']=.951;self.assertEqual(select_glm(rows),'G5');rows[1]['converged']=False;self.assertEqual(select_glm(rows),'G1')
    def test_fixed_E20_R_GLM_not_booster(self):
        a=np.array([0,.01,.9,1]);g=np.array([1e-10,.8,.4,1-1e-10]);np.testing.assert_array_equal(fixed_ensemble(a,g),expit(.75*te_logit(a)+.25*te_logit(g)));self.assertGreater(np.max(np.abs(fixed_ensemble(a,g)-(.75*a+.25*g))),.01)
    def test_bad_blend_rejected(self):
        with self.assertRaises(ValueError):fixed_ensemble([.1],[.2,.3])
        with self.assertRaises(ValueError):fixed_ensemble([np.nan],[.2])
    def test_E18_native_init_eval_save_reload(self):self.assertTrue(init_score_probe()['passed'])
    def test_resource_guards(self):
        from scripts import run_plain_joint_glm as r
        self.assertIsNone(r.memory_reason(dict(available_ram_bytes=r.START,rss_bytes=100),True));self.assertIsNotNone(r.memory_reason(dict(available_ram_bytes=r.START-1,rss_bytes=100),True));self.assertIsNotNone(r.memory_reason(dict(available_ram_bytes=r.MIN-1,rss_bytes=100)));self.assertIsNotNone(r.memory_reason(dict(available_ram_bytes=10*r.MIN,rss_bytes=r.RSS+1)))
    def test_skip_complete_before_RAM_guard(self):
        from scripts import run_plain_joint_glm as r
        with patch.object(r,'verify'),patch.object(r,'ledger',return_value=[dict(fit_id='done',status='complete',folder='done')]),patch.object(r,'checkpoint',return_value=dict(rounds=30)),patch.object(r,'memory_reason',side_effect=AssertionError('Skip first')),patch.object(r,'supervise_pilot',side_effect=AssertionError('No worker')):self.assertEqual(r.execute(dict(fit_id='done'))[0],dict(rounds=30))
    def test_RAM_block_no_fit(self):
        from scripts import run_plain_joint_glm as r
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'verify'),patch.object(r,'ledger',return_value=[]),patch.object(r,'consumed',return_value=0),patch.object(r,'sample',return_value=dict(available_ram_bytes=1,rss_bytes=10)),patch.object(r,'supervise_pilot',side_effect=AssertionError('No worker')):
            self.assertEqual(r.execute(dict(fit_id='blocked')),(None,None));self.assertEqual(r.read(Path(t)/'run_state.json')['status'],'code_ready_training_pending')
    def test_report_CLI_does_not_run_preflight(self):
        from scripts import run_plain_joint_glm as r
        with patch.object(r,'Lock',return_value=nullcontext()),patch.object(r,'run',side_effect=AssertionError('No train')),patch.object(r,'preflight',side_effect=AssertionError('No tests')),patch.object(r,'report') as rp:r.main(['--report']);rp.assert_called_once()
    def test_corrupt_hash_rejected(self):
        from scripts import run_plain_joint_glm as r
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a';p.write_bytes(b'abc');h=sha256(p);r.checked(p,h);p.write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):r.checked(p,h)
    def test_cache_wrong_smoothing_scope_rejected(self):
        from scripts import run_plain_joint_glm as r
        with tempfile.TemporaryDirectory() as t,ExitStack() as stack:
            out=Path(t);proto=out/'protocol.json';save_json(proto,dict(inputs={'data/raw/train.csv':'rawhash'}));folder=out/'encoding/seed42_fold1_inner_m50';folder.mkdir(parents=True);save_json(folder/'complete.json',dict(identity=dict(smoothing=20)))
            for n,v in [('OUT',out),('PROTOCOL',proto)]:stack.enter_context(patch.object(r,n,v))
            stack.enter_context(patch.object(r,'cv_splits',return_value=dict(inner_train_1=np.arange(10),inner_valid_1=np.arange(20,25))))
            with self.assertRaises(AssertionError):r.phase_cache(dict(recipe='G2',seed=42,fold=1,phase='inner'),lambda:None)


class WorkerTests(unittest.TestCase):
    def test_synthetic_inner_GLM_booster_checkpoint_and_fresh_parity(self):self.exercise('inner')
    def test_synthetic_outer_GLM_fixed_booster_no_V_labels(self):self.exercise('outer')
    def test_full_design_probe_never_fits_estimator(self):self.exercise('outer',probe_only=True)
    def exercise(self,phase,probe_only=False):
        from scripts import run_plain_joint_glm as r
        from src.common import fit_schema
        rng=np.random.default_rng(31);raw=raw_frame(200);valid=raw_frame(50);y=rng.integers(0,2,200,dtype=np.uint8);v=rng.integers(0,2,50,dtype=np.uint8);ti=np.arange(200);vi=np.arange(1000,1050);ta,tb,enc,diag,proof,assign=crossfit(raw,y,valid,ti,vi,50,reference_indices=ti);tx,vx,treeencoder,*_=prepare(raw,y,valid,ti,vi,'C0',reference_indices=ti)
        for c in CATEGORICAL:tx[c]=raw[c].to_numpy();vx[c]=valid[c].to_numpy()
        params=json.loads((ROOT/'configs/experiment10_digit_te_protocol.json').read_text(encoding='utf8'))['parameters']
        with tempfile.TemporaryDirectory() as t,ExitStack() as stack:
            root=Path(t);out=root/'e20';out.mkdir();proto=out/'protocol.json';save_json(proto,dict(booster_parameters=params));cache=out/'encoding';cache.mkdir();tree=root/'tree';tree.mkdir();schema=fit_schema(tx)
            for n,obj in [('encoder.joblib',enc),('raw_probe.joblib',valid)]:joblib.dump(obj,cache/n)
            save_json(cache/'integrity.json',proof);save_json(cache/'complete.json',dict(identity=dict(protocol=sha256(proto),smoothing=50,training_hash=index_hash(ti),validation_hash=index_hash(vi)),files={n:sha256(cache/n) for n in ['encoder.joblib','raw_probe.joblib','integrity.json']}))
            joblib.dump((tx,vx,y,v if phase=='inner' else None),tree/'data.joblib');joblib.dump(treeencoder,tree/'encoder.joblib');save_json(tree/'schema.json',schema);save_json(tree/'complete.json',dict(fixture=True));save_json(out/'reference_verification.json',{f'B2_42_1_{phase}':dict(cache='tree',cache_sha256=sha256(tree/'complete.json'))})
            def watchdog(j,f,stop):stop.wait(90)
            for n,val in [('ROOT',root),('OUT',out),('PROTOCOL',proto)]:stack.enter_context(patch.object(r,n,val))
            stack.enter_context(patch.object(r,'verify',return_value=dict(booster_parameters=params)));stack.enter_context(patch.object(r,'worker_watchdog',side_effect=watchdog));stack.enter_context(patch.object(r,'memory_reason',return_value=None));stack.enter_context(patch.object(r,'cv_splits',return_value={f'{phase}_train_1':ti,f'{phase}_valid_1':vi}));stack.enter_context(patch.object(r,'phase_cache',return_value=(raw,valid,y,v if phase=='inner' else None,ta,tb,cache)))
            gf=out/'fits/glm';gf.mkdir(parents=True);base=dict(arm='GLM',recipe='G2',seed=42,fold=1,phase=phase,fit_id='syntheticGLM',folder=str(gf),protocol_sha256=sha256(proto))
            if probe_only:
                base['matrix_probe_only']=True;save_json(gf/'job.json',base)
                with patch.object(r,'fit_glm',side_effect=AssertionError('Memory probe cannot fit a learner')):r.worker(gf/'job.json')
                m=r.read(gf/'complete.json');self.assertTrue(m['memory_probe'] and m['matrix_parity']);self.assertEqual(m['estimator_fits'],0);self.assertFalse((gf/'estimator_fit_started.json').exists());self.assertFalse((gf/'glm.joblib').exists());return
            save_json(gf/'job.json',base);r.worker(gf/'job.json');gm=r.checkpoint(gf);self.assertTrue(gm['converged']);self.assertLessEqual(gm['reload_margin_error'],1e-12)
            bf=out/'fits/booster';bf.mkdir();job=dict(base,arm='GB',folder=str(bf),fit_id='syntheticGB',glm_folder=str(gf.relative_to(root)),rounds=11);save_json(bf/'job.json',job);r.worker(bf/'job.json');bm=r.checkpoint(bf);self.assertTrue(bm['converged']);self.assertLessEqual(bm['reload_margin_error'],1e-12);self.assertEqual(bm['validation_labels_available'],phase=='inner');self.assertFalse(bm['outer_eval_set_used']);self.assertEqual(bm['parameters'],params)
            if phase=='outer':self.assertEqual(bm['rounds'],11);self.assertEqual(bm['complexity']['tree_count'],11)
            else:self.assertTrue(r.read(bf/'native_eval_parity.json')['passed'])
            (bf/'prediction.npy').write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):r.checkpoint(bf)


class RecoveryTests(unittest.TestCase):
    def test_run_reuses_frozen_selection_without_screening(self):
        from scripts import run_plain_joint_glm as r
        with tempfile.TemporaryDirectory() as t,ExitStack() as stack:
            out=Path(t);save_json(out/'selected_glm.json',{});save_json(out/'booster_screening_decision.json',{});stack.enter_context(patch.object(r,'OUT',out));stack.enter_context(patch.object(r,'preflight',return_value=True));rs=stack.enter_context(patch.object(r,'resume_selection',return_value='G5'));stack.enter_context(patch.object(r,'persist_pending_queue',return_value=[dict(arm='GLM')]));stack.enter_context(patch.object(r,'memory_probe',return_value=False))
            for n in ['screening','booster_pilot','stage']:stack.enter_context(patch.object(r,n,side_effect=AssertionError('Recovery must not rescreen or train before probe')))
            r.run();rs.assert_called_once()
    def test_pending_queue_uses_matching_inner_rounds(self):
        from scripts import run_plain_joint_glm as r
        rows=[]
        for f,phases in [(1,['inner','outer']),(2,['inner'])]:
            for phase in phases:
                for arm in ['GLM','GB']:rows.append(dict(fit_id=f'{arm}_G5_seed42_fold{f}_{phase}',status='complete',folder=f'{arm}_fold{f}_{phase}'))
        rows.append(dict(fit_id='GLM_G5_seed42_fold2_outer',status='interrupted',folder='blocked',estimator_started=False))
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)),patch.object(r,'ledger',return_value=rows),patch.object(r,'checkpoint',side_effect=lambda p:dict(rounds=28 if 'fold2' in str(p) else 500)):
            save_json(Path(t)/'selected_glm.json',dict(recipe='G5'));q=r.persist_pending_queue();self.assertEqual(len(q),18);self.assertEqual(q[0]['fit_id'],'GLM_G5_seed42_fold2_outer');self.assertEqual(q[0]['prior_attempts'],1);self.assertEqual(q[1]['rounds'],28);self.assertEqual(q[1]['rounds_source'],'GB_G5_seed42_fold2_inner')
    def test_headroom_measurement_only_restricts_G5_outer(self):
        from scripts import run_plain_joint_glm as r
        with tempfile.TemporaryDirectory() as t,patch.object(r,'OUT',Path(t)):
            save_json(Path(t)/'full_matrix_memory_probe.json',dict(passed=True,recommended_start_available_bytes=5*1024**3));probe=dict(available_ram_bytes=4*1024**3,rss_bytes=100);self.assertIsNotNone(r.headroom_reason(dict(arm='GLM',recipe='G5',phase='outer'),probe));self.assertIsNone(r.headroom_reason(dict(arm='GB',recipe='G5',phase='outer'),probe));self.assertIsNotNone(r.memory_reason(dict(available_ram_bytes=r.MIN-1,rss_bytes=100)))
    def test_CSR_backing_capacity_measured(self):
        from scripts import run_plain_joint_glm as r
        data=np.empty(100,np.float64);data[:2]=[1,2];indices=np.empty(100,np.int32);indices[:2]=[0,1];x=sparse.csr_matrix((data[:2],indices[:2],np.array([0,2],np.int32)),shape=(1,2));m=r.csr_storage(x);self.assertGreaterEqual(m['backing_buffer_bytes'],m['bytes']);self.assertEqual(m['nnz'],2);self.assertEqual(m['dtype'],'float64')


if __name__=='__main__':unittest.main()
