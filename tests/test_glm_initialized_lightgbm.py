"""E18 synthetic correctness, no competition model training."""
import json,unittest,tempfile,inspect
from pathlib import Path
from unittest.mock import patch
import joblib,numpy as np,pandas as pd,lightgbm as lgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from src.common import ROOT,fit_schema,transform
from src.glm_initialized_lightgbm import *
from src.per_value_hierarchical_te import prepare
from src.digit_key_target_encoder import crossfit_encode


def raw_frame(n=120):
    rng=np.random.default_rng(18);d={c:rng.normal(2,3,n) for c in NUMERIC}
    d.update({c:np.where(np.arange(n)%3,'a','b') for c in CATEGORICAL});d.update({c:(np.arange(n)%2).astype(bool) for c in BOOLEAN})
    return pd.DataFrame(d)[ORIGINAL]


def design_frame(n=120):
    x=raw_frame(n);rng=np.random.default_rng(11)
    for c in FEATURE_NAMES:x[c]=rng.uniform(.005,.15,n)
    return x[FEATURES]


_PROBE=None
def init_score_probe():
    global _PROBE
    if _PROBE is not None:return _PROBE
    rng=np.random.default_rng(18);x=rng.normal(size=(500,5));z=-1.7+1.3*x[:,0]-.7*x[:,1];y=rng.binomial(1,expit(z+.6*x[:,2]));a,b=x[:350],x[350:];za,zb=z[:350],z[350:];ya,yb=y[:350],y[350:]
    captured=[];history={};params=dict(objective='binary',metric='auc',n_estimators=25,learning_rate=.05,num_leaves=4,max_depth=2,min_child_samples=10,max_bin=127,n_jobs=2,deterministic=True,force_col_wise=True,verbosity=-1,random_state=42)
    def capture(labels,pred):captured.append(pred.copy());return 'native_logloss',float(log_loss(labels,pred,labels=[0,1])),False
    with threadpool_limits(limits=2):
        model=lgb.LGBMClassifier(**params).fit(a,ya,init_score=za,eval_X=b,eval_y=yb,eval_init_score=[zb],eval_metric=capture,callbacks=[lgb.record_evaluation(history)])
        raw=model.booster_.predict(b,raw_score=True,num_threads=2);explicit=expit(zb+raw);error=float(np.max(np.abs(explicit-captured[-1])))
        native_auc=next(iter(history.values()))['auc'][-1];native_loss=next(iter(history.values()))['native_logloss'][-1]
        assert error<1e-12 and abs(native_auc-roc_auc_score(yb,explicit))<1e-12 and abs(native_loss-log_loss(yb,explicit))<1e-12
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'booster.txt';model.booster_.save_model(str(p));loaded=lgb.Booster(model_file=str(p));q=expit(zb+loaded.predict(b,raw_score=True,num_threads=2));reload_error=float(np.max(np.abs(q-explicit)));assert reload_error<1e-12
        missing=float(np.max(np.abs(expit(raw)-explicit)));double=float(np.max(np.abs(expit(2*zb+raw)-explicit)));assert missing>1e-3 and double>1e-3
        zero=lgb.LGBMClassifier(**dict(params,n_estimators=3)).fit(a,ya,init_score=np.zeros(len(a)))
        offset=lgb.LGBMClassifier(**dict(params,n_estimators=3)).fit(a,ya,init_score=za)
        effect=float(np.max(np.abs(zero.booster_.predict(b,raw_score=True,num_threads=2)-offset.booster_.predict(b,raw_score=True,num_threads=2))));assert effect>1e-4
    _PROBE=dict(passed=True,lightgbm_version=lgb.__version__,native_prediction_max_error=error,native_auc_error=abs(native_auc-roc_auc_score(yb,explicit)),native_logloss_error=abs(native_loss-log_loss(yb,explicit)),reload_max_error=reload_error,
        missing_glm_error=missing,double_glm_error=double,training_init_score_changes_correction=effect,formula='sigmoid(GLM decision_function + raw tree correction)',synthetic_rows=500,synthetic_booster_fits=3,main_estimator_fits=0)
    return _PROBE


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=design_frame();cls.y=(np.arange(len(cls.x))%3==0).astype(int);cls.design=Design('B2').fit(cls.x)
        with threadpool_limits(limits=2):cls.model,cls.fit=fit_glm(cls.design.transform(cls.x),cls.y,GLM_CONFIGS['B2'])
    def test_exact42_features(self):self.assertEqual(len(FEATURES),42);self.assertEqual(len(set(FEATURES)),42)
    def test_train_only_scalers(self):
        np.testing.assert_allclose(self.design.numeric.mean_,self.x[NUMERIC].mean());np.testing.assert_allclose(self.design.te.mean_,te_logit(self.x[FEATURE_NAMES]).mean(axis=0))
        b=self.x.copy();b[NUMERIC]=9999;before=self.design.numeric.mean_.copy();self.design.transform(b);np.testing.assert_array_equal(before,self.design.numeric.mean_)
    def test_train_only_ohe_unknown(self):
        x=self.x.copy();x[CATEGORICAL[0]]='unseen';before=[a.copy() for a in self.design.ohe.categories_];m=self.design.transform(x)
        self.assertEqual(m.shape[1],len(self.design.names));self.assertNotIn('unseen',self.design.ohe.categories_[0]);self.assertTrue(all(np.array_equal(a,b) for a,b in zip(before,self.design.ohe.categories_)))
    def test_no_validation_labels_api(self):
        self.assertEqual(list(inspect.signature(Design.fit).parameters),['self','x']);self.assertEqual(list(inspect.signature(Design.transform).parameters),['self','x'])
    def test_raw_scaling_not_log(self):
        self.assertTrue((self.x[NUMERIC]<0).any().any());np.testing.assert_allclose(self.design.numeric.transform(self.x[NUMERIC].to_numpy()),(self.x[NUMERIC].to_numpy()-self.design.numeric.mean_)/self.design.numeric.scale_)
    def test_te_logit_clipping(self):
        x=te_logit([0,1,1e-12,1-1e-12,.5]);self.assertTrue(np.isfinite(x).all());self.assertEqual(x[0],x[2]);self.assertEqual(x[1],x[3]);self.assertEqual(x[4],0.)
        for a in [[np.nan],[np.inf],[-.1],[1.1]]:
            with self.assertRaises(ValueError):te_logit(a)
    def test_flags_binary(self):
        x=self.x.copy();x[BOOLEAN[0]]=2
        with self.assertRaises(ValueError):self.design.transform(x)
    def test_schema_rejects_target_id(self):
        for x in [self.x.assign(is_fraud=self.y),self.x.assign(id=range(len(self.x))),self.x[FEATURES[::-1]]]:
            with self.assertRaises(ValueError):self.design.transform(x)
    def test_sparse_float64(self):
        a=self.design.transform(self.x);self.assertEqual(a.format,'csr');self.assertEqual(a.dtype,np.float64);self.assertEqual(matrix_info(a)['columns'],a.shape[1]);self.assertTrue(np.isfinite(a.data).all())
    def test_B1_no_TE(self):
        d=Design('B1').fit(self.x[ORIGINAL]);a=d.transform(self.x[ORIGINAL]);self.assertIsNone(d.te);self.assertEqual(a.shape[1]+18,self.design.transform(self.x).shape[1])
    def test_glm_convergence_and_margin(self):
        self.assertTrue(self.fit['converged']);self.assertLess(self.fit['n_iter'],1000);a=self.design.transform(self.x);np.testing.assert_allclose(probability(self.model.decision_function(a)),self.model.predict_proba(a)[:,1],atol=1e-15)
    def test_nonconvergence_recorded(self):
        with threadpool_limits(limits=2):m,d=fit_glm(self.design.transform(self.x),self.y,dict(GLM_CONFIGS['B2'],max_iter=1))
        self.assertFalse(d['converged']);self.assertEqual(d['status'],'convergence_inconclusive');self.assertTrue(d['warnings'])
    def test_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'glm.joblib';joblib.dump((self.design,self.model),p);d,m=joblib.load(p);np.testing.assert_array_equal(m.decision_function(d.transform(self.x)),self.model.decision_function(self.design.transform(self.x)))
    def test_coefficients_and_blocks(self):
        a=self.design.transform(self.x);d=coefficient_diagnostics(self.model,self.design,a);self.assertEqual(len(d['coefficients']),a.shape[1]);self.assertEqual(set(d['training_block_contributions']),{'numeric','boolean','te_logit','categorical'})
    def test_legacy_feature_parity_and_priors(self):
        raw=self.x[ORIGINAL];v=raw.iloc[:20].copy();v.index=np.arange(1000,1020);ti=np.random.default_rng(42).permutation(len(raw));a=raw.iloc[ti];y=self.y[ti]
        expected,valid,_,proof,assigned=crossfit_encode(a,y,v,ti,np.arange(1000,1020));tx,vx,encoder,_,info,new=prepare(a,y,v,ti,np.arange(1000,1020),'C0',reference_indices=ti)
        np.testing.assert_array_equal(tx[FEATURE_NAMES],expected);np.testing.assert_array_equal(vx[FEATURE_NAMES],valid);np.testing.assert_array_equal(new,assigned);self.assertFalse(info['validation_labels_available_to_encoder'])
        for r in proof['encoder_folds']:self.assertAlmostEqual(r['prior'],y[assigned!=r['encoding_fold']].mean())
    def test_held_label_perturbation(self):
        from sklearn.model_selection import StratifiedKFold
        raw=self.x[ORIGINAL];v=raw.iloc[:20].copy();ti=np.arange(len(raw));vi=np.arange(1000,1020);folds=list(StratifiedKFold(5,shuffle=True,random_state=731).split(ti,self.y));changed=self.y.copy();held=folds[0][1];changed[held]=1-changed[held]
        a=prepare(raw,self.y,v,ti,vi,'C0',folds=folds)[0];b=prepare(raw,changed,v,ti,vi,'C0',folds=folds)[0];np.testing.assert_array_equal(a.iloc[held,24:],b.iloc[held,24:])
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):prepare(self.x[ORIGINAL],self.y,self.x[ORIGINAL].iloc[:10],np.arange(120),np.arange(10),'C0')


class MarginTests(unittest.TestCase):
    def test_installed_lightgbm_semantics(self):self.assertTrue(init_score_probe()['passed'])
    def test_zero_correction(self):
        z=np.array([-5.,0.,2.]);f,p=reconstruct(z,np.zeros(3));np.testing.assert_array_equal(f,z);np.testing.assert_array_equal(p,expit(z))
    def test_exact_R18_logit_blend(self):
        a=np.array([0,.2,.9,1]);z=np.array([-4.,-2.,1.,5.]);np.testing.assert_allclose(blend(a,z),expit(.5*te_logit(a)+.5*z),atol=0,rtol=0)
    def test_margin_shapes_and_finite(self):
        with self.assertRaises(ValueError):reconstruct(np.ones(2),np.ones(3))
        with self.assertRaises(ValueError):probability([np.nan])
        with self.assertRaises(ValueError):blend(np.ones(2),np.ones(3))
    def test_diagnostics_conditional_distributions(self):
        z=np.array([-2.,-1.,1.,2.]);d=np.array([.1,-.2,.3,.1]);y=np.array([0,0,1,1]);r=correction_diagnostics(z,d,y);self.assertEqual(r['final_margin_auc'],1.);self.assertEqual(r['glm']['by_class']['1']['rows'],2)


class WorkerLifecycleTests(unittest.TestCase):
    def test_real_synthetic_worker_checkpoints_inner_outer(self):
        """Run the actual worker on tiny synthetic frames, using the actual serializer/checkpoint validator."""
        import threading
        from src.common import sha256,save_json
        from src.digit_key_target_encoder import index_hash
        import scripts.run_glm_initialized_lightgbm as r
        raw=raw_frame(160);train=raw.iloc[:120];valid=raw.iloc[120:];y=(np.arange(120)%3==0).astype(np.uint8);vy=(np.arange(120,160)%3==0).astype(np.uint8);ti=np.arange(120);vi=np.arange(120,160)
        tx,vx,encoder,_,proof,assigned=prepare(train,y,valid,ti,vi,'C0',reference_indices=ti)
        params=json.loads((ROOT/'configs/experiment10_digit_te_protocol.json').read_text(encoding='utf8'))['parameters'];p={'booster_parameters':params}
        def watchdog(job,folder,stop):
            while not stop.wait(.01):pass
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'out';(out/'fits').mkdir(parents=True);protocol=out/'protocol.json';protocol.write_text('{}');split={f'{phase}_{role}_1':a for phase in ['inner','outer'] for role,a in [('train',ti),('valid',vi)]}
            for phase in ['inner','outer']:
                cache=out/'encoding'/phase;cache.mkdir(parents=True);joblib.dump(encoder,cache/'encoder.joblib');joblib.dump(valid,cache/'raw_probe.joblib');save_json(cache/'schema.json',encoder.schema);np.save(cache/'encoder_folds.npy',assigned)
                key=dict(training_index_sha256=index_hash(ti),validation_index_sha256=index_hash(vi));save_json(cache/'integrity.json',dict(proof,validation_labels_stored=phase=='inner'));save_json(cache/'complete.json',dict(key=key,files={n:sha256(cache/n) for n in ['schema.json','encoder_folds.npy','integrity.json']}))
            def cache_phase(job,check):return tx,vx,y,vy if job['phase']=='inner' else None,out/'encoding'/job['phase']
            with patch.object(r,'ROOT',root),patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',protocol),patch.object(r,'verify',return_value=p),patch.object(r,'cv_splits',return_value=split),patch.object(r,'phase_cache',side_effect=cache_phase),patch.object(r,'worker_watchdog',side_effect=watchdog),patch.object(r,'memory_reason',return_value=None):
                inner_rounds=None
                for phase,arm in [('inner','B1'),('inner','B2'),('inner','B3'),('outer','B2'),('outer','B3')]:
                    folder=out/'fits'/f'{arm}_{phase}';folder.mkdir();job=dict(fit_id=f'{arm}_{phase}',folder=str(folder),arm=arm,phase=phase,seed=42,fold=1,protocol_sha256=sha256(protocol))
                    if arm=='B3':job['glm_folder']=str((out/'fits'/f'B2_{phase}').relative_to(root))
                    if phase=='outer' and arm=='B3':job['rounds']=inner_rounds
                    save_json(folder/'job.json',job);r.worker(folder/'job.json');m=r.check_checkpoint(folder);self.assertLessEqual(m['reload_margin_max_error'],1e-12)
                    self.assertEqual(m['validation_labels_available'],phase=='inner')
                    if arm=='B3' and phase=='inner':inner_rounds=m['rounds'];self.assertTrue(m['converged']);self.assertTrue(r.read(folder/'correction_diagnostics.json')['native_eval_matches_explicit'])
                    if arm=='B3' and phase=='outer':self.assertEqual(m['complexity']['tree_count'],inner_rounds);self.assertFalse(m['outer_eval_set_used'])


class OperationalTests(unittest.TestCase):
    def test_guards(self):
        from scripts.run_glm_initialized_lightgbm import memory_reason
        self.assertIsNone(memory_reason(dict(available_ram_bytes=3*1024**3,rss_bytes=1),True));self.assertIsNotNone(memory_reason(dict(available_ram_bytes=3*1024**3-1,rss_bytes=1),True));self.assertIsNotNone(memory_reason(dict(available_ram_bytes=2*1024**3-1,rss_bytes=1)));self.assertIsNotNone(memory_reason(dict(available_ram_bytes=4*1024**3,rss_bytes=3*1024**3+1)))
    def test_gate(self):
        from scripts.run_glm_initialized_lightgbm import gate
        self.assertTrue(gate([.0008,.0006,.0005]));self.assertFalse(gate([.0001]*3));self.assertFalse(gate([.003,.003,-.0011]));self.assertFalse(gate([.001]*3,False))
    def test_resume_no_new_fit(self):
        import scripts.run_glm_initialized_lightgbm as r
        with patch.object(r,'verify'),patch.object(r,'ledger',return_value=[dict(fit_id='done',status='complete',folder='unused')]),patch.object(r,'check_checkpoint',return_value={'ok':1}),patch.object(r,'sample',side_effect=AssertionError('No new fit start')):
            self.assertEqual(r.execute({'fit_id':'done'})[0],{'ok':1})
    def test_wrong_cache_scope_rejected(self):
        import scripts.run_glm_initialized_lightgbm as r
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=out/'protocol.json';p.write_text('{}');cache=out/'encoding/seed42_fold1_inner';cache.mkdir(parents=True);(cache/'complete.json').write_text('{"key":{}}')
            with patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',p),patch.object(r,'cv_splits',return_value={'inner_train_1':np.arange(5),'inner_valid_1':np.arange(5,8)}),patch.object(r.joblib,'load',side_effect=AssertionError('Must not load incompatible cache')):
                with self.assertRaises(AssertionError):r.phase_cache(dict(seed=42,fold=1,phase='inner'),lambda:None)
    def test_fixed_outer_and_screen_reuse(self):
        import scripts.run_glm_initialized_lightgbm as r
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);calls=[]
            def glm(arm,seed,fold,phase):calls.append((arm,seed,fold,phase));return dict(converged=True),folder
            def booster(seed,fold,phase,g,rounds=None):calls.append(('B3',seed,fold,phase,rounds));return (dict(converged=True,rounds=123),folder) if phase=='inner' else (None,None)
            with patch.object(r,'glm_stage',side_effect=glm),patch.object(r,'booster_stage',side_effect=booster):self.assertFalse(r.full_cv())
            self.assertEqual(calls[0],('B2',42,1,'inner'));self.assertEqual(calls[-1],('B3',42,1,'outer',123))
    def test_nonconvergence_stops_before_booster(self):
        import scripts.run_glm_initialized_lightgbm as r
        with patch.object(r,'glm_stage',return_value=(dict(converged=False),Path('unused'))),patch.object(r,'booster_stage',side_effect=AssertionError('No booster after invalid GLM')),patch.object(r,'block'):self.assertFalse(r.full_cv())
    def test_oof_alignment_rejections(self):
        from src.public_methods_math import align_oof
        truth=pd.DataFrame(dict(id=range(6),is_fraud=[0,1]*3));splits={f'outer_valid_{f}':np.array([2*f-2,2*f-1]) for f in [1,2,3]};a=pd.DataFrame(dict(id=range(6),y_true=[0,1]*3,fold=[1,1,2,2,3,3],prediction=[.1,.9]*3))
        self.assertEqual(len(align_oof(a.sample(frac=1),truth,splits,42)),6)
        for bad in [a.iloc[:-1],a.assign(prediction=np.nan),a.assign(prediction=1.1),a.assign(y_true=0)]:
            with self.assertRaises(AssertionError):align_oof(bad,truth,splits,42)


if __name__=='__main__':unittest.main()
