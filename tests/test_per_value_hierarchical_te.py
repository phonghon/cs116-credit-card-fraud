"""E17: synthetic statistical boundaries and runner decisions; no estimator fits."""
import inspect,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import joblib,numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from src.per_value_hierarchical_te import *
from src.common import fit_schema,transform
from src.catboost_digit_te import weighted_rank_auc


def frame(n=60):
    rng=np.random.default_rng(71);d={c:rng.normal(12,4,n) for c in NUMERIC}
    d.update({c:np.where(np.arange(n)%3,'alpha','beta') for c in CATEGORICAL})
    d.update({c:(np.arange(n)%2).astype(bool) for c in BOOLEAN})
    return pd.DataFrame(d)[ORIGINAL]


class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=frame();cls.b=frame(15);cls.b.index=np.arange(100,115);cls.y=(np.arange(60)%3==0).astype(int)
        cls.ti=np.arange(60);cls.vi=np.arange(100,115)
        cls.folds=list(StratifiedKFold(5,shuffle=True,random_state=731).split(np.zeros(60),cls.y))
        cls.prepared={v:prepare(cls.a,cls.y,cls.b,cls.ti,cls.vi,v) for v in FEATURES}

    def test_feature_counts_and_unique(self):
        for v,n in [('C0',42),('C1',66),('C2',84)]:
            self.assertEqual(len(FEATURES[v]),n);self.assertEqual(len(set(FEATURES[v])),n)
            self.assertEqual(self.prepared[v][0].columns.tolist(),FEATURES[v])

    def test_nested_features_are_exact(self):
        for v in ['C1','C2']:
            pd.testing.assert_frame_equal(self.prepared[v][0][FEATURES['C0']],self.prepared['C0'][0])
            pd.testing.assert_frame_equal(self.prepared[v][1][FEATURES['C0']],self.prepared['C0'][1])
        pd.testing.assert_frame_equal(self.prepared['C2'][0][FEATURES['C1']],self.prepared['C1'][0])

    def test_legacy_encoder_unchanged_parity(self):
        a,b,*_=crossfit_encode(self.a,self.y,self.b,self.ti,self.vi)
        np.testing.assert_array_equal(self.prepared['C2'][0][FEATURE_NAMES],a)
        np.testing.assert_array_equal(self.prepared['C2'][1][FEATURE_NAMES],b)

    def test_exact_float_no_rounding(self):
        d=frame(3);d['amount_usd']=[1.,np.nextafter(1.,2.),1.000001]
        self.assertEqual(exact_keys(d).amount_usd.nunique(),3)

    def test_integer_preserves_precision(self):
        d=frame(2);d['txn_count_last_24h']=np.array([2**53,2**53+1],np.int64)
        self.assertEqual(exact_keys(d).txn_count_last_24h.nunique(),2)

    def test_signed_zero_and_numeric_compatibility(self):
        m=Mapping().fit(pd.DataFrame({'x':[-0.,0.,1.,1.]}),[0,1,1,0])
        self.assertEqual(len(m.tables['x']),2)
        np.testing.assert_array_equal(m.transform(pd.DataFrame({'x':[0,1]})),[[.5],[.5]])

    def test_category_boolean_identity(self):
        d=frame(4);d[CATEGORICAL[0]]=['01','1','a','a'];k=exact_keys(d)
        self.assertEqual(k[CATEGORICAL[0]].nunique(),3);self.assertEqual(k[BOOLEAN[0]].dtype,np.int8)

    def test_unseen_uses_training_prior(self):
        m=Mapping().fit(pd.DataFrame({'x':['a','a','b']}),[1,0,0])
        self.assertEqual(m.transform(pd.DataFrame({'x':['unseen']}))[0,0],1/3)
        self.assertAlmostEqual(m.tables['x'].loc['a','rate'],(1+20/3)/22)

    def test_coarse_floor_exact(self):
        d=frame(8);x=np.array([-20.,-10.,-.1,-0.,0.,9.999999999,10.,21.]);d['amount_usd']=x
        np.testing.assert_array_equal(multiscale_keys(d)['amount_usd__coarse'],np.floor(x/10).astype(np.int64))

    def test_leading_sign_length_zero(self):
        x=np.array([-123,-9,0,8,12,123]);a=leading_tokens(x,1);b=leading_tokens(x,2)
        self.assertEqual(a.tolist(),[(-1,3,1),(-1,1,9),(0,1,0),(1,1,8),(1,2,1),(1,3,1)])
        self.assertEqual(b.tolist(),[(-1,3,12),(-1,1,9),(0,1,0),(1,1,8),(1,2,12),(1,3,12)])

    def test_leading_integer_epsilon_and_negative(self):
        d=frame(4);d['amount_usd']=[-.01,-12.3,9.9999999999,0.]
        self.assertEqual(multiscale_keys(d)['amount_usd__leading2'].tolist(),[(-1,1,1),(-1,2,13),(1,2,10),(0,1,0)])

    def test_nonfinite_and_target_rejected(self):
        for value in [np.nan,np.inf,-np.inf]:
            d=self.a.copy();d.loc[0,'amount_usd']=value
            with self.assertRaises(ValueError):exact_keys(d)
        with self.assertRaises(ValueError):validate_frame(self.a.assign(is_fraud=self.y))
        with self.assertRaises(ValueError):validate_frame(self.a.assign(id=np.arange(60)))

    def test_category_and_boolean_invalid(self):
        d=self.a.copy();d[CATEGORICAL[0]]=range(60)
        with self.assertRaises(ValueError):exact_keys(d)
        d=self.a.copy();d[BOOLEAN[0]]=2
        with self.assertRaises(ValueError):exact_keys(d)

    def test_overlapping_duplicate_and_schema_populations(self):
        for ti in [self.vi[:1].tolist()+self.ti[1:].tolist(),np.zeros(60,int)]:
            with self.assertRaises(ValueError):prepare(self.a,self.y,self.b,ti,self.vi,'C1')
        with self.assertRaises(ValueError):validate_frame(self.a[ORIGINAL[::-1]])

    def test_complement_priors_and_self_label_exclusion(self):
        held=self.folds[0][1];changed=self.y.copy();changed[held]=1-changed[held]
        # Fix encoder folds while perturbing labels; otherwise stratification legitimately changes membership.
        a=prepare(self.a,changed,self.b,self.ti,self.vi,'C2',folds=self.folds)[0]
        np.testing.assert_array_equal(a.iloc[held,24:],self.prepared['C2'][0].iloc[held,24:])
        proof=self.prepared['C2'][4]
        for row in proof['new_encoder_folds']:
            fit=self.folds[row['encoding_fold']-1][0];self.assertEqual(row['prior'],self.y[fit].mean())
        self.assertFalse(proof['validation_labels_available_to_encoder'])

    def test_no_validation_label_api(self):
        self.assertNotIn('validation_y',inspect.signature(prepare).parameters)
        self.assertEqual(list(inspect.signature(EncoderBundle.transform).parameters),['self','raw'])
        # J/V labels are absent from both inner and outer encoding APIs.
        first=self.prepared['C2'][2].transform(self.b);external_labels=np.arange(15)%2;external_labels[:]=1-external_labels
        pd.testing.assert_frame_equal(first,self.prepared['C2'][2].transform(self.b))

    def test_row_order_invariance(self):
        perm=np.random.default_rng(8).permutation(60);q=prepare(self.a.iloc[perm],self.y[perm],self.b,self.ti[perm],self.vi,'C2')
        pd.testing.assert_frame_equal(q[0].sort_index(),self.prepared['C2'][0].sort_index());pd.testing.assert_frame_equal(q[1],self.prepared['C2'][1])

    def test_unsorted_frozen_inner_order_matches_legacy(self):
        perm=np.random.default_rng(42).permutation(60);ti=self.ti[perm];a=self.a.iloc[perm];y=self.y[perm]
        expected,valid,*_=crossfit_encode(a,y,self.b,ti,self.vi)
        tx,vx,*_=prepare(a,y,self.b,ti,self.vi,'C2',reference_indices=ti)
        np.testing.assert_array_equal(tx[FEATURE_NAMES],expected);np.testing.assert_array_equal(vx[FEATURE_NAMES],valid)
        order=np.random.default_rng(2026).permutation(60)
        q=prepare(a.iloc[order],y[order],self.b,ti[order],self.vi,'C2',reference_indices=ti)
        pd.testing.assert_frame_equal(tx.sort_index(),q[0].sort_index());pd.testing.assert_frame_equal(vx,q[1])

    def test_reference_population_rejected(self):
        with self.assertRaises(ValueError):prepare(self.a,self.y,self.b,self.ti,self.vi,'C2',reference_indices=self.vi)

    def test_native_schema_parity_no_mutation(self):
        schema=fit_schema(self.a);before=self.a.copy();a=native_frame(self.a,schema)
        pd.testing.assert_frame_equal(a,transform(self.a,schema));pd.testing.assert_frame_equal(before,self.a)
        b=self.b.copy();b[CATEGORICAL[0]]='unseen';self.assertTrue(native_frame(b,schema)[CATEGORICAL[0]].isna().all())

    def test_serialization_and_distribution_diagnostics(self):
        tx,vx,encoder,ds,proof,assigned=self.prepared['C2']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'encoder.joblib';joblib.dump(encoder,path);pd.testing.assert_frame_equal(joblib.load(path).transform(self.b),vx)
        self.assertEqual(len(ds),60);self.assertEqual(set(assigned),{1,2,3,4,5});self.assertFalse(proof['parent_shrinkage'])
        for r in ds:
            self.assertAlmostEqual(sum(r[f'key_fraction_support_{s}'] for s in ['1','2_4','5_19','ge20']),1.)
            self.assertTrue(0<=r['validation_unseen_ratio']<=1)


class OperationalTests(unittest.TestCase):
    def test_resource_thresholds(self):
        from scripts.run_per_value_hierarchical_te import memory_reason
        self.assertIsNone(memory_reason(dict(rss_bytes=1024**3,available_ram_bytes=3*1024**3),True))
        self.assertIsNotNone(memory_reason(dict(rss_bytes=1,available_ram_bytes=2*1024**3),True))
        self.assertIsNotNone(memory_reason(dict(rss_bytes=1,available_ram_bytes=2*1024**3-1)))
        self.assertIsNotNone(memory_reason(dict(rss_bytes=3*1024**3+1,available_ram_bytes=4*1024**3)))

    def test_gate_and_tie(self):
        from scripts.run_per_value_hierarchical_te import gate,select_candidate
        self.assertTrue(gate([.0007,.0006,.0005]));self.assertFalse(gate([.0001]*3));self.assertFalse(gate([.002,.002,-.0011]));self.assertFalse(gate([.001]*3,False))
        rows=[dict(variant=v,seed=s,gate_passed=True,mean_delta_auc=d) for v,d in [('C1',.0006),('C2',.00065)] for s in [42,2026]]
        self.assertEqual(select_candidate(rows),'C1');rows[0]['gate_passed']=False;self.assertEqual(select_candidate(rows),'C2')

    def test_screen_strict_promotion(self):
        from scripts.run_per_value_hierarchical_te import promote
        rows=[dict(variant=v,roc_auc=a,converged=c,valid_encoding=True) for v,a,c in [('C0',.8,True),('C1',.80001,True),('C2',.81,False)]]
        self.assertEqual(promote(rows),['C1']);rows[1]['roc_auc']=.8;self.assertEqual(promote(rows),[])

    def test_resume_skips_completed_fit_before_resource_check(self):
        import scripts.run_per_value_hierarchical_te as r
        row=dict(fit_id='screen_C1',status='complete',folder='unused')
        with patch.object(r,'verify',return_value={}),patch.object(r,'reconcile',return_value=[row]),patch.object(r,'verified_fit',return_value={'sentinel':1}),patch.object(r,'sample',side_effect=AssertionError('Do not start new fit')):
            meta,_=r.execute(dict(fit_id='screen_C1'));self.assertEqual(meta,{'sentinel':1})

    def test_cap_diagnostics(self):
        from src.shallow_training import convergence
        self.assertTrue(convergence(5800,6000,6000,6000)['cap_limited']);self.assertTrue(convergence(1000,1200,6000,1200)['early_stopping_triggered'])

    def test_wrong_scope_cache_rejected_before_loading(self):
        import scripts.run_per_value_hierarchical_te as r
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);protocol=out/'protocol.json';protocol.write_text('{}');folder=out/'encoding/C1_seed42_fold1_inner_original';folder.mkdir(parents=True);(folder/'complete.json').write_text('{}')
            with patch.object(r,'OUT',out),patch.object(r,'PROTOCOL',protocol),patch.object(r,'verify',return_value={}),patch.object(r,'cv_splits',return_value={'inner_train_1':np.arange(5),'inner_valid_1':np.arange(5,8)}),patch.object(r,'read',return_value={'key':{'variant':'C2'}}),patch.object(r.joblib,'load',side_effect=AssertionError('Never load wrong cache')):
                with self.assertRaises(AssertionError):r.cache_phase(dict(mode='inner',seed=42,fold=1,variant='C1'),lambda:None)

    def test_screening_checkpoint_reused_in_full_cv(self):
        import scripts.run_per_value_hierarchical_te as r
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);inner=out/'saved_screen';outer=out/'saved_outer';called=[]
            def execute(spec):
                called.append(spec)
                if spec['mode']=='outer':return None,None
                return {'training_index_sha256':r.index_hash(np.arange(5)),'converged':True,'actual_rounds':123},inner
            with patch.object(r,'ROOT',out),patch.object(r,'OUT',out),patch.object(r,'execute',side_effect=execute),patch.object(r,'cv_splits',return_value={'inner_train_1':np.arange(5)}):
                self.assertFalse(r.full_cv(['C1']))
            self.assertEqual(called[0]['fit_id'],'screen_C1');self.assertEqual(called[0]['mode'],'screen');self.assertEqual(called[1]['rounds'],123)

    def test_no_outer_refit_after_cap_limit(self):
        import scripts.run_per_value_hierarchical_te as r
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with patch.object(r,'ROOT',out),patch.object(r,'OUT',out),patch.object(r,'execute',return_value=({'training_index_sha256':r.index_hash(np.arange(5)),'converged':False},out/'inner')) as execute,patch.object(r,'cv_splits',return_value={'inner_train_1':np.arange(5)}):
                self.assertFalse(r.full_cv(['C1']));self.assertEqual(execute.call_count,1)

    def test_weighted_bootstrap_auc_ties_matches_sklearn(self):
        y=np.array([0,1,0,1,0,1]);p=np.array([.1,.3,.3,.8,.9,.8]);w=np.array([1,2,3,1,2,3]);unique,code=np.unique(p,return_inverse=True);pos=np.flatnonzero(y);neg=np.flatnonzero(1-y)
        self.assertAlmostEqual(weighted_rank_auc(code,pos,neg,w[pos],w[neg],len(unique)),roc_auc_score(y,p,sample_weight=w))

    def test_probability_and_alignment_rejections(self):
        from src.public_methods_math import align_oof
        truth=pd.DataFrame(dict(id=[10,11,12,13,14,15],is_fraud=[0,1,0,1,0,1]));split={f'outer_valid_{f}':np.array([2*f-2,2*f-1]) for f in [1,2,3]}
        a=pd.DataFrame(dict(id=truth.id,y_true=truth.is_fraud,fold=[1,1,2,2,3,3],prediction=[.2,.8]*3))
        self.assertEqual(len(align_oof(a.sample(frac=1),truth,split,42)),6)
        for value in [np.nan,1.1,-.1]:
            b=a.copy();b.loc[0,'prediction']=value
            with self.assertRaises(AssertionError):align_oof(b,truth,split,42)
        with self.assertRaises(AssertionError):align_oof(a.iloc[:-1],truth,split,42)


if __name__=='__main__':unittest.main()
