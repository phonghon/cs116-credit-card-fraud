import unittest
from unittest.mock import patch
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.digit_key_target_encoder import SOURCE_COLUMNS,KEY_TYPES,KEY_NAMES,FEATURE_NAMES,make_keys,RiskMapping,crossfit_encode,index_hash
from src.digit_key_training import prepare_phase
from src.common import ROOT,fit_schema,transform,sha256
from src import shallow_training


def toy(n=150):
    rng=np.random.default_rng(44)
    x=pd.DataFrame({c:rng.choice([.11,.22,1.13,2.24,3.35,4.46],n) for c in SOURCE_COLUMNS})
    x['category']=pd.Categorical(rng.choice(['a','b'],n))
    y=(x[SOURCE_COLUMNS[0]].to_numpy()>1.5).astype('uint8')
    return x,y


class EncoderTests(unittest.TestCase):
    def test_key_formulas_precision_negative_order_and_invalid(self):
        values=[13.6,14.4,1.23,1.24,-1.21,-.01,0.,.125]
        frame=pd.DataFrame({c:values for c in SOURCE_COLUMNS});before=frame.copy(deep=True);k=make_keys(frame)
        np.testing.assert_array_equal(k.iloc[:,0],[13,14,1,1,-2,-1,0,0])
        np.testing.assert_array_equal(k.iloc[:,1],[136,144,12,12,-13,-1,0,1])
        np.testing.assert_array_equal(k.iloc[:,2],[60,40,23,24,79,99,0,12])
        self.assertEqual(k.columns.tolist(),KEY_NAMES);self.assertTrue(all(d==np.dtype('int64') for d in k.dtypes))
        pd.testing.assert_frame_equal(frame,before)
        for bad in [np.nan,np.inf,1e308]:
            with self.assertRaises(ValueError):make_keys(frame.assign(amount_usd=bad))

    def test_smoothing_prior_singleton_and_unseen(self):
        frame=pd.DataFrame({c:[.11,.11,1.22] for c in SOURCE_COLUMNS});k=make_keys(frame)
        m=RiskMapping().fit(k,[1,0,1]);a,_=m.transform(k)
        self.assertAlmostEqual(m.prior,2/3)
        self.assertAlmostEqual(a[0,0],(1+20*2/3)/22)
        self.assertAlmostEqual(a[2,0],(1+20*2/3)/21)
        unseen=make_keys(pd.DataFrame({c:[99.99] for c in SOURCE_COLUMNS}));b,_=m.transform(unseen)
        np.testing.assert_allclose(b,2/3)

    def test_complement_scope_every_row_and_reference_formula(self):
        x,y=toy();t=np.arange(100);v=np.arange(100,150)
        a,b,ds,integrity,assigned=crossfit_encode(x.iloc[t],y[t],x.iloc[v],t,v)
        self.assertTrue(integrity['encoded_once']);self.assertTrue(np.isfinite(a).all())
        self.assertTrue(((a>=0)&(a<=1)).all());self.assertTrue(((b>=0)&(b<=1)).all())
        self.assertEqual(len(ds),108)
        for fold,(fit,hold) in enumerate(StratifiedKFold(5,shuffle=True,random_state=731).split(x.iloc[t],y[t]),1):
            self.assertFalse(np.intersect1d(fit,hold).size)
            np.testing.assert_array_equal(assigned[hold],fold)
            reference=RiskMapping().fit(make_keys(x.iloc[fit]),y[fit]);expected,_=reference.transform(make_keys(x.iloc[hold]))
            np.testing.assert_array_equal(a[hold],expected)
            self.assertEqual(integrity['encoder_folds'][fold-1]['fit_global_index_sha256'],index_hash(fit))
            self.assertAlmostEqual(integrity['encoder_folds'][fold-1]['prior'],y[fit].mean())

    def test_self_target_exclusion_with_fixed_encoding_partitions(self):
        x,y=toy();t=np.arange(100);v=np.arange(100,150)
        folds=list(StratifiedKFold(5,shuffle=True,random_state=731).split(x.iloc[t],y[t]))
        a,*_=crossfit_encode(x.iloc[t],y[t],x.iloc[v],t,v,folds=folds)
        flipped=y[t].copy();hold=folds[0][1];flipped[hold]=1-flipped[hold]
        b,*_=crossfit_encode(x.iloc[t],flipped,x.iloc[v],t,v,folds=folds)
        np.testing.assert_array_equal(a[hold],b[hold])

    def test_original_features_and_invalid_labels_partitions(self):
        x,y=toy();before=x.copy(deep=True);t=np.arange(100);v=np.arange(100,150)
        tx,vx,schema,_,_,_=prepare_phase(x,t,v,y[t],'outer')
        pd.testing.assert_frame_equal(x,before)
        pd.testing.assert_frame_equal(tx[x.columns],transform(x.iloc[t],fit_schema(x.iloc[t])))
        self.assertEqual(schema['features'],x.columns.tolist()+FEATURE_NAMES)
        with self.assertRaises(ValueError):crossfit_encode(x.iloc[t],y[:99],x.iloc[v],t,v)
        with self.assertRaises(ValueError):crossfit_encode(x.iloc[t],np.zeros(100),x.iloc[v],t,v)
        with self.assertRaises(ValueError):prepare_phase(x,t,np.array([0,1]),y[t],'outer')


class OuterValidationPerturbationTests(unittest.TestCase):
    def test_outer_validation_labels_do_not_change_features_model_or_predictions(self):
        from scripts.run_digit_key_te import cv,PROTOCOL
        p=cv.read_json(PROTOCOL);x,y=toy();t=np.arange(100);v=np.arange(100,150)
        original_inspect=shallow_training.inspect_model
        def inspect(model):
            return dict(original_inspect(model),model_sha256=hashlib.sha256(model.booster_.model_to_string().encode()).hexdigest())
        def fit_with_outer_labels(all_labels):
            # Outer labels không được truyền vào encoding hoặc classifier fitting.
            tx,vx,_,_,_,_=prepare_phase(x,t,v,all_labels[t],'outer')
            with patch.object(shallow_training,'inspect_model',inspect):
                prediction,_,_,info=shallow_training.outer_fit(tx,all_labels[t],vx,dict(p['parameters'],min_child_samples=2),16)
            return tx,vx,prediction,info['model_sha256']
        a,b,pa,ma=fit_with_outer_labels(y)
        changed=y.copy();changed[v]=1-changed[v]
        c,d,pb,mb=fit_with_outer_labels(changed)
        pd.testing.assert_frame_equal(a,c);pd.testing.assert_frame_equal(b,d)
        np.testing.assert_array_equal(pa,pb);self.assertEqual(ma,mb);self.assertGreater(np.ptp(pa),.001)


class CompletedExperimentTests(unittest.TestCase):
    def test_locked_protocol_and_preservation(self):
        from scripts import run_digit_key_te as s
        p=s.cv.read_json(s.PROTOCOL);used=s.cv.read_json(s.OUT/'experiment_config.json')
        self.assertEqual(sha256(s.PROTOCOL),used['protocol_sha256'])
        self.assertEqual(p['encoding']['crossfit_seed'],731);self.assertEqual(p['encoding']['smoothing'],20)
        self.assertEqual(p['new_features'],FEATURE_NAMES);self.assertEqual(p['total_features'],42)
        self.assertEqual(p['parameters'],s.parameters(s.cv.read_json(ROOT/'configs/stage4_protocol.json'),'S2'))
        for f,h in used['source_sha256'].items():self.assertEqual(sha256(ROOT/f),h)
        self.assertTrue(s.preserve()['unchanged'])

    def test_actual_oof_metrics_and_every_row_crossfit_integrity(self):
        from scripts import run_digit_key_te as s
        from src.cv_analysis import comparison_metrics,summarize
        p=s.cv.read_json(s.PROTOCOL);truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);summary=s.cv.read_json(s.OUT/'experiment_summary.json')
        for seed in [42,2026]:
            splits,brows,base=s.reference_s2(seed);rows=s.cv.read_json(s.OUT/f'fold_results_digit_te_seed{seed}.json');oof=pd.read_csv(s.OUT/f'oof_digit_te_seed{seed}.csv')
            self.assertEqual(len(oof),699960);s.cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,rows);np.testing.assert_array_equal(oof.id,truth.id)
            cmp=comparison_metrics(base,oof,brows,rows);saved=summary['seeds'][str(seed)]
            self.assertAlmostEqual(cmp['delta_mean_cv_auc'],saved['comparison']['delta_mean_cv_auc'],places=12)
            actual=summarize(rows,oof)
            for metric in ['mean_cv_auc','std_cv_auc','pooled_oof_auc','mean_ap','pooled_oof_ap','mean_train_validation_auc_gap']:
                self.assertAlmostEqual(actual[metric],saved['A1'][metric],places=12)
            for r in rows:
                self.assertEqual(r['parameters'],p['parameters']);self.assertEqual(r['inner_schema']['features'],p['original_features']+FEATURE_NAMES)
                self.assertEqual(r['outer_schema']['features'],p['original_features']+FEATURE_NAMES)
                curve=s.cv.read_json(r['learning_curve'])['inner_validation_auc'];self.assertAlmostEqual(max(curve),r['inner_best_auc'],places=10)
                for entry in r['digit_integrity_files']:
                    proof=s.cv.read_json(entry['path']);self.assertEqual(sha256(entry['path']),entry['sha256'])
                    self.assertEqual(proof['protocol_sha256'],sha256(s.PROTOCOL))
                    phase=proof['phase'];idx=splits[f'{phase}_train_{r["fold"]}'];valid=splits[f'{phase}_valid_{r["fold"]}']
                    self.assertEqual(proof['training_index_sha256'],index_hash(idx));self.assertEqual(proof['validation_index_sha256'],index_hash(valid))
                    assigned=np.load(proof['encoding_fold_assignment_path']);self.assertEqual(len(assigned),len(idx));self.assertTrue(np.isin(assigned,[1,2,3,4,5]).all())
                    for part in proof['encoder_folds']:
                        fit=idx[assigned!=part['encoding_fold']];hold=idx[assigned==part['encoding_fold']]
                        self.assertFalse(np.intersect1d(fit,hold).size)
                        self.assertEqual(part['fit_global_index_sha256'],index_hash(fit));self.assertEqual(part['held_out_global_index_sha256'],index_hash(hold))
                        self.assertAlmostEqual(part['prior'],truth.is_fraud.to_numpy()[fit].mean(),places=15)
        self.assertTrue(s.cv.read_json(s.OUT/'crossfit_integrity.json')['valid'])

    def test_real_encoding_originals_and_saved_diagnostics(self):
        from scripts import run_digit_key_te as s
        p=s.cv.read_json(s.PROTOCOL);train,test,sample=s.load_data();del test,sample
        frame=train[p['original_features']];before=frame.copy(deep=True)
        splits,_,_=s.reference_s2(42)
        for phase in ['inner','outer']:
            ti,vi=[splits[f'{phase}_{which}_1'] for which in ['train','valid']]
            tx,vx,schema,diag,proof,assigned=prepare_phase(frame,ti,vi,train.is_fraud.to_numpy()[ti],phase)
            self.assertEqual(len(tx.columns),42);pd.testing.assert_frame_equal(tx[p['original_features']],transform(frame.iloc[ti],fit_schema(frame.iloc[ti])))
            self.assertTrue(np.isfinite(tx[FEATURE_NAMES]).all().all());self.assertTrue(np.isfinite(vx[FEATURE_NAMES]).all().all())
            saved=s.cv.read_json(s.OUT/f'encoding_phases/seed42_fold1_{phase}_integrity.json')
            self.assertEqual(saved['encoder_folds'],proof['encoder_folds'])
            d=pd.read_csv(s.OUT/f'encoding_phases/seed42_fold1_{phase}_diagnostics.csv')
            pd.testing.assert_frame_equal(d.drop(columns=['seed','outer_fold']),pd.DataFrame(diag),check_exact=False,rtol=1e-12,atol=1e-15)
        pd.testing.assert_frame_equal(frame,before)


if __name__=='__main__':unittest.main(verbosity=2)
