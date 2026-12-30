import unittest,gc
import numpy as np
import pandas as pd
import joblib
from scripts import train_final_digit_te as s
from src import digit_key_target_encoder as enc
from src.common import fit_schema,sha256


def toy():
    p=s.cv.read_json(s.ROOT/'configs/experiment10_digit_te_protocol.json');n=20
    cats=['merchant_category','card_type','auth_method','channel','device_type']
    flags=['is_foreign_transaction','is_new_merchant','used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']
    values={}
    for c in p['original_features']:
        values[c]=pd.Categorical(['a','b']*10) if c in cats else np.array([False,True]*10) if c in flags else np.array([.11,1.22]*10) if c in enc.SOURCE_COLUMNS else np.arange(n,dtype='int8')%5
    return pd.DataFrame(values),np.array([0,1]*10,dtype='uint8')


class FinalProtocolTests(unittest.TestCase):
    def test_exact_encoder_and_locked_configuration(self):
        p=s.cv.read_json(s.PROTOCOL);old=s.cv.read_json(s.ROOT/'configs/experiment10_digit_te_protocol.json')
        self.assertIs(s.crossfit_encode,enc.crossfit_encode);self.assertIs(s.RiskMapping,enc.RiskMapping)
        self.assertEqual(p['features'],old['original_features']+enc.FEATURE_NAMES)
        self.assertEqual(p['key_rules'],old['key_rules']);self.assertEqual(p['key_policy'],old['key_policy'])
        self.assertEqual(p['parameters'],old['parameters']);self.assertEqual(p['encoder_seed'],731);self.assertEqual(p['smoothing'],20)
        self.assertEqual(p['reload_tolerance']['rtol'],1e-12)

    def test_rounds_median_and_cap_failure(self):
        rows=[dict(fold=i,best_iteration=n,cap_limited=False,early_stopping_triggered=True,roc_auc=score) for i,(n,score) in enumerate([(101,.99),(202,.1),(303,.5),(404,.7),(505,.4)],1)]
        self.assertEqual(s.select_final_rounds(rows)['final_rounds'],303)
        rows[0]['cap_limited']=True
        with self.assertRaises(ValueError):s.select_final_rounds(rows)
        rows[0]['cap_limited']=False;rows[1]['early_stopping_triggered']=False
        with self.assertRaises(ValueError):s.select_final_rounds(rows)

    def test_inference_order_unknown_category_and_unseen_fallback(self):
        x,y=toy();mapping=enc.RiskMapping().fit(enc.make_keys(x),y)
        schema=fit_schema(pd.concat([x,pd.DataFrame(np.zeros((len(x),18)),columns=enc.FEATURE_NAMES)],axis=1))
        query=x.iloc[:3].copy()
        for c in enc.SOURCE_COLUMNS:query[c]=123456.99
        query['merchant_category']=pd.Series(['unknown']*3,index=query.index,dtype='str')
        before=query.copy(deep=True);matrix,diag=s.encode_inference(query,mapping,schema)
        pd.testing.assert_frame_equal(query,before)
        np.testing.assert_array_equal(matrix[enc.FEATURE_NAMES],.5)
        self.assertTrue(matrix.merchant_category.isna().all());self.assertEqual(matrix.columns.tolist(),schema['features'])
        self.assertTrue(all(d['unseen_encoded_rows']==3 for d in diag))
        with self.assertRaises(ValueError):s.encode_inference(query[query.columns[::-1]],mapping,schema)

    def test_confirmation_is_draft_not_executed(self):
        d=s.cv.read_json(s.DRAFT)
        self.assertEqual(d['proposed_outer_seed'],3407);self.assertFalse(d['execute']);self.assertFalse(d['split_indices_created']);self.assertFalse(d['metrics_computed'])
        self.assertFalse(d['full_data_rounds_used']);self.assertEqual(d['bootstrap']['replicates'],2000)
        self.assertFalse(list(s.OUT.glob('*3407*.npz')))


class CompletedCandidateTests(unittest.TestCase):
    def test_reload_and_submission_end_to_end(self):
        result=s.validate_saved();self.assertTrue(result['valid']);self.assertEqual(result['rows'],299984)
        self.assertTrue(s.cv.read_json(s.OUT/'model_reload_validation.json')['passed'])
        self.assertTrue(s.cv.read_json(s.OUT/'submission_validation.json')['valid'])

    def test_calibration_and_full_training_encoding_scope(self):
        truth=pd.read_csv(s.ROOT/'data/raw/train.csv',usecols=['is_fraud']).is_fraud.to_numpy()
        splits=dict(np.load(s.OUT/'calibration_splits.npz'))
        allrows=[]
        for fold in range(1,6):
            row=s.cv.read_json(s.OUT/f'calibration_fold{fold}.json');allrows.append(row)
            self.assertFalse(row['cap_limited']);self.assertTrue(row['early_stopping_triggered'])
            self.assertEqual(row['schema']['features'],s.cv.read_json(s.PROTOCOL)['features'])
            curve=s.cv.read_json(s.OUT/f'calibration_curve{fold}.json')['validation_auc'];self.assertAlmostEqual(max(curve),row['roc_auc'],places=10)
            idx=splits[f'train_{fold}'];vi=splits[f'validation_{fold}'];self.assertFalse(np.intersect1d(idx,vi).size)
            proof=s.cv.read_json(s.OUT/f'calibration_fold{fold}_encoding_integrity.json')
            self.check_proof(proof,idx,truth)
            self.assertEqual(proof['validation_index_sha256'],enc.index_hash(vi))
        selected=s.select_final_rounds(allrows);saved=s.cv.read_json(s.OUT/'final_rounds_selection.json');self.assertEqual(selected,saved)
        proof=s.cv.read_json(s.OUT/'full_training_encoding_integrity.json');self.check_proof(proof,np.arange(699960),truth)
        self.assertTrue(proof['self_label_excluded']);self.assertFalse(proof['validation_labels_available_to_encoder'])
        metrics=s.cv.read_json(s.OUT/'final_training_metrics.json');self.assertEqual(metrics['final_rounds'],saved['final_rounds']);self.assertEqual(metrics['features'],42)
        self.assertEqual(metrics['model_info']['tree_count'],saved['final_rounds'])

    def check_proof(self,proof,indices,truth):
        self.assertEqual(proof['training_index_sha256'],enc.index_hash(indices))
        self.assertEqual(sha256(proof['assignment_path']),proof['assignment_sha256'])
        assigned=np.load(proof['assignment_path']);self.assertEqual(len(assigned),len(indices));self.assertTrue(np.isin(assigned,[1,2,3,4,5]).all())
        for part in proof['encoder_folds']:
            fit=indices[assigned!=part['encoding_fold']];hold=indices[assigned==part['encoding_fold']]
            self.assertFalse(np.intersect1d(fit,hold).size)
            self.assertEqual(part['fit_global_index_sha256'],enc.index_hash(fit));self.assertEqual(part['held_out_global_index_sha256'],enc.index_hash(hold))
            self.assertAlmostEqual(part['prior'],truth[fit].mean(),places=15)

    def test_saved_full_mapping_metadata_and_rates(self):
        p=s.cv.read_json(s.PROTOCOL);m=joblib.load(s.ENCODER);meta=s.cv.read_json(s.MODEL_DIR/'encoder_metadata.json')
        truth=pd.read_csv(s.ROOT/'data/raw/train.csv',usecols=['is_fraud']).is_fraud.to_numpy()
        self.assertEqual(m.n,699960);self.assertEqual(m.prior,truth.mean());self.assertEqual(meta['prior'],m.prior)
        self.assertEqual(meta['feature_order'],p['features']);self.assertEqual(meta['key_rules'],p['key_rules'])
        self.assertEqual(meta['encoder_sha256'],sha256(s.ENCODER))
        for table in m.tables.values():
            self.assertEqual(table['count'].sum(),len(truth));self.assertEqual(table['sum'].sum(),truth.sum())
            np.testing.assert_array_equal(table['rate'],(table['sum']+20*m.prior)/(table['count']+20))
        self.assertTrue(s.preserve()['unchanged'])
        used=s.cv.read_json(s.OUT/'experiment_config.json');self.assertEqual(used['protocol_sha256'],sha256(s.PROTOCOL))
        for path,h in used['source_sha256'].items():self.assertEqual(sha256(s.ROOT/path),h)
        self.assertFalse(s.cv.read_json(s.OUT/'run_state.json')['confirmation_executed'])
        del m;gc.collect()


if __name__=='__main__':unittest.main(verbosity=2)
