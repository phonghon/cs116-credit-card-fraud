"""Leakage và arithmetic tests cho Experiment14; không fit main learner."""
import tempfile,json,inspect,subprocess,sys,time
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.experiment14_features import (PAIRS,KEY_NAMES,NEW_FEATURES,BUNDLES,new_keys,NewMapping,prepare,select_screen,context_token)
from src.digit_key_target_encoder import SOURCE_COLUMNS,FEATURE_NAMES,crossfit_encode,make_keys
from sklearn.model_selection import StratifiedKFold


def toy(n=500):
    rng=np.random.default_rng(14)
    frame=pd.DataFrame({c:rng.choice([.11,.22,1.13,2.24],n) for c in SOURCE_COLUMNS})
    for _,_,context in PAIRS:
        frame[context]=rng.integers(0,2,n).astype(bool) if context=='is_new_merchant' else rng.choice(['a|b','a','b:c',''],n)
    y=rng.integers(0,2,n,dtype=np.uint8)
    return frame,y


class FeatureTests(unittest.TestCase):
    def test_exact_registered_keys_and_negative_modulo(self):
        x,_=toy(8)
        x.loc[:,'amount_usd']=[-1.21,-.01,13.6,14.4,1.23,1.24,0.,.125]
        x.loc[:,'account_balance_usd']=x.amount_usd;x.loc[:,'hours_since_last_txn']=x.amount_usd
        original=make_keys(x);k=new_keys(x)
        self.assertEqual(k.columns.tolist(),KEY_NAMES)
        np.testing.assert_array_equal(k.M1,original.amount_usd__integer%10)
        np.testing.assert_array_equal(k.M2,original.amount_usd__integer%100)
        np.testing.assert_array_equal(k.M3,original.account_balance_usd__integer%100)
        np.testing.assert_array_equal(k.M4,original.hours_since_last_txn__tenths%10)
        self.assertEqual(k.M1.iloc[0],8);self.assertEqual(k.M2.iloc[1],99)
        self.assertEqual(k.M4.iloc[1],9)

    def test_composite_keys_no_delimiter_or_missing_collision(self):
        x,_=toy(6);x['amount_usd']=.23;x['merchant_category']=['a|b','a:b','',None,'__MISSING__','missing']
        k=new_keys(x);self.assertEqual(k.C1.nunique(),6)
        self.assertNotEqual(context_token(None),context_token('__MISSING__'))
        self.assertEqual(context_token(True),context_token(1))
        self.assertNotEqual(context_token(True),context_token('1'))
        self.assertIsInstance(k.C1.iloc[0],tuple)

    def test_m100_support19_20_and_unseen(self):
        x,_=toy(59);x['amount_usd']=.23;x['merchant_category']=['n19']*19+['n20']*20+['other']*20
        y=np.r_[np.ones(39),np.zeros(20)];keys=new_keys(x);mapping=NewMapping().fit(keys,y)
        z,diagnostics=mapping.transform(keys)
        self.assertEqual(z[0,0],mapping.prior)
        self.assertAlmostEqual(z[19,0],(20+100*mapping.prior)/120)
        new=x.iloc[:1].copy();new['merchant_category']='unseen'
        unknown,_=mapping.transform(new_keys(new));self.assertEqual(unknown[0,0],mapping.prior)
        row=diagnostics[0];self.assertEqual(row['unique_keys'],3);self.assertEqual(row['positive_support_sum'],39)
        self.assertEqual(mapping.tables['C1']['count'].sum(),59)

    def test_modulo_m20_exact_statistics(self):
        x,_=toy(30);x['amount_usd']=np.r_[np.full(10,1.23),np.full(20,2.23)]
        y=np.r_[np.ones(10),np.zeros(20)];mapping=NewMapping().fit(new_keys(x),y)
        a,_=mapping.transform(new_keys(x));self.assertAlmostEqual(a[0,6],(10+20/3)/30)
        new=x.iloc[:1].copy();new['amount_usd']=8.23
        b,_=mapping.transform(new_keys(new));self.assertEqual(b[0,6],mapping.prior)

    def test_old_encoder_exact_parity_and_feature_order(self):
        x,y=toy();ti=np.arange(400);vi=np.arange(400,500)
        tx,vx,schema,diag,proof,assigned=prepare(x.iloc[ti],y[ti],x.iloc[vi],ti,vi)
        a,b,_,_,old_assign=crossfit_encode(x.iloc[ti],y[ti],x.iloc[vi],ti,vi)
        np.testing.assert_array_equal(tx[FEATURE_NAMES],a);np.testing.assert_array_equal(vx[FEATURE_NAMES],b)
        np.testing.assert_array_equal(assigned,old_assign)
        self.assertEqual(tx.columns.tolist(),x.columns.tolist()+FEATURE_NAMES+NEW_FEATURES)
        self.assertTrue(np.isfinite(tx[FEATURE_NAMES+NEW_FEATURES]).all().all())
        self.assertEqual(len(diag),60)
        self.assertTrue(proof['self_label_excluded'])

    def test_self_label_isolation_with_same_complement_folds(self):
        x,y=toy();ti=np.arange(400);vi=np.arange(400,500)
        folds=list(StratifiedKFold(5,shuffle=True,random_state=731).split(np.zeros(400),y[ti]))
        first=prepare(x.iloc[ti],y[ti],x.iloc[vi],ti,vi,folds=folds)[0]
        changed=y[ti].copy();held=folds[0][1];changed[held]=1-changed[held]
        second=prepare(x.iloc[ti],changed,x.iloc[vi],ti,vi,folds=folds)[0]
        np.testing.assert_array_equal(first.iloc[held][FEATURE_NAMES+NEW_FEATURES],second.iloc[held][FEATURE_NAMES+NEW_FEATURES])

    def test_validation_labels_unavailable_and_unknown_context(self):
        self.assertNotIn('validation_y',inspect.signature(prepare).parameters)
        x,y=toy();ti=np.arange(400);vi=np.arange(400,500)
        a=prepare(x.iloc[ti],y[ti],x.iloc[vi],ti,vi)
        y[vi]=1-y[vi];b=prepare(x.iloc[ti],y[ti],x.iloc[vi],ti,vi)
        pd.testing.assert_frame_equal(a[0],b[0]);pd.testing.assert_frame_equal(a[1],b[1])
        with self.assertRaises(ValueError):prepare(x.iloc[ti],y[ti],x.iloc[:10],ti,np.arange(10))

    def test_selection_threshold_tie_and_negative_results(self):
        def rows(deltas):return [dict(variant='A1',roc_auc=.9,converged=True)]+[dict(variant=n,roc_auc=.9+d,converged=True) for n,d in zip(['R1','R2','R3'],deltas)]
        self.assertEqual(select_screen(rows([.0001,.0002,-.0001]))['status'],'screening_not_promising')
        self.assertEqual(select_screen(rows([.0006,.00055,.00062]))['selected'],'R2')
        self.assertEqual(select_screen(rows([.00055,.00049,.00054]))['selected'],'R1')
        bad=rows([.001,.002,.003]);bad[0]['converged']=False
        self.assertEqual(select_screen(bad)['status'],'runtime_blocked')

    def test_bundle_sizes_and_fixed_gate(self):
        from src.catboost_digit_te import blend,practical_gate
        self.assertEqual({k:42+len(v) for k,v in BUNDLES.items()},{'A1':42,'R1':48,'R2':46,'R3':52})
        np.testing.assert_allclose(blend([.2,.4],[.4,.8]),[.3,.6],rtol=0,atol=1e-15)
        good=dict(mean_delta_auc=.0006,positive_folds=2,worst_delta_auc=-.0001)
        self.assertTrue(practical_gate({'42':good,'2026':good})['passed'])
        self.assertFalse(practical_gate({'42':good})['passed'])

    def test_maximin_candidate_selection_and_fixed_tie_rule(self):
        from scripts.run_experiment14_generator_te import select_candidate
        def seed(a,b):return dict(standalone=dict(mean_delta_auc=a,positive_folds=2,worst_delta_auc=-.0001),fixed_blend=dict(mean_delta_auc=b,positive_folds=3,worst_delta_auc=0))
        self.assertEqual(select_candidate({'42':seed(.0007,.00065),'2026':seed(.0008,.00067)},True)['selected'],'standalone')
        self.assertEqual(select_candidate({'42':seed(.0006,.001),'2026':seed(.0007,.0009)},True)['selected'],'fixed_blend')
        self.assertEqual(select_candidate({'42':seed(.0001,.0002),'2026':seed(.0001,.0002)},True)['status'],'not_selected')

    def test_convergence_off_by_one_and_no_cap_extension(self):
        from src.shallow_training import convergence
        c=convergence(1515,1715,6000,1715);self.assertTrue(c['early_stopping_triggered'])
        self.assertTrue(convergence(6000,6000,6000,6000)['cap_limited'])

    def test_watchdog_normal_exit_and_single_writer(self):
        from scripts.run_tabm_pilot import supervise_pilot
        from scripts.catboost_process_tree_watchdog import JsonlWriter
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);log=folder/'single.jsonl'
            with JsonlWriter(log) as owner:
                with self.assertRaises(FileExistsError):JsonlWriter(log)
                owner.write(dict(test=True))
            result=supervise_pilot(folder,[sys.executable,'-B','-c','pass'])
            self.assertEqual(result['exit_code'],0);self.assertIsNone(result['reason'])


if __name__=='__main__':unittest.main()
