"""Experiment13B tests: partitions, fixed epochs, cache và completed-fit recovery."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts import run_tabm_pilot as run
from src.common import save_json,sha256
from src.catboost_digit_te import blend,weighted_rank_auc,practical_gate


class ProtocolTests(unittest.TestCase):
    def test_launcher_exit_enumeration_race_is_normal_completion(self):
        import subprocess,sys,psutil
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            # Force the exact poll/enumeration race without any neural fit.
            with patch('scripts.catboost_process_tree_watchdog.process_tree',side_effect=psutil.NoSuchProcess(999999)):
                result=run.supervise_pilot(folder,[sys.executable,'-B','-c','pass'],startup_seconds=10)
            self.assertEqual(result['exit_code'],0);self.assertIsNone(result['reason'])

    def test_epoch_index_earliest_ties_and_patience(self):
        self.assertEqual(run.cv_epoch_selection([.6,.7,.7])['best_epoch'],2)
        s=run.cv_epoch_selection([.7]+[.6]*12)
        self.assertTrue(s['converged']);self.assertEqual(s['evaluated_epochs'],13)
        self.assertEqual(s['best_epoch'],1)
        s=run.cv_epoch_selection(np.linspace(.5,.8,100).tolist())
        self.assertFalse(s['converged']);self.assertEqual(s['stop_reason'],'cap_hit_inconclusive')
        self.assertEqual(s['best_epoch'],100)

    def test_fixed_blend_and_probability_contract(self):
        a=np.array([0.,.2,1.]);b=np.array([.1,.4,.8]);c=np.array([.2,.6,.7])
        np.testing.assert_allclose(blend(a,blend(b,c)),.5*a+.25*b+.25*c,atol=0,rtol=1e-15)
        for bad in [np.array([0.,np.nan,1.]),np.array([0.,1.1,1.])]:
            with self.assertRaises(ValueError):blend(a,bad)

    def test_cache_key_distinguishes_training_population_and_te(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'protocol.json';path.write_text('{}')
            job=dict(split_seed=42,fold=1,mode='inner',variant='D2')
            with patch.object(run,'CV_PROTOCOL',path):
                a=run.cv_cache_key(job,np.arange(10),np.arange(10,20))
                b=run.cv_cache_key(dict(job,mode='outer'),np.arange(12),np.arange(12,20))
                c=run.cv_cache_key(dict(job,variant='D0'),np.arange(10),np.arange(10,20))
            self.assertNotEqual(a,b);self.assertNotEqual(a,c)

    def test_inner_outer_preprocessing_no_validation_label_leakage(self):
        from tests.test_tabm_pilot import fixture
        from src.tabm_feature_adapter import ORIGINAL
        import torch
        torch.set_num_threads(2)
        f,_=fixture();frame=pd.concat([f,f,f],ignore_index=True)
        frame['id']=np.arange(len(frame))+1000;frame['is_fraud']=np.arange(len(frame))%2
        splits=dict(inner_train_1=np.arange(160),inner_valid_1=np.arange(160,200),
                    outer_train_1=np.arange(200),outer_valid_1=np.arange(200,240))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data/raw').mkdir(parents=True);p=root/'protocol.json';p.write_text('{}')
            data=root/'data/raw/train.csv';frame.to_csv(data,index=False)
            with patch.object(run,'ROOT',root),patch.object(run,'CV_PROTOCOL',p),patch.object(run,'cv_splits',return_value=splits):
                with patch.object(run,'CV_OUT',root/'a'):
                    tx,vx,_,yv,adapter,cache,_=run.cv_prepare(dict(split_seed=42,fold=1,mode='inner',variant='D2'),lambda:None)
                    mean=adapter.num_mean.copy();source=[a.numpy().copy() for a in (*tx,*vx)]
                frame.loc[160:199,'is_fraud']=1-frame.loc[160:199,'is_fraud'];frame.to_csv(data,index=False)
                with patch.object(run,'CV_OUT',root/'b'):
                    out=run.cv_prepare(dict(split_seed=42,fold=1,mode='inner',variant='D2'),lambda:None)
                    for a,b in zip(source,(*out[0],*out[1])):np.testing.assert_array_equal(a,b.numpy())
                with patch.object(run,'CV_OUT',root/'c'):
                    out=run.cv_prepare(dict(split_seed=42,fold=1,mode='outer',variant='D2'),lambda:None)
                    self.assertIsNone(out[3]);self.assertFalse((out[5]/'valid_y.npy').exists())
                    self.assertNotEqual(mean[2],out[4].num_mean[2])
                    self.assertFalse(out[6]['validation_labels_stored'])
                with patch.object(run,'CV_OUT',root/'d'):
                    out=run.cv_prepare(dict(split_seed=42,fold=1,mode='outer',variant='D0'),lambda:None)
                    self.assertEqual(out[0][1].shape[1],6)
                    self.assertFalse((out[5]/'encoder_assignments.npy').exists())

    def test_completed_refit_hashes_and_epoch_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);protocol=folder/'protocol.json';protocol.write_text('{}')
            job=folder/'job.json';job.write_text('{}');np.save(folder/'prediction.npy',[.1,.2])
            result=dict(protocol_sha256=sha256(protocol),job_sha256=sha256(job),mode='outer',completed_epochs=7,
                refit_epochs=7,evaluation_labels_available=False,outer_early_stopping=False,
                files={'prediction.npy':sha256(folder/'prediction.npy')})
            save_json(folder/'complete.json',result)
            with patch.object(run,'CV_PROTOCOL',protocol):
                run.cv_verified_fit(folder)
                save_json(folder/'complete.json',dict(result,completed_epochs=6))
                with self.assertRaises(AssertionError):run.cv_verified_fit(folder)
                save_json(folder/'complete.json',dict(result,evaluation_labels_available=True))
                with self.assertRaises(AssertionError):run.cv_verified_fit(folder)
                save_json(folder/'complete.json',result);np.save(folder/'prediction.npy',[.9,.2])
                with self.assertRaises(AssertionError):run.cv_verified_fit(folder)

    def test_bootstrap_weighted_auc_matches_exact_tie_aware_auc(self):
        from sklearn.metrics import roc_auc_score
        y=np.array([0,1,0,1,1,0]);p=np.array([.1,.2,.2,.4,.4,.8]);weights=np.array([2,3,1,2,4,5])
        _,code=np.unique(p,return_inverse=True);positive=np.flatnonzero(y);negative=np.flatnonzero(y==0)
        actual=weighted_rank_auc(code,positive,negative,weights[positive],weights[negative],int(code.max())+1)
        self.assertAlmostEqual(actual,roc_auc_score(y,p,sample_weight=weights),places=14)

    def test_gate_requires_both_seeds_convergence_and_full_oof(self):
        seed=dict(mean_delta_auc=.0006,positive_folds=2,worst_delta_auc=-.0001)
        self.assertFalse(practical_gate({'42':seed})['passed'])
        self.assertFalse(practical_gate({'42':seed,'2026':seed},valid=False)['passed'])
        self.assertTrue(practical_gate({'42':seed,'2026':seed})['passed'])


if __name__=='__main__':unittest.main()
