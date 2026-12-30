"""Operational regression tests. Synthetic checkpoints/metrics exist only in temporary dirs.

No main estimator fits, no competition-test read, no altered model settings or memory guards.
"""
from contextlib import nullcontext
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scripts import run_classical_ml_benchmark as s


class RecoveryTests(unittest.TestCase):
    def test_run_always_generates_report_and_report_flag_never_trains(self):
        with patch.object(s,'SessionLock',return_value=nullcontext()), patch.object(s,'run') as run, patch.object(s,'report') as report:
            s.main(['--run']);run.assert_called_once();report.assert_called_once()
            run.reset_mock();report.reset_mock()
            s.main(['--run','--report']);run.assert_called_once();report.assert_called_once()
            run.reset_mock();report.reset_mock()
            s.main(['--report']);run.assert_not_called();report.assert_called_once()
            run.side_effect=RuntimeError('simulated interrupt');report.reset_mock()
            with self.assertRaisesRegex(RuntimeError,'simulated'):s.main(['--run'])
            report.assert_called_once()

    def test_session_lock_releases_and_prevents_overlap(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(s,'OUT',Path(tmp)):
            with s.SessionLock():
                with self.assertRaisesRegex(RuntimeError,'phiên thứ hai'):
                    with s.SessionLock():pass
            with s.SessionLock():pass

    def test_telemetry_torn_tail_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'resource.jsonl';p.write_bytes(b'{"a":1}\n{"a":')
            self.assertEqual(s.telemetry_records(p),[{'a':1}])
            p.write_bytes(b'{"a":1}\n{bad}\n')
            with self.assertRaises(json.JSONDecodeError):s.telemetry_records(p)
            self.assertEqual(s.telemetry_records(Path(tmp)/'missing'),[])

    def test_atomic_csv_preserves_previous_on_publish_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'oof.csv';s.atomic_csv(pd.DataFrame({'p':[.1,.2]}),p);before=p.read_bytes()
            with patch.object(s.os,'replace',side_effect=PermissionError('locked')):
                with self.assertRaises(PermissionError):s.atomic_csv(pd.DataFrame({'p':[.3]}),p)
            self.assertEqual(p.read_bytes(),before);self.assertFalse(list(Path(tmp).glob('*.tmp')))

    def test_factory_all_five_installed_apis_without_fit(self):
        for name in s.ORDER:
            model=s.factory(name)
            for key,value in s.CONFIGS[name].items():self.assertEqual(model.get_params()[key],value)
        self.assertEqual(s.factory('xgboost',inner=True).get_params()['early_stopping_rounds'],100)
        refit=s.factory('xgboost',rounds=31)
        self.assertEqual(refit.get_params()['n_estimators'],31)
        self.assertIsNone(refit.get_params().get('early_stopping_rounds'))


class SavedFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name);(self.out/'fits').mkdir()
        self.protocol=self.out/'benchmark_protocol.json';self.protocol.write_text('{"synthetic_fixture_only":true}',encoding='utf-8')
        self.truth=pd.DataFrame({'id':np.arange(100,112),'is_fraud':[0,1]*6})
        self.splits={}
        for fold in [1,2,3]:
            vi=np.arange((fold-1)*4,fold*4);ti=np.setdiff1d(np.arange(12),vi)
            self.splits.update({f'outer_train_{fold}':ti,f'outer_valid_{fold}':vi,
                                f'inner_train_{fold}':ti[:4],f'inner_valid_{fold}':ti[4:]})
        original=s.OUT
        self.refs=s.read(original/'split_verification.json')
        s.publish(self.out/'split_verification.json',self.refs)
        s.publish(self.out/'run_state.json',dict(status='code_ready_training_pending'))
        s.publish(self.out/'xgboost_dependency.json',dict(status='available'))
        for target,value in [('OUT',self.out),('PROTOCOL',self.protocol),('cv_splits',lambda seed:self.splits)]:
            p=patch.object(s,target,value);p.start();self.addCleanup(p.stop)

    def fixture_fit(self,name,fold,mode='outer',status='complete',telemetry=True):
        fit_id=f'{name}_fold{fold}_{mode}';folder=self.out/'fits'/fit_id;folder.mkdir()
        prefix='inner' if mode=='inner' else 'outer'
        ti=self.splits[f'{prefix}_train_{fold}'];vi=self.splits[f'{prefix}_valid_{fold}']
        job=dict(fit_id=fit_id,model=name,fold=fold,mode=mode,protocol_sha256=s.sha256(self.protocol),remaining_seconds=70)
        if name=='xgboost' and mode=='outer':job['rounds']=7
        s.publish(folder/'job.json',job)
        # Integrity fixture only. This is intentionally NOT a fitted estimator.
        s.atomic_model(folder/'pipeline.joblib',{'synthetic_integrity_fixture_only':True})
        pred=np.full(len(vi),.5) if name=='dummy' else np.where(self.truth.is_fraud.to_numpy()[vi],.8,.2)
        np.save(folder/'prediction.npy',pred)
        s.publish(folder/'preprocessing.json',{'synthetic_fixture_only':True})
        s.publish(folder/'complexity.json',dict(boosted_rounds=7,synthetic_fixture_only=True))
        required=['pipeline.joblib','prediction.npy','preprocessing.json','complexity.json']
        if mode=='inner':s.publish(folder/'inner_curve.json',[.7]*7);required.append('inner_curve.json')
        meta=dict(fit_id=fit_id,model=name,fold=fold,mode=mode,protocol_sha256=s.sha256(self.protocol),job_sha256=s.sha256(folder/'job.json'),
            files={n:s.sha256(folder/n) for n in required},training_rows=len(ti),validation_rows=len(vi),original_variables=24,encoded_columns=24,
            training_index_sha256=s.index_hash(ti),validation_index_sha256=s.index_hash(vi),reload_parity=0.,outer_eval_set_used=False,
            validation_labels_in_fit=mode=='inner',convergence_status='cap_hit_inconclusive' if mode=='inner' else 'completed',warnings=[],
            selected_rounds=7 if name=='xgboost' else None,train_auc=.8,fit_seconds=.5,preprocessing_seconds=.1,
            estimator_fit_seconds=.4,prediction_seconds=.02,training_matrix_bytes=1024)
        s.publish(folder/'complete.json',meta)
        s.publish(folder/'supervisor_result.json',dict(wall_seconds=.9,exit_code=0,reason=None))
        if telemetry:
            state=dict(rss_bytes=1024,private_bytes=2048,available_ram_bytes=4*1024**3,elapsed_seconds=.9)
            (folder/'supervisor_resources.jsonl').write_text(json.dumps(state)+'\n',encoding='utf-8')
        return dict(fit_id=fit_id,model=name,fold=fold,mode=mode,status=status,wall_seconds=.9,
                    metadata_sha256=s.sha256(folder/'complete.json'))

    def test_verified_checkpoint_rejects_missing_files_and_changed_predictions(self):
        row=self.fixture_fit('dummy',1);folder=self.out/'fits'/row['fit_id']
        s.verified_fit(folder)
        meta=s.read(folder/'complete.json');meta['files']={};s.publish(folder/'complete.json',meta)
        with self.assertRaisesRegex(AssertionError,'artifact set'):s.verified_fit(folder)
        meta['files']={n:s.sha256(folder/n) for n in ['pipeline.joblib','prediction.npy','preprocessing.json','complexity.json']}
        s.publish(folder/'complete.json',meta);np.save(folder/'prediction.npy',np.full(4,np.nan))
        meta['files']['prediction.npy']=s.sha256(folder/'prediction.npy');s.publish(folder/'complete.json',meta)
        with self.assertRaises(AssertionError):s.verified_fit(folder)

    def test_reconcile_sealed_checkpoint_without_retraining(self):
        row=self.fixture_fit('dummy',1,status='started');folder=self.out/'fits'/row['fit_id'];before=s.sha256(folder/'pipeline.joblib')
        with patch.object(s,'factory',side_effect=AssertionError('No fit allowed')):
            self.assertTrue(s.reconcile_ledger([row]))
        self.assertEqual(row['status'],'complete');self.assertTrue(row['recovered_sealed_checkpoint'])
        self.assertEqual(s.sha256(folder/'pipeline.joblib'),before)

    def test_missing_end_time_is_nr_and_conservative_budget(self):
        row=self.fixture_fit('dummy',1,status='started');(self.out/'fits'/row['fit_id']/'supervisor_result.json').unlink()
        self.assertTrue(s.reconcile_ledger([row]));self.assertIsNone(row['wall_seconds'])
        self.assertEqual(s.consumed_seconds([row]),70)

    def test_incomplete_attempt_preserved_and_never_retried(self):
        folder=self.out/'fits/dummy_fold1_outer';folder.mkdir();(folder/'partial.txt').write_text('keep',encoding='utf-8')
        row=dict(fit_id=folder.name,model='dummy',fold=1,mode='outer',status='started')
        with patch.object(s,'supervise_pilot',side_effect=AssertionError('No retry')):
            self.assertFalse(s.reconcile_ledger([row]))
        self.assertEqual(s.read(self.out/'run_state.json')['status'],'recovery_required')
        self.assertEqual((folder/'partial.txt').read_text(encoding='utf-8'),'keep')

    def test_resume_skips_every_verified_completed_fit_even_if_ram_low(self):
        ledger=[self.fixture_fit(name,fold,mode) for name in s.ORDER for fold in [1,2,3]
                for mode in (['inner','outer'] if name=='xgboost' else ['outer'])]
        s.save_ledger(ledger)
        with (patch.object(s,'verify',return_value={}), patch.object(s,'sample',side_effect=AssertionError('No new fit/resource probe')),
              patch.object(s,'supervise_pilot',side_effect=AssertionError('Completed fit must not rerun'))):
            s.run()
        self.assertEqual(s.read(self.out/'run_state.json')['status'],'complete')
        self.assertEqual(s.read(self.out/'fit_ledger.json'),ledger)

    def test_resource_stop_before_first_fit_preserves_empty_ledger(self):
        s.save_ledger([])
        with (patch.object(s,'verify',return_value={}), patch.object(s,'sample',return_value=dict(available_ram_bytes=s.MIN_RAM-1,rss_bytes=1024)),
              patch.object(s,'supervise_pilot',side_effect=AssertionError('No launch below guard'))):
            s.run()
        self.assertEqual(s.read(self.out/'fit_ledger.json'),[])
        self.assertEqual(s.read(self.out/'run_state.json')['status'],'resource_blocked')

    def test_smoke_memory_exit_is_resource_blocked_not_dependency_failure(self):
        s.save_ledger([])
        s.publish(self.out/'xgboost_dependency.json',dict(status='imported_smoke_pending_resources'))
        def supervise(folder,*args,**kwargs):
            s.publish(folder/'worker_failure.json',dict(status='resource_blocked',reason='Available RAM < hard2GiB training guard'))
            return dict(exit_code=70,reason=None,wall_seconds=.1)
        with patch.object(s,'ROOT',self.out), patch.object(s,'supervise_pilot',side_effect=supervise):
            self.assertFalse(s.guarded_xgb_smoke(10))
        self.assertEqual(s.read(self.out/'run_state.json')['status'],'resource_blocked')
        self.assertEqual(s.read(self.out/'xgboost_dependency.json')['status'],'imported_smoke_pending_resources')
        self.assertAlmostEqual(s.consumed_seconds([]),.1)

    def test_full_synthetic_oof_metrics_resource_aggregation_and_plots(self):
        ledger=[self.fixture_fit(name,fold,mode,telemetry=name=='logreg') for name in s.ORDER for fold in [1,2,3]
                for mode in (['inner','outer'] if name=='xgboost' else ['outer'])]
        s.save_ledger(ledger)
        s.publish(self.out/'run_state.json',dict(status='complete'))
        s.publish(self.out/'code_readiness.json',dict(status='code_ready_training_pending'))
        original_read_csv=pd.read_csv
        def csv(path,*args,**kwargs):
            if Path(path)==s.ROOT/'data/raw/train.csv':return self.truth.copy()
            return original_read_csv(path,*args,**kwargs)
        with patch.object(s,'verify',return_value={}), patch.object(s.pd,'read_csv',side_effect=csv):
            summary=s.collect_results()
        for name in s.ORDER:
            oof=original_read_csv(self.out/f'oof_{name}_seed42.csv')
            np.testing.assert_array_equal(oof.id,self.truth.id);np.testing.assert_array_equal(oof.y_true,self.truth.is_fraud)
            self.assertEqual(oof.fold.value_counts().to_dict(),{1:4,2:4,3:4})
            self.assertEqual(oof.row_index.tolist(),list(range(12)))
            row=summary[summary.model==name].iloc[0]
            expected=s.metric(oof.y_true,oof.prediction)
            self.assertAlmostEqual(row.pooled_oof_auc,expected['roc_auc'])
            self.assertAlmostEqual(row.pooled_oof_ap,expected['average_precision'])
            self.assertAlmostEqual(row.mean_cv_auc,np.mean([s.metric(g.y_true,g.prediction)['roc_auc'] for _,g in oof.groupby('fold')]))
            if name=='logreg':
                self.assertEqual(row.peak_ram_bytes,1024)
                self.assertEqual(row.minimum_available_ram_bytes,4*1024**3)
            else:self.assertTrue(pd.isna(row.peak_ram_bytes))  # Missing telemetry is NR, never max([]) or zero.
        self.assertAlmostEqual(summary[summary.model=='xgboost'].iloc[0].total_fit_seconds,3.)
        resource=s.read(self.out/'resource_usage.json')
        lr=next(r for r in resource['algorithms'] if r['model']=='logreg')
        self.assertEqual(lr['peak_ram_bytes'],1024);self.assertEqual(lr['minimum_available_ram_bytes'],4*1024**3)
        self.assertAlmostEqual(lr['wall_seconds'],2.7)
        self.assertEqual(s.read(self.out/'code_readiness.json')['status'],'code_ready_training_complete')
        self.assertEqual(s.read(self.out/'code_readiness.json')['pending_empirical_verification'],[])
        self.assertEqual(len(original_read_csv(self.out/'paired_comparison.csv')),15)
        s.plot_benchmark(summary)
        self.assertGreater((self.out/'benchmark_comparison.png').stat().st_size,1000)


if __name__=='__main__':unittest.main()
