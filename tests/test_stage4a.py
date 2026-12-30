"""Kiểm tra protocol, convergence, boundaries, resume và artifacts thật."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts import run_stage4a as s
from src import shallow_training as train
from src.shallow_reporting import select_configuration,ranking_diagnostics


class Stage4Tests(unittest.TestCase):
    def setUp(self):self.protocol=s.cv.read_json(s.PROTOCOL)

    def test_locked_grid_and_parameters(self):
        self.assertEqual(self.protocol['grid'],{'S1':{'num_leaves':2,'max_depth':1},'S2':{'num_leaves':4,'max_depth':2},'S3':{'num_leaves':8,'max_depth':3},'S4':{'num_leaves':15,'max_depth':4}})
        self.assertEqual(self.protocol['outer_seeds'],[42,2026])
        for c in self.protocol['grid']:
            params=s.parameters(self.protocol,c)
            for k,v in self.protocol['baseline_parameters'].items():
                if k not in ['num_leaves','max_depth','n_estimators']:self.assertEqual(params[k],v)
            self.assertEqual(params['n_estimators'],6000);self.assertEqual(params['min_child_samples'],50)
        with self.assertRaises(ValueError):s.parameters(self.protocol,'S5')
        lock=s.cv.read_json(s.OUT/'experiment_config.json')
        self.assertEqual(s.sha256(s.PROTOCOL),lock['protocol_sha256'])
        self.assertEqual(self.protocol,lock['protocol'])

    def test_convergence_uses_stop_event_not_just_round_ratio(self):
        cap=train.convergence(100,6000,6000,6000)
        self.assertTrue(cap['cap_limited']);self.assertFalse(cap['early_stopping_triggered'])
        self.assertLess(cap['round_ratio'],.9)
        early=train.convergence(5700,5900,6000,5900)
        self.assertTrue(early['early_stopping_triggered']);self.assertFalse(early['cap_limited']);self.assertTrue(early['near_cap_warning'])
        self.assertEqual(train.convergence(100,300,6000,300)['convergence_status'],'no_cap_warning')

    def test_real_callback_on_tiny_inner_data(self):
        # Synthetic unit test, không dùng train/outer samples của cuộc thi.
        x=pd.DataFrame({'x':np.tile(np.arange(100),4)});y=(x.x>=50).astype('uint8').to_numpy()
        params=s.parameters(self.protocol,'S1')
        early,curve=train.inner_fit(x.iloc[:300],y[:300],x.iloc[300:],y[300:],dict(params,n_estimators=10),2)
        self.assertTrue(early['early_stopping_triggered']);self.assertEqual(len(curve),3)
        cap,curve=train.inner_fit(x.iloc[:300],y[:300],x.iloc[300:],y[300:],dict(params,n_estimators=4),200)
        self.assertTrue(cap['cap_limited']);self.assertFalse(cap['early_stopping_triggered'])
        self.assertLess(cap['round_ratio'],.9)
        pred,_,_,info=train.outer_fit(x.iloc[:300],y[:300],x.iloc[300:],params,3)
        self.assertEqual(info['tree_count'],3);self.assertEqual(info['actual_depth_max'],1);self.assertEqual(info['actual_leaves_max'],2)
        self.assertTrue(np.isfinite(pred).all())

    def test_registered_selection_boundaries(self):
        stats={str(seed):dict(delta_mean_auc_vs_tuned=.0005,positive_folds_vs_tuned=2,minimum_fold_delta_auc_vs_tuned=-.001,mean_fold_rank_difference=.01) for seed in [42,2026]}
        rows=[dict(seed=seed,fold=f,cap_limited=False,early_stopping_triggered=True,convergence_status='no_cap_warning') for seed in [42,2026] for f in [1,2,3]]
        self.assertEqual(select_configuration(stats,rows,self.protocol)['status'],'improvement_candidate')
        stats['42']['minimum_fold_delta_auc_vs_tuned']=-.00100001
        self.assertEqual(select_configuration(stats,rows,self.protocol)['status'],'diversity_candidate')
        rows[0]['cap_limited']=True
        self.assertEqual(select_configuration(stats,rows,self.protocol)['status'],'inconclusive_due_to_cap')
        rows[0]['cap_limited']=False
        stats['42']['delta_mean_auc_vs_tuned']=-.00100001
        self.assertEqual(select_configuration(stats,rows,self.protocol)['status'],'not_selected')
        self.assertEqual(select_configuration({'42':stats['42']},rows,self.protocol)['status'],'blocked_or_failed')

    def test_inner_outer_label_and_vocabulary_boundaries(self):
        frame=pd.DataFrame({'x':np.arange(300),'cat':pd.Categorical(['common']*300,categories=['common','inner_valid_only','outer_valid_only'])})
        y=np.tile([0,1],150);cfg=dict(n_splits=3,seed=42,inner_validation_fraction=.2,early_stopping_rounds=200,minimum_phase_available_mib=0,config_id='S1',experiment_name='unit')
        splits=s.cv.make_splits(y,cfg);ti,vi,it,iv=[splits[f'{k}_1'] for k in ['outer_train','outer_valid','inner_train','inner_valid']]
        frame.loc[iv,'cat']='inner_valid_only';frame.loc[vi,'cat']='outer_valid_only'
        model_info=dict(tree_count=3,actual_depth_max=1,actual_leaves_max=2)
        def inner(tx,ty,vx,vy,p,patience):
            np.testing.assert_array_equal(tx.index,it);np.testing.assert_array_equal(vx.index,iv);np.testing.assert_array_equal(ty,y[it]);np.testing.assert_array_equal(vy,y[iv])
            self.assertEqual(list(tx.cat.cat.categories),['common']);self.assertTrue(vx.cat.isna().all())
            return dict(**train.convergence(3,203,6000,203),inner_best_auc=.7,inner_training_auc=.8,inner_training_seconds=.01,inner_model=model_info),[.5]*203
        def outer(tx,ty,vx,p,rounds):
            np.testing.assert_array_equal(tx.index,ti);np.testing.assert_array_equal(vx.index,vi);np.testing.assert_array_equal(ty,y[ti]);self.assertEqual(rounds,3)
            self.assertNotIn('outer_valid_only',tx.cat.cat.categories);self.assertTrue(vx.cat.isna().all())
            return np.linspace(.01,.99,len(vi)),.01,.8,model_info
        with tempfile.TemporaryDirectory() as folder,patch.object(train,'inner_fit',side_effect=inner),patch.object(train,'outer_fit',side_effect=outer):
            row,_=train.run_fold(frame,y,splits,1,'lightgbm',s.parameters(self.protocol,'S1'),dict(cfg,output_dir=folder))
            self.assertEqual(row['best_iteration'],3)

    def test_resume_reuses_completed_experiment(self):
        y=np.tile([0,1],150);frame=pd.DataFrame({'x':np.arange(300)});cfg=dict(n_splits=3,seed=42,inner_validation_fraction=.2)
        splits=s.cv.make_splits(y,cfg)
        def fold_run(frame,y,splits,fold,*args):
            idx=splits[f'outer_valid_{fold}'];p=np.linspace(.01,.99,len(idx))
            return dict(fold=fold,roc_auc=roc_auc_score(y[idx],p),average_precision=average_precision_score(y[idx],p),best_iteration=3,training_seconds=.01),p
        with tempfile.TemporaryDirectory() as folder,patch.object(s.cv,'OUT',Path(folder)),patch.object(s.cv,'run_fold',side_effect=fold_run) as fit:
            for _ in range(2):s.cv.run_experiment('unit','lightgbm',frame,y,np.arange(len(y)),splits,{},cfg)
            self.assertEqual(fit.call_count,3)

    def test_real_artifacts_and_per_fold_correlations(self):
        truth=pd.read_csv(s.ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);completed=0
        correlations=pd.read_csv(s.OUT/'prediction_correlation.csv') if (s.OUT/'prediction_correlation.csv').exists() else None
        for cid,grid in self.protocol['grid'].items():
            for seed in self.protocol['outer_seeds']:
                name=f"shallow_{grid['num_leaves']}_seed{seed}";path=s.OUT/f'oof_{name}.csv'
                if not path.exists():continue
                completed+=1;splits,_,_=s.reference(seed);rows=s.cv.read_json(s.OUT/f'fold_results_{name}.json');oof=pd.read_csv(path)
                tuned=pd.read_csv(s.ROOT/f'results/evaluations/stage3b/oof_lightgbm_hpo_seed{seed}.csv')
                s.cv.validate_splits(splits,truth.is_fraud.to_numpy());s.cv.validate_oof(oof,truth.is_fraud.to_numpy(),splits,rows);np.testing.assert_array_equal(oof.id,truth.id)
                for r in rows:
                    self.assertEqual(r['parameters'],s.parameters(self.protocol,cid))
                    for key in ['inner_schema','outer_schema']:self.assertEqual(r[key]['features'],self.protocol['features'])
                    curve=s.cv.read_json(Path(r['learning_curve']))
                    self.assertEqual(len(curve['inner_validation_auc']),r['evaluated_rounds']);self.assertLessEqual(r['evaluated_rounds'],6000)
                    self.assertAlmostEqual(max(curve['inner_validation_auc']),r['inner_best_auc'],places=10)
                    self.assertAlmostEqual(curve['inner_validation_auc'][r['best_iteration']-1],r['inner_best_auc'],places=10)
                    self.assertEqual(r['outer_model']['tree_count'],r['best_iteration'])
                    self.assertEqual(r['inner_model']['tree_count'],r['best_iteration'])
                    self.assertLessEqual(r['outer_model']['actual_depth_max'],grid['max_depth']);self.assertLessEqual(r['outer_model']['actual_leaves_max'],grid['num_leaves'])
                    idx=splits[f'outer_valid_{r["fold"]}'];actual=ranking_diagnostics(oof.prediction.to_numpy()[idx],tuned.prediction.to_numpy()[idx])
                    saved=correlations.loc[(correlations.config_id==cid)&(correlations.seed==seed)&(correlations.fold==r['fold'])].iloc[0]
                    self.assertAlmostEqual(actual['spearman'],saved.spearman,places=12)
        if not completed:self.skipTest('Chưa có shallow experiment hoàn tất')
        if s.cv.read_json(s.OUT/'run_state.json')['status']=='complete':self.assertEqual(completed,8)

    def test_previous_stages_preserved(self):s.preserve()


if __name__=='__main__':unittest.main(verbosity=2)
