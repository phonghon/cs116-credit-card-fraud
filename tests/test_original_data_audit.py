"""Executed E24 safety, mathematical and actual checkpoint tests."""
import csv,json,tempfile,unittest,sqlite3,gc
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import src.original_data_audit as a

class EvidenceTests(unittest.TestCase):
    def test_candidate_dedup_and_version_preservation(self):
        rows=[dict(url='https://www.kaggle.com/datasets/a/b/',version=5),dict(url='https://www.kaggle.com/datasets/a/b#x',version=5),dict(url='https://www.kaggle.com/datasets/a/b',version=4)]
        self.assertEqual(len(a.deduplicate_candidates(rows)),2)
    def test_similarity_does_not_verify_source(self):
        self.assertFalse(a.provenance_eligible(dict(tier='C',exact_asset_confirmed=True,version_known=True)))
    def test_official_asset_requires_version(self):
        self.assertFalse(a.provenance_eligible(dict(tier='A',exact_asset_confirmed=True,version_known=False)))
    def test_confirmed_exact_asset_version(self):
        self.assertTrue(a.provenance_eligible(dict(tier='A',exact_asset_confirmed=True,version_known=True)))
    def test_rules_missing_is_not_permission(self):
        self.assertFalse(a.permission_status({},dict(permitted=True,version_known=True)))
    def test_license_unknown_is_not_permission(self):
        self.assertFalse(a.permission_status(dict(external_data_conditionally_permitted=True,source_copy_verified=True),{}))
    def test_supplied_rules_and_pinned_license(self):
        self.assertTrue(a.permission_status(dict(external_data_conditionally_permitted=True,source_copy_verified=True),dict(permitted=True,version_known=True)))
    def test_audit_cannot_promote_plausible_candidate(self):
        self.assertEqual(a.audit_decision(dict(tier='C'),{},{}),'source_not_verified')
    def test_unresolved_leakage_blocks_even_confirmed_source(self):
        s=dict(tier='A',exact_asset_confirmed=True,version_known=True,critical_leakage_unresolved=True)
        self.assertEqual(a.audit_decision(s,dict(external_data_conditionally_permitted=True,source_copy_verified=True),dict(permitted=True,version_known=True)),'leakage_risk_unresolved')
    def test_units_and_semantics_are_checked(self):
        with self.assertRaises(ValueError):a.validate_mapping({'amount':dict(unit='EUR',meaning='amount')},{'amount_usd':dict(unit='USD',meaning='amount')},{'amount':'amount_usd'})
    def test_explicit_compatible_mapping(self):
        self.assertTrue(a.validate_mapping({'a':dict(unit='USD',kind='numeric')},{'b':dict(unit='USD',kind='numeric')},{'a':'b'}))

class DataTests(unittest.TestCase):
    def row(self,value='1',category='A'):
        return {**{c:value for c in a.NUMERIC},**{c:category for c in a.CATEGORICAL}}
    def test_duplicate_key_excludes_id_and_target(self):
        first={**self.row(),'id':'1','is_fraud':'0'};second={**self.row(),'id':'2','is_fraud':'1'}
        self.assertEqual(a.feature_signature(first),a.feature_signature(second))
    def test_exact_decimal_equality_not_float_rounding(self):
        self.assertEqual(a.feature_signature(self.row('1.00')),a.feature_signature(self.row('1')))
        self.assertNotEqual(a.feature_signature(self.row('1.00000000000000001')),a.feature_signature(self.row('1')))
    def test_category_none_is_not_missing(self):
        self.assertNotEqual(a.feature_signature(self.row(category='None')),a.feature_signature(self.row(category='')))
    def test_delimiters_cannot_collide(self):
        r,s=self.row(),self.row();r[a.CATEGORICAL[0]]='A|B';r[a.CATEGORICAL[1]]='C';s[a.CATEGORICAL[0]]='A';s[a.CATEGORICAL[1]]='B|C'
        self.assertNotEqual(a.feature_signature(r),a.feature_signature(s))
    def test_nonfinite_numeric_rejected(self):
        with self.assertRaises(ValueError):a.feature_signature(self.row('NaN'))
    def test_domain_label_construction_no_fraud_labels(self):
        np.testing.assert_array_equal(a.domain_labels(3,2),[0,0,0,1,1])
    def test_feature_generation_rejects_fraud_target(self):
        rows=pd.DataFrame([{**self.row(),'is_fraud':1}])
        with self.assertRaises(ValueError):a.domain_feature_matrix(rows,{c:{'A':0} for c in a.CATEGORICAL})
    def test_feature_generation_unknown_category_unseen(self):
        frame=pd.DataFrame([self.row(category='B')]);x=a.domain_feature_matrix(frame,{c:{'A':0} for c in a.CATEGORICAL})
        self.assertTrue(np.isnan(x[:,len(a.NUMERIC):]).all())
    def test_train_only_vocabulary_does_not_learn_heldout(self):
        vocabulary={c:{'A':0} for c in a.CATEGORICAL};before=json.dumps(vocabulary,sort_keys=True)
        a.domain_feature_matrix(pd.DataFrame([self.row(category='ONLY_VALIDATION')]),vocabulary)
        self.assertEqual(json.dumps(vocabulary,sort_keys=True),before)
    def test_live_saved_inner_outer_splits(self):
        for seed,path in [(42,'stage2/cv_splits.npz'),(2026,'stage3a/cv_splits_seed2026.npz')]:
            with np.load(a.ROOT/'results/evaluations'/path) as split:self.assertTrue(a.validate_splits(split,699960))
    def test_seed3407_refused(self):
        with self.assertRaises(ValueError):a.assert_development_seed(3407)
    def test_OOF_duplicates_and_target_misalignment_rejected(self):
        truth=pd.DataFrame(dict(id=np.arange(3),is_fraud=[0,1,0]));split={f'outer_valid_{i+1}':np.array([i]) for i in range(3)}
        good=pd.DataFrame(dict(id=np.arange(3),y_true=[0,1,0],fold=[1,2,3],prediction=[.1,.8,.2]));self.assertTrue(a.validate_oof(good,truth,split))
        bad=good.copy();bad.loc[2,'id']=1
        with self.assertRaises(AssertionError):a.validate_oof(bad,truth,split)
        bad=good.copy();bad.loc[0,'y_true']=1
        with self.assertRaises(AssertionError):a.validate_oof(bad,truth,split)
    def test_fixed_logit_blends(self):
        from scipy.special import expit,logit
        p,q=np.array([.1,.8]),np.array([.4,.6])
        np.testing.assert_allclose(a.fixed_blend(p,q,'R24-A'),expit(.9*logit(p)+.1*logit(q)),rtol=0,atol=1e-15)
        np.testing.assert_allclose(a.fixed_blend(p,q,'R24-B'),expit(.75*logit(p)+.25*logit(q)),rtol=0,atol=1e-15)
    def test_bootstrap_preserves_fold_target_counts(self):
        f=np.repeat([1,2,3],8);y=np.tile([0,0,0,0,0,0,1,1],3);ix=a.stratified_bootstrap_indices(f,y,np.random.default_rng(2401))
        for fold in (1,2,3):
            for target in (0,1):self.assertEqual(np.sum((f==fold)&(y==target)),np.sum((f[ix]==fold)&(y[ix]==target)))
    def test_SQLite_overlap_conflicts_and_exact_resume(self):
        with tempfile.TemporaryDirectory(prefix='cs116_e24_test_') as name:
            root=Path(name);out=root/'out';raw=root/'data/raw';raw.mkdir(parents=True);out.mkdir()
            for domain,rows in [('train',[(self.row('1.00'),0),(self.row('1'),1),(self.row('2'),0)]),('test',[(self.row('1'),None),(self.row('3','B'),None)])]:
                with (raw/(domain+'.csv')).open('w',newline='',encoding='utf8') as stream:
                    fields=['id',*a.FEATURES]+(['is_fraud'] if domain=='train' else []);w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
                    for i,(r,label) in enumerate(rows):w.writerow(dict(id=i,**r,**({'is_fraud':label} if label is not None else {})))
            original_save=a.save
            def interrupt(path,obj):
                if Path(path).name=='scan_progress.json':raise InterruptedError('Simulated shutdown after committed checkpoint')
                return original_save(path,obj)
            with patch.multiple(a,ROOT=root,OUT=out,COUNTS=dict(train=3,test=2)):
                with patch.object(a,'save',side_effect=interrupt):
                    with self.assertRaises(InterruptedError):a.scan_competition(2)
                gc.collect();a.scan_competition(2)
                dup=pd.read_csv(out/'duplicate_analysis.csv');conf=pd.read_csv(out/'label_conflicts.csv')
                self.assertEqual(int(dup.loc[dup.scope=='within_train','duplicate_groups'].iloc[0]),1)
                self.assertEqual(int(dup.loc[dup.scope=='train_test_overlap','unique_feature_vectors'].iloc[0]),1)
                self.assertTrue(conf.contradictory_labels.all());self.assertEqual(conf.fraud_rate.iloc[0],.5)
                a.scan_competition(2)
                db=sqlite3.connect(out/'structural_audit.sqlite');self.assertEqual(db.execute('SELECT SUM(ntrain),SUM(ntest) FROM groups').fetchone(),(3,2));db.close()
            gc.collect()
    def test_LightGBM_checkpoint_continue_parity(self):
        import lightgbm as lgb
        rng=np.random.default_rng(2401);x=rng.normal(size=(256,4));y=(x[:,0]+x[:,1]>.2).astype(int);params={**a.DOMAIN_PARAMS,'min_data_in_leaf':5}
        full=lgb.train(params,lgb.Dataset(x,label=y),num_boost_round=20)
        first=lgb.train(params,lgb.Dataset(x,label=y),num_boost_round=10)
        with tempfile.TemporaryDirectory(prefix='cs116_e24_lgb_') as name:
            path=Path(name)/'cp.txt';first.save_model(str(path));loaded=lgb.Booster(model_file=str(path));resumed=lgb.train(params,lgb.Dataset(x,label=y),num_boost_round=10,init_model=loaded)
            np.testing.assert_allclose(full.predict(x,num_threads=2),resumed.predict(x,num_threads=2),rtol=0,atol=1e-12)
    def test_resource_policy_has_no_available_RAM_gate(self):
        import inspect
        source=inspect.getsource(a.monitored)
        self.assertNotIn('available <',source);self.assertNotIn('available <=',source)

class OperationsTests(unittest.TestCase):
    def test_completed_stage_is_reused_without_calling_work(self):
        import importlib.util
        path=a.ROOT/'scripts/run_original_data_audit.py';spec=importlib.util.spec_from_file_location('e24_test_runner',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix='cs116_e24_stage_') as name:
            root=Path(name);out=root/'out';out.mkdir();(out/'result.json').write_text('{}')
            with patch.multiple(module,ROOT=root,OUT=out):
                ledger=module.StageLedger(out/'ledger.json');calls=[]
                ledger.execute('synthetic',lambda:(calls.append(1) or ['result.json']));ledger.execute('synthetic',lambda:(_ for _ in ()).throw(AssertionError('Completed work rerun')))
                self.assertEqual(calls,[1])
                (out/'result.json').write_text('{"corrupted":true}')
                with self.assertRaises(AssertionError):ledger.execute('synthetic',lambda:[])
    def test_historical_integrity_current_raw_data(self):
        baseline=a.read(a.OUT/'historical_input_manifest.json')
        for name in ['data/raw/train.csv','data/raw/test.csv','notebooks/23_target_first_gpt2.ipynb']:
            key=next(k for k in baseline if Path(k)==Path(name));self.assertEqual(a.sha256(a.ROOT/key),baseline[key])
    def test_notebook_report_only_cells(self):
        from src.original_data_reporting import notebook
        nb=notebook();code='\n'.join(c.source for c in nb.cells if c.cell_type=='code')
        self.assertNotIn('.fit(',code);self.assertNotIn('subprocess',code);self.assertNotIn('--run',code)
        self.assertEqual(len([c for c in nb.cells if c.cell_type=='markdown'])-1,28)

if __name__=='__main__':unittest.main()
