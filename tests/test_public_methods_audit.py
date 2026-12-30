"""E16 tests: JSON treated as data, OOF integrity and score math. Zero estimator fits."""
import ast,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.special import expit
from src.public_methods_sources import parse_notebook,discover_sources,method_registry
from src.public_methods_math import (align_oof,index_hash,verify_splits,metrics,rank_unit,logit,score_transform,
    blend_transformed,recipes,sampled_pairs,pair_diagnostic,composite_probability)
from scripts import run_public_methods_audit as s


def fixture():
    truth=pd.DataFrame(dict(id=np.arange(100,112),is_fraud=[0,1]*6));split={}
    fold=np.zeros(12,dtype=int)
    for f in [1,2,3]:
        vi=np.arange((f-1)*4,f*4);ti=np.setdiff1d(np.arange(12),vi);fold[vi]=f
        split.update({f'outer_train_{f}':ti,f'outer_valid_{f}':vi,f'inner_train_{f}':ti[:4],f'inner_valid_{f}':ti[4:]})
    frame=pd.DataFrame(dict(id=truth.id,row_index=np.arange(12),fold=fold,y_true=truth.is_fraud,prediction=np.where(truth.is_fraud,.8,.2),split_seed=42))
    return truth,split,frame


class SourceTests(unittest.TestCase):
    def test_parser_retains_indices_and_never_executes_public_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);p=folder/'public.ipynb';marker=folder/'FORBIDDEN'
            code=f"from pathlib import Path\nPath({str(marker)!r}).write_text('EXECUTED')\ndef evil(): return 42\n%pip install forbidden"
            data=dict(cells=[dict(cell_type='markdown',source=['# title']),dict(cell_type='code',source=[code],outputs=[dict(output_type='stream',text=['AUC0.95'])])])
            p.write_text(json.dumps(data),encoding='utf-8');before=p.read_bytes();parsed=parse_notebook(p)
            self.assertEqual(parsed['cells'][1]['cell_index'],1);self.assertEqual(parsed['cells'][0]['cell_type'],'markdown')
            self.assertEqual(parsed['cells'][1]['functions'][0]['name'],'evil')
            self.assertEqual(parsed['cells'][1]['outputs'][0]['text'],'AUC0.95')
            self.assertFalse(marker.exists());self.assertFalse(parsed['source_executed']);self.assertEqual(p.read_bytes(),before)

    def test_invalid_json_notebook_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.ipynb';p.write_text('{}',encoding='utf-8')
            with self.assertRaises(AssertionError):parse_notebook(p)

    def test_missing_sources_return_explicit_status(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(Path,'home',return_value=Path(tmp)):
            found=discover_sources(Path(tmp))
            self.assertTrue(all(r['status']=='public_source_missing' for r in found.values()))
            self.assertTrue(all(r['source_status']=='source_not_verified' for r in method_registry({})))

    def test_own_analysis_code_has_no_estimator_fit_or_public_exec(self):
        for path in ['src/public_methods_math.py','src/public_methods_sources.py','scripts/run_public_methods_audit.py','src/public_methods_reporting.py']:
            tree=ast.parse((s.ROOT/path).read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node,ast.Call):
                    if isinstance(node.func,ast.Attribute):self.assertNotIn(node.func.attr,['fit','fit_transform','train','execute_notebook'])
                    if isinstance(node.func,ast.Name):self.assertNotIn(node.func.id,['exec','eval','compile'])


class IntegrityTests(unittest.TestCase):
    def test_split_hashes_coverage_and_no_overlap(self):
        truth,split,_=fixture();expected={k:index_hash(v) for k,v in split.items()}
        verify_splits(split,expected,len(truth));split['outer_train_1']=split['outer_train_1'][::-1]
        with self.assertRaisesRegex(AssertionError,'hash'):verify_splits(split,expected,len(truth))

    def test_id_alignment_is_exact_after_reordering(self):
        truth,split,frame=fixture();a=align_oof(frame.iloc[::-1],truth,split,42)
        np.testing.assert_array_equal(a.id,truth.id);np.testing.assert_array_equal(a.prediction,frame.prediction)

    def test_duplicate_id_rejected(self):
        truth,split,f=fixture();f.loc[0,'id']=f.id.iloc[1]
        with self.assertRaisesRegex(AssertionError,'Duplicate'):align_oof(f,truth,split,42)

    def test_missing_id_rejected(self):
        truth,split,f=fixture()
        with self.assertRaisesRegex(AssertionError,'Missing'):align_oof(f.iloc[:-1],truth,split,42)

    def test_wrong_fold_rejected(self):
        truth,split,f=fixture();f.loc[0,'fold']=2
        with self.assertRaises(AssertionError):align_oof(f,truth,split,42)

    def test_wrong_target_rejected(self):
        truth,split,f=fixture();f.loc[0,'y_true']=1
        with self.assertRaises(AssertionError):align_oof(f,truth,split,42)

    def test_wrong_seed_and_nonfinite_probability_rejected(self):
        truth,split,f=fixture();f['split_seed']=2026
        with self.assertRaises(AssertionError):align_oof(f,truth,split,42)
        f['split_seed']=42;f.loc[0,'prediction']=np.nan
        with self.assertRaisesRegex(AssertionError,'Nonfinite'):align_oof(f,truth,split,42)
        f.loc[0,'prediction']=1.1
        with self.assertRaisesRegex(AssertionError,'probability'):align_oof(f,truth,split,42)

    def test_auc_ap_recomputation(self):
        truth,split,f=fixture();m=metrics(truth.is_fraud,f.prediction)
        self.assertEqual(m['roc_auc'],1.);self.assertEqual(m['average_precision'],1.)
        m=metrics(truth.is_fraud,np.ones(12)*.5)
        self.assertEqual(m['roc_auc'],.5);self.assertEqual(m['average_precision'],.5)


class MathematicsTests(unittest.TestCase):
    def test_monotonic_logit_preserves_single_model_auc(self):
        y=np.array([0,1,0,1,0,1]);p=np.array([.1,.3,.25,.6,.4,.8])
        self.assertEqual(metrics(y,p)['roc_auc'],metrics(y,logit(p))['roc_auc'])
        np.testing.assert_allclose(expit(logit(p)),p,rtol=0,atol=1e-15)

    def test_clipping_can_create_ties_and_is_explicit(self):
        p=np.array([1e-9,2e-9,.5,1.]);q=logit(p)
        self.assertTrue(np.isfinite(q).all());self.assertEqual(q[0],q[1])

    def test_average_rank_ties_are_deterministic(self):
        p=np.array([.8,.2,.2,.5]);expected=np.array([.875,.25,.25,.625])
        np.testing.assert_array_equal(rank_unit(p),expected)
        np.testing.assert_array_equal(rank_unit(p),rank_unit(p.copy()))

    def test_blend_weights_and_no_target_argument(self):
        a=np.array([.1,.7]);b=np.array([.3,.9]);v=blend_transformed([a,b],[.75,.25],'probability')
        np.testing.assert_allclose(v,[.15,.75])
        np.testing.assert_array_equal(blend_transformed([a],[1.],'probability'),a)
        with self.assertRaises(AssertionError):blend_transformed([a,b],[1.,1.],'probability')
        with self.assertRaises(AssertionError):blend_transformed([a,b],[1.1,-.1],'probability')

    def test_logit_blend_correct_and_member_order_preserved(self):
        a=np.array([.1,.2,.4]);b=np.array([.6,.7,.8]);wanted=expit(.75*logit(a)+.25*logit(b))
        actual=blend_transformed([score_transform(a,'logit'),score_transform(b,'logit')],[.75,.25],'logit')
        np.testing.assert_allclose(actual,wanted)
        np.testing.assert_allclose(blend_transformed([logit(b),logit(a)],[.25,.75],'logit'),wanted)

    def test_bounded_recipe_registry_unique_and_frozen(self):
        rows=recipes();self.assertEqual(len(rows),28);self.assertEqual(sum(r['pool']=='common42_2026' for r in rows),20)
        self.assertEqual(rows,recipes());self.assertTrue(all(abs(sum(r['weights'])-1)<1e-12 for r in rows))
        self.assertTrue(all(not r['final_submission_eligible'] for r in rows))
        self.assertTrue(all(r['status']=='diagnostic_only' for r in rows if r['space'] in ['rank','rank_logit']))

    def test_pairs_use_same_fold_shared_sample_and_chunks(self):
        truth,split,f=fixture();y=truth.is_fraud.to_numpy();idx=split['outer_valid_1']
        p,n=sampled_pairs(y,idx,101,166731);p2,n2=sampled_pairs(y,idx,101,166731)
        np.testing.assert_array_equal(p,p2);np.testing.assert_array_equal(n,n2)
        self.assertTrue(set(p)<=set(idx) and set(n)<=set(idx));self.assertTrue((y[p]==1).all() and (y[n]==0).all())
        a=f.prediction.to_numpy();b=1-a
        self.assertEqual(pair_diagnostic(a,b,p,n,1),pair_diagnostic(a,b,p,n,50))

    def test_pairwise_counts_match_exact_auc_for_full_toy_cartesian_set(self):
        y=np.array([1,1,0,0]);a=np.array([.9,.2,.4,.1]);b=np.array([.8,.7,.3,.9])
        p=np.repeat([0,1],2);n=np.tile([2,3],2);r=pair_diagnostic(a,b,p,n,1)
        self.assertEqual(r['sampled_auc_a1'],metrics(y,a)['roc_auc'])
        self.assertEqual(r['sampled_auc_challenger'],metrics(y,b)['roc_auc'])
        self.assertEqual(r['sampled_delta_auc'],-.25)

    def test_composite_inference_adds_external_margin_exactly_once(self):
        base=np.array([-3.,0.,2.]);correction=np.array([.2,.4,-.5])
        actual=composite_probability(base,correction)
        np.testing.assert_allclose(actual,expit(base+correction))
        self.assertFalse(np.allclose(actual,expit(correction)))
        self.assertFalse(np.allclose(actual,expit(2*base+correction)))


class OperationalTests(unittest.TestCase):
    def test_guards_do_not_relax_registered_limits(self):
        base=dict(rss_bytes=1024,available_ram_bytes=3*1024**3)
        self.assertIsNone(s.guard_reason(base,start=True))
        self.assertIsNotNone(s.guard_reason(dict(base,available_ram_bytes=3*1024**3-1),start=True))
        self.assertIsNone(s.guard_reason(dict(base,available_ram_bytes=2*1024**3)))
        self.assertIsNotNone(s.guard_reason(dict(base,available_ram_bytes=2*1024**3-1)))
        self.assertIsNotNone(s.guard_reason(dict(base,rss_bytes=3*1024**3+1)))

    def test_completed_seed_resume_never_launches_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'plan.json').write_text('{}',encoding='utf-8')
            for seed in [42,2026]:
                p=folder/f'seed{seed}';p.mkdir();(p/'complete.json').write_text('{}',encoding='utf-8')
            (folder/'public_sources_manifest.json').write_text(json.dumps({'A':{'path':'a'},'B':{'path':'b'}}),encoding='utf-8')
            with (patch.object(s,'OUT',folder),patch.object(s,'PLAN',folder/'plan.json'),patch.object(s,'verify_plan',return_value={}),
                  patch.object(s,'verified_seed',return_value={'all_oof_passed':True}),patch.object(s,'sample',side_effect=AssertionError('No new worker')),
                  patch.object(s,'supervise_pilot',side_effect=AssertionError('No reanalysis'))):
                s.run()
            self.assertEqual(s.read(folder/'run_state.json')['status'],'analysis_complete_exploratory')

    def test_completed_seed_hash_verification_detects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);plan=folder/'plan.json';plan.write_text('{}',encoding='utf-8');seed=folder/'seed42';seed.mkdir()
            file=seed/'metric.csv';file.write_text('a\n1\n',encoding='utf-8')
            s.publish(seed/'complete.json',dict(plan_sha256=s.sha256(plan),split_seed=42,estimator_fits=0,candidates=28,files={'metric.csv':s.sha256(file)}))
            with patch.object(s,'OUT',folder),patch.object(s,'PLAN',plan):
                s.verified_seed(42);file.write_text('a\n2\n',encoding='utf-8')
                with self.assertRaises(AssertionError):s.verified_seed(42)


if __name__=='__main__':unittest.main()
