import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import unittest,tempfile,copy,json,contextlib,io
from unittest.mock import patch
from pathlib import Path
import numpy as np,torch
from src.shared_digit_cnn import *
torch.set_num_threads(2)
class TokenTests(unittest.TestCase):
    def test_raw_precision(self):self.assertFalse(np.array_equal(tokenize('12.0'),tokenize('12.00')))
    def test_signs_exponents(self):
        for s in ['-0.001','+2.10e-12','3E+8']:self.assertEqual(''.join(VOCAB[i] for i in tokenize(s) if i),s)
    def test_missing_unknown(self):self.assertEqual(tokenize('')[0],2);self.assertEqual(tokenize('x')[0],1)
    def test_no_truncation(self):
        with self.assertRaises(ValueError):tokenize('1'*49)
    def test_deterministic(self):np.testing.assert_array_equal(tokenize('00.10'),tokenize('00.10'))
    def test_train_vocab_unknown(self):
        a=np.array([['a']*5,['b']*5,[' ']*5]);m=CategoryMap().fit(a,np.array([0]));v=m.transform(a);self.assertTrue((v[1]==0).all());self.assertTrue((v[2]==1).all())
class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22);self.m=SharedDigitCNN([5]*5);self.t=torch.tensor(np.tile(tokenize('12.34'),(8,13,1)),dtype=torch.long);self.c=torch.zeros(8,5,dtype=torch.long);self.b=torch.zeros(8,6)
    def test_shape_finite(self):self.assertEqual(tuple(self.m(self.t,self.c,self.b).shape),(8,));self.assertTrue(torch.isfinite(self.m(self.t,self.c,self.b)).all())
    def test_shared_weights(self):self.assertEqual(len([m for m in self.m.modules() if isinstance(m,torch.nn.Conv1d)]),2)
    def test_identity(self):self.assertEqual(tuple(self.m.column.weight.shape),(13,16))
    def test_padding_invariance(self):
        self.m.eval();short=self.t[:,:,:8];np.testing.assert_allclose(self.m(short,self.c,self.b).detach(),self.m(self.t,self.c,self.b).detach(),atol=1e-6)
    def test_missing_finite(self):self.assertTrue(torch.isfinite(self.m(torch.zeros_like(self.t),self.c,self.b)).all())
    def test_gradients_BCE(self):
        loss=torch.nn.functional.binary_cross_entropy_with_logits(self.m(self.t,self.c,self.b),torch.arange(8).float()%2);loss.backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.m.parameters()))
    def test_dropout(self):
        self.m.train();a=self.m(self.t,self.c,self.b);b=self.m(self.t,self.c,self.b);self.assertFalse(torch.equal(a,b));self.m.eval();self.assertTrue(torch.equal(self.m(self.t,self.c,self.b),self.m(self.t,self.c,self.b)))
    def test_reload(self):
        self.m.eval()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt';torch.save(self.m.state_dict(),p);n=SharedDigitCNN([5]*5);n.load_state_dict(torch.load(p,weights_only=True));n.eval();self.assertTrue(torch.equal(n(self.t,self.c,self.b),self.m(self.t,self.c,self.b)))
    def test_accumulation(self):
        self.m.eval();n=copy.deepcopy(self.m);y=torch.arange(8).float()%2;o=torch.optim.AdamW(self.m.parameters(),lr=.001);q=torch.optim.AdamW(n.parameters(),lr=.001);accumulated_step(self.m,o,self.t,self.c,self.b,y,8);accumulated_step(n,q,self.t,self.c,self.b,y,2)
        for a,b in zip(self.m.parameters(),n.parameters()):torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-4)
    def test_bad_fields(self):
        with self.assertRaises(ValueError):self.m(self.t[:,:12],self.c,self.b)
class ProtocolTests(unittest.TestCase):
    def test_manifest_excludes_live_windows_runner_lock(self):
        import msvcrt
        from src.shared_digit_cnn_reporting import artifact_paths
        from src.common import sha256
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);lock_path=root/'runner.lock';lock_path.write_bytes(b'0');nb=root/'notebook.ipynb';nb.write_text('{}')
            with lock_path.open('r+b') as lock:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                try:
                    paths=artifact_paths(root,nb);self.assertNotIn(lock_path,paths)
                    for p in paths:self.assertEqual(len(sha256(p)),64)
                finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
    def test_frozen_blends_and_ties(self):
        from scipy.special import expit,logit
        a=np.array([.1,.1,.9,0.,1.,.4]);b=np.array([.2,.3,.8,.1,.9,.4]);f=np.array([1,1,1,2,2,2]);v=frozen_blends(a,b,f)
        aa=logit(np.clip(a,1e-6,1-1e-6));bb=logit(np.clip(b,1e-6,1-1e-6))
        np.testing.assert_allclose(v['R22-A'],expit(.9*aa+.1*bb));np.testing.assert_allclose(v['R22-B'],expit(.75*aa+.25*bb))
        self.assertAlmostEqual(v['R22-C'][0],.75/3+.25*.5/3);self.assertTrue(np.isfinite(v['R22-A']).all())
    def test_rank_is_fold_local(self):
        a=np.array([.1,.3,.5,.4]);b=a[::-1].copy();f=np.array([1,1,2,2]);v=frozen_blends(a,b,f)['R22-C'];a[2:]=[1,0]
        np.testing.assert_array_equal(v[:2],frozen_blends(a,b,f)['R22-C'][:2])
    def test_oof_assignment_rejects_duplicates_missing_nonfinite(self):
        z=np.full(6,np.nan);f=np.zeros(6,int);assign_oof(z,f,[0,3],[.1,.3],1)
        for ix,val in [([0],[.2]),([1,1],[.1,.2]),([1],[np.inf])]:
            with self.assertRaises(ValueError):assign_oof(z,f,ix,val,2)
        with self.assertRaises(ValueError):finalize_oof(z,f)
        assign_oof(z,f,[1,4],[.2,.4],2);assign_oof(z,f,[2,5],[.1,.4],3);finalize_oof(z,f)
    def test_inner_outer_populations(self):
        s={'inner_train_1':np.array([0,1]),'inner_valid_1':np.array([2,3]),'outer_train_1':np.arange(4),'outer_valid_1':np.arange(4,6)}
        allowed_populations(s,'inner',1);allowed_populations(s,'outer',1);s['inner_valid_1']=np.array([4])
        with self.assertRaises(ValueError):allowed_populations(s,'inner',1)
    def test_scientific_gate_convergence_and_single_fold(self):
        self.assertTrue(scientific_gate([[.0006]*3]*2,True)['strict'])
        self.assertFalse(scientific_gate([[.0006]*3]*2,False)['strict'])
        # Four positive folds, both seed means positive, but one fold supplies all net gain.
        v=scientific_gate([[.005,.00001,-.003],[.00001,.00001,-.00001]],True)
        self.assertFalse(v['not_single_fold_driven']);self.assertFalse(v['exploratory'])
    def test_report_cli_does_not_train(self):
        from scripts import run_shared_digit_cnn as r
        with patch.object(r.sys,'argv',['runner','--report']),patch.object(r,'report') as report,patch.object(r,'run',side_effect=AssertionError('Training forbidden')),patch.object(r,'preflight',side_effect=AssertionError('Preflight forbidden')):
            r._cli();report.assert_called_once()
    def test_saved_notebook_has_no_training_calls(self):
        import ast
        from src.common import ROOT
        nb=json.loads((ROOT/'notebooks/22_shared_digit_cnn.ipynb').read_text(encoding='utf8'))
        for cell in nb['cells']:
            if cell['cell_type']!='code':continue
            for node in ast.walk(ast.parse(''.join(cell['source']))):
                if isinstance(node,ast.Call):self.assertNotIn(ast.unparse(node.func),['run','training_worker','subprocess.run','subprocess.Popen','os.system'])
    def test_saved_splits_hashes_and_seed_restriction(self):
        from src.self_generated_ensemble_sources import splits,split_path
        for seed in [42,2026]:
            s=splits(seed)
            for fold in [1,2,3]:allowed_populations(s,'inner',fold);allowed_populations(s,'outer',fold)
        with self.assertRaises(ValueError):split_path(3407) # Reject before any access.
    def test_completed_stage_skip_and_corruption_rejection(self):
        from scripts import run_shared_digit_cnn as r
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'out';folder=out/'fit';folder.mkdir(parents=True);p=out/'frozen_protocol.json';r.save(p,{'synthetic':True});r.save(folder/'job.json',{'kind':'probe'});np.save(folder/'probe.npy',np.arange(3))
            r.save(folder/'complete.json',dict(protocol_sha256=r.sha256(p),job_sha256=r.sha256(folder/'job.json'),files={'probe.npy':r.sha256(folder/'probe.npy')}));r.save(out/'fit_ledger.json',[dict(stage='probe',status='complete',kind='probe',folder='out/fit',seconds=1,checkpoint_sha256=r.sha256(folder/'complete.json'))])
            with patch.multiple(r,ROOT=root,OUT=out,P=p),patch.object(r,'verify'),patch.object(r,'supervise_pilot',side_effect=AssertionError('Completed fit retrained')):
                self.assertEqual(r.execute('probe',kind='probe'),folder)
                (folder/'probe.npy').write_bytes(b'corrupt')
                with self.assertRaises(AssertionError):r.execute('probe',kind='probe')


class WorkerRecoveryTests(unittest.TestCase):
    """Run the actual training loop on tiny synthetic CPU data, never initialize CUDA."""
    def setUp(self):
        from scripts import run_shared_digit_cnn as r
        self.r=r;self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.out=self.root/'out';(self.out/'tokens').mkdir(parents=True)
        r.save(self.out/'tokens/category_registry.json',[['a','b',' ']]*5);r.save(self.out/'gpu_probe.json',{'microbatch':4});r.save(self.out/'frozen_protocol.json',{'cache_sha256':'synthetic'});r.save(self.out/'tokenizer_protocol.json',{'synthetic':True})
        self.t=np.stack([[tokenize(str(i+j/10)) for j in range(13)] for i in range(16)]);self.c=np.tile(np.arange(16)[:,None]%2,(1,5));self.b=np.tile((np.arange(16)%2)[:,None],(1,6)).astype(np.uint8);self.y=(np.arange(16)%2).astype(np.uint8)
        self.s={'outer_train_1':np.arange(8),'outer_valid_1':np.arange(8,16),'inner_train_1':np.arange(6),'inner_valid_1':np.arange(6,8)};self.stack=contextlib.ExitStack()
        self.stack.enter_context(patch.multiple(r,ROOT=self.root,OUT=self.out,P=self.out/'frozen_protocol.json'))
        self.stack.enter_context(patch.object(r,'verify',return_value={}))
        self.stack.enter_context(patch.object(r,'splits',return_value=self.s))
        self.stack.enter_context(patch.object(r,'load_data',side_effect=lambda:(self.t,self.c,self.b,self.y,np.arange(16))))
        original_batch=r.tensor_batch
        self.stack.enter_context(patch.object(r,'tensor_batch',side_effect=lambda t,c,b,i,device:original_batch(t,c,b,i,'cpu')))
        self.stack.enter_context(patch.object(torch.nn.Module,'cuda',lambda model:model))
        self.stack.enter_context(patch.object(torch.cuda,'synchronize'))
        self.stack.enter_context(patch.object(torch.cuda,'get_rng_state_all',return_value=[]))
        self.stack.enter_context(patch.object(torch.cuda,'set_rng_state_all'))
    def tearDown(self):self.stack.close();self.tmp.cleanup()
    def run_worker(self,stage,epochs=2,phase='outer'):
        folder=self.out/stage;folder.mkdir(exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):self.r.training_worker(dict(stage=stage,seed=42,fold=1,phase=phase,learner=220421,epochs=epochs),folder,lambda:None)
        return torch.load(self.out/'checkpoints'/stage/'best.pt',map_location='cpu',weights_only=False)
    def test_outer_validation_labels_do_not_change_weights(self):
        first=self.run_worker('a',1);self.y[8:]=1-self.y[8:];second=self.run_worker('b',1)
        for n in first['model']:torch.testing.assert_close(first['model'][n],second['model'][n],rtol=0,atol=0)
        self.assertTrue(all(v in [0,1] for v in self.y))
    def test_resume_optimizer_rng_matches_continuous_and_skips_epochs(self):
        reference=self.run_worker('continuous');original=self.r.publish_model
        def interrupt(path,value):
            original(path,value)
            if path.name=='latest.pt' and value['epoch']==1:raise MemoryError('Synthetic interruption after committed epoch')
        with patch.object(self.r,'publish_model',side_effect=interrupt):
            with self.assertRaises(MemoryError):self.run_worker('resumed')
        actual=self.run_worker('resumed')
        for n in reference['model']:torch.testing.assert_close(reference['model'][n],actual['model'][n],rtol=0,atol=0)
        with patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('Repeated completed epoch')):self.run_worker('resumed')
        cp=torch.load(self.out/'checkpoints/resumed/latest.pt',map_location='cpu',weights_only=False);self.assertEqual(len(cp['history']),2);self.assertEqual(cp['epoch'],2)
    def test_corrupt_checkpoint_is_rejected(self):
        self.run_worker('corrupt',1);(self.out/'checkpoints/corrupt/latest.pt').write_bytes(b'bad')
        with self.assertRaises(AssertionError):self.run_worker('corrupt',1)

if __name__=='__main__':unittest.main()
