"""E23 mathematical, CPU-model, actual checkpoint-loop and paging-policy tests."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='2'
import unittest,tempfile,copy,json,contextlib,io,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from src.target_first_gpt import *
from src.target_first_io import checkpoint_save,checkpoint_load
torch.set_num_threads(2)

def tiny(**kw):
    config=dict(MODEL,layers=1,hidden=16,heads=2,context=128,dropout=0.);config.update(kw);return config

class SerializationTests(unittest.TestCase):
    def setUp(self):self.row={c:'1' for c in ORIGINAL}
    def test_exact_original24(self):
        self.assertEqual(len(decode_suffix(pack_fields(encode_fields(self.row)))),24)
        for field in ['id','is_fraud']:
            row=dict(self.row,**{field:'0'})
            with self.assertRaises(ValueError):encode_fields(row)
    def test_raw_decimal_precision(self):
        self.row[ORIGINAL[0]]='12.00';a=pack_fields(encode_fields(self.row));self.row[ORIGINAL[0]]='12.0';b=pack_fields(encode_fields(self.row));self.assertFalse(np.array_equal(a,b));self.assertEqual(decode_suffix(a)[ORIGINAL[0]],'12.00')
    def test_escaping_missing_unicode(self):
        values=['<FRAUD>|x=y%','-1.00E+9','', 'Tiếng Việt\n\t','True','False']
        for i,v in enumerate(values):self.row[ORIGINAL[i]]=v
        self.assertEqual(decode_suffix(pack_fields(encode_fields(self.row))),self.row)
    def test_canonical_order_and_EOS(self):
        fields=encode_fields(self.row);a=pack_fields(fields);self.assertEqual(a[0],SEP);self.assertEqual(a[1],FIELD_START);self.assertEqual(a[-1],EOS)
    def test_T1_whole_field_permutations(self):
        fields=encode_fields(self.row);orders=field_orders([11,12],0,23)
        for order in orders:self.assertEqual(sorted(order),list(range(24)));self.assertEqual(decode_suffix(pack_fields(fields,order)),self.row)
        self.assertFalse(np.array_equal(orders,field_orders([11,12],1,23)))
    def test_permutations_independent_of_batch_boundaries(self):
        a=field_orders(np.arange(10),3,230421);b=np.concatenate([field_orders(np.arange(4),3,230421),field_orders(np.arange(4,10),3,230421)]);np.testing.assert_array_equal(a,b)
    def test_label_prefix_not_feature(self):
        a=pack_fields(encode_fields(self.row));self.assertFalse(np.isin(a,[BOS,FRAUD,LEGIT]).any());self.assertLess(max(a),VOCAB_SIZE)
    def test_static_tokenizer_no_heldout_fit(self):
        self.assertEqual(len(ORIGINAL),24);self.assertEqual(VOCAB_SIZE,289);self.assertNotEqual(FRAUD,LEGIT);self.assertNotEqual(BYTE_START,FIELD_START)

class LikelihoodTests(unittest.TestCase):
    def setUp(self):self.t=torch.tensor([[BOS,FRAUD,SEP,BYTE_START+ord('1'),EOS,PAD]])
    def test_uniform_sum_mask_prefix_PAD(self):
        logits=torch.zeros(1,6,VOCAB_SIZE);ll,n=feature_ll(logits,self.t);self.assertEqual(n.item(),3);self.assertAlmostEqual(ll.item(),-3*math.log(VOCAB_SIZE),places=5)
    def test_label_prediction_excluded(self):
        a=torch.zeros(1,6,VOCAB_SIZE);x=feature_ll(a,self.t)[0];a[:,0,FRAUD]=100;torch.testing.assert_close(feature_ll(a,self.t)[0],x)
    def test_first_feature_included_and_EOS(self):
        a=torch.zeros(1,6,VOCAB_SIZE);base=feature_ll(a,self.t)[0];a[:,1,SEP]=5;self.assertGreater(feature_ll(a,self.t)[0].item(),base.item());a[:,3,EOS]=5;self.assertGreater(feature_ll(a,self.t)[0].item(),base.item()+5)
    def test_manual_causal_shift(self):
        torch.manual_seed(1);a=torch.randn(1,6,VOCAB_SIZE);expected=sum(torch.log_softmax(a[0,i].float(),-1)[self.t[0,i+1]].double() for i in [1,2,3]);torch.testing.assert_close(feature_ll(a,self.t)[0][0],expected)
    def test_feature_loss_gradient_prefix_mask(self):
        a=torch.zeros(1,6,VOCAB_SIZE,requires_grad=True);loss,n=feature_loss_sum(a,self.t);loss.backward();self.assertEqual(n,3);self.assertTrue((a.grad[:,0]==0).all());self.assertGreater(a.grad[:,1].abs().sum().item(),0)
    def test_LLR_sign_controlled_distribution(self):
        torch.manual_seed(23);model=TargetFirstGPT(tiny(context=8));data=torch.tensor([[BOS,FRAUD,SEP,BYTE_START+49,EOS],[BOS,LEGIT,SEP,BYTE_START+48,EOS]]*4);opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=0)
        for _ in range(80):
            opt.zero_grad();loss,n=feature_loss_sum(model(data),data);(loss/n).backward();opt.step()
        model.eval();a=data[:2].clone();a[:,1]=FRAUD;b=data[:2].clone();b[:,1]=LEGIT
        with torch.no_grad():score=feature_ll(model(a),a)[0]-feature_ll(model(b),b)[0]
        self.assertGreater(score[0].item(),0);self.assertLess(score[1].item(),0);self.assertGreater(score[0].item(),score[1].item())
    def test_prior_shift_does_not_change_ranking(self):
        a=np.array([-3.,0.,2.]);np.testing.assert_array_equal(np.argsort(a),np.argsort(a+math.log(.01/.99)))

class ModelTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(3);self.model=TargetFirstGPT(tiny());self.t=torch.tensor([[BOS,FRAUD,SEP,BYTE_START+49,EOS,PAD],[BOS,LEGIT,SEP,BYTE_START+48,EOS,PAD]])
    def test_weight_tying(self):self.assertIs(self.model.token.weight,self.model.head.weight)
    def test_causal_future_is_invisible(self):
        self.model.eval();a=self.model(self.t);other=self.t.clone();other[:,3]=BYTE_START+50;b=self.model(other);torch.testing.assert_close(a[:,:3],b[:,:3],rtol=0,atol=0)
    def test_right_padding_invariance(self):
        self.model.eval();a=self.model(self.t[:,:5]);b=self.model(self.t);torch.testing.assert_close(a,b[:,:5],atol=1e-6,rtol=1e-5)
    def test_shape_finite_gradients(self):
        a=self.model(self.t);self.assertEqual(tuple(a.shape),(2,6,VOCAB_SIZE));loss,n=feature_loss_sum(a,self.t);(loss/n).backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()))
    def test_serialization_parity(self):
        self.model.eval()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt';checkpoint_save(p,dict(model=self.model.state_dict()));clone=TargetFirstGPT(tiny());clone.load_state_dict(checkpoint_load(p)['model']);clone.eval();torch.testing.assert_close(self.model(self.t),clone(self.t),rtol=0,atol=0)
    def test_activation_checkpoint_gradients(self):
        a=self.model;b=copy.deepcopy(a);a.train();b.train();b.activation_checkpointing=True
        la,n=feature_loss_sum(a(self.t),self.t);lb,_=feature_loss_sum(b(self.t),self.t);la.backward();lb.backward()
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
    def test_accumulation_token_weighted_partial_group(self):
        a=self.model;b=copy.deepcopy(a);t=torch.cat([self.t,self.t[:1]],0);oa=torch.optim.AdamW(a.parameters(),lr=.001);ob=torch.optim.AdamW(b.parameters(),lr=.001);oa.zero_grad();ob.zero_grad();loss,n=feature_loss_sum(a(t),t);(loss/n).backward();oa.step()
        for j in range(3):l,_=feature_loss_sum(b(t[j:j+1]),t[j:j+1]);(l/n).backward()
        ob.step()
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-4)
    def test_context_excess_rejected(self):
        with self.assertRaises(ValueError):self.model(torch.ones(1,129,dtype=torch.long))
    def test_same_initialization_T0_T1(self):
        torch.manual_seed(230421);a=TargetFirstGPT(tiny());torch.manual_seed(230421);b=TargetFirstGPT(tiny())
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
    def test_learning_rate_schedule(self):
        self.assertAlmostEqual(learning_rate(1,1000),.000025);self.assertAlmostEqual(learning_rate(20,1000),.0005);self.assertEqual(learning_rate(1000,1000),0);self.assertLess(learning_rate(500,1000),learning_rate(20,1000))

class WorkerTests(unittest.TestCase):
    def setUp(self):
        from scripts import run_target_first_gpt2 as r
        from src import target_first_io as data
        self.r=r;self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.out=self.root/'out';(self.out/'tokens').mkdir(parents=True)
        config=tiny();cache=self.out/'tokens';tokens=np.zeros((18,126),np.uint16);bounds=np.zeros((18,25),np.uint16)
        for i in range(18):
            fields=encode_fields({c:str(i%2) for c in ORIGINAL});suffix=pack_fields(fields);tokens[i,:len(suffix)]=suffix;bounds[i]=np.r_[0,np.cumsum([len(f) for f in fields])]
        for name,a in [('tokens',tokens),('bounds',bounds),('y',np.arange(18,dtype=np.uint8)%2),('ids',np.arange(18))]:np.save(cache/(name+'.npy'),a)
        self.y=np.load(cache/'y.npy');r.save(self.out/'tokenizer_protocol.json',dict(context=128,vocab_size=VOCAB_SIZE));r.save(self.out/'serialization_protocol.json',dict(test=True));r.save(self.out/'model_config.json',config);r.save(self.out/'frozen_protocol.json',dict(test=True))
        p=dict(model=config,cache_sha256='synthetic',versions={});s=dict(inner_train_1=np.arange(8),inner_valid_1=np.arange(8,10),outer_train_1=np.arange(10),outer_valid_1=np.arange(10,18));self.stack=contextlib.ExitStack()
        self.stack.enter_context(patch.multiple(r,ROOT=self.root,OUT=self.out,P=self.out/'frozen_protocol.json'));self.stack.enter_context(patch.object(data,'OUT',self.out));self.stack.enter_context(patch.object(r,'verify',return_value=p));self.stack.enter_context(patch.object(r,'splits',return_value=s))
    def tearDown(self):self.stack.close();self.tmp.cleanup()
    def run_worker(self,stage,arm='T0',phase='inner',epochs=2):
        folder=self.out/stage;folder.mkdir(exist_ok=True);job=dict(stage=stage,seed=42,fold=1,learner=230421,arm=arm,phase=phase,epochs=epochs,screening=True,device='cpu',AMP=False,microbatch=4,activation_checkpointing=False)
        with contextlib.redirect_stdout(io.StringIO()):self.r.train_worker(job,folder,lambda:None,{})
        return checkpoint_load(self.out/'checkpoints'/stage/'latest.pt'),json.loads((folder/'metrics.json').read_text())
    def test_full8_screening_steps_match_T0_T1(self):
        a,ma=self.run_worker('a');b,mb=self.run_worker('b','T1');self.assertEqual(a['completed_optimizer_steps'],b['completed_optimizer_steps']);self.assertEqual(a['epoch'],8);self.assertEqual(b['epoch'],8);self.assertEqual(ma['training_rows'],8);self.assertEqual(ma['history'][0]['positive_examples'],4)
    def test_actual_resume_end_group_rng_optimizer_and_skip(self):
        expected,_=self.run_worker('continuous');original=self.r.checkpoint_save
        def interrupt(path,value):
            original(path,value)
            if path.name=='latest.pt' and value['epoch']==0 and value['cursor']==8:raise MemoryError('Synthetic interrupted committed optimizer boundary')
        with patch.object(self.r,'checkpoint_save',side_effect=interrupt):
            with self.assertRaises(MemoryError):self.run_worker('resumed')
        actual,_=self.run_worker('resumed')
        for name in expected['model']:torch.testing.assert_close(expected['model'][name],actual['model'][name],rtol=0,atol=0)
        self.assertEqual(actual['completed_optimizer_steps'],8)
        with patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('Duplicate optimizer step')):self.run_worker('resumed')
    def test_outer_labels_do_not_change_model(self):
        a,_=self.run_worker('outer_a',phase='outer');cache=self.out/'tokens/y.npy';y=np.load(cache);y[10:]=1-y[10:];np.save(cache,y);b,_=self.run_worker('outer_b',phase='outer')
        for name in a['model']:torch.testing.assert_close(a['model'][name],b['model'][name],rtol=0,atol=0)
    def test_corrupt_checkpoint_rejected(self):
        self.run_worker('corrupt');p=self.out/'checkpoints/corrupt/latest.pt';p.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'Corrupted'):self.run_worker('corrupt')
    def test_cache_mmap_and_lossless_pair_suffix(self):
        cache=TokenCache(self.out/'tokens');self.assertIsInstance(cache.tokens,np.memmap);a=cache.batch([0],[0],128,'cpu');b=cache.batch([0],[1],128,'cpu');torch.testing.assert_close(a[:,2:],b[:,2:],rtol=0,atol=0)
        with self.assertRaises(ValueError):cache.batch([0],[0],8,'cpu')

class OperationalTests(unittest.TestCase):
    def test_fixed_rank_blends_and_fold_ties(self):
        from src.target_first_analysis import rank_blends,rank_percentiles
        a=np.array([.1,.1,.9,.2,.8,.4]);b=np.array([3.,1.,2.,4.,2.,0.]);f=np.array([1,1,1,2,2,2]);v=rank_blends(a,b,f);ar=rank_percentiles(a,f);br=rank_percentiles(b,f)
        np.testing.assert_allclose(v['R23-A'],.9*ar+.1*br);np.testing.assert_allclose(v['R23-B'],.75*ar+.25*br);self.assertEqual(ar[0],ar[1]);self.assertAlmostEqual(ar[0],1/3)
        a[3:]=[100,99,98];np.testing.assert_array_equal(ar[:3],rank_percentiles(a,f)[:3])
    def test_bootstrap_strata_keep_class_counts(self):
        from src.target_first_analysis import strata_weights
        y=np.array([0,0,1,1,0,1]);f=np.array([1,1,1,2,2,2]);w=strata_weights(y,f,np.random.default_rng(23))
        for fold in [1,2]:
            for target in [0,1]:mask=(y==target)&(f==fold);self.assertEqual(w[mask].sum(),mask.sum())
    def test_notebook_RunAll_has_no_training(self):
        import ast
        from src.target_first_reporting import build_notebook
        nb=build_notebook([])
        for cell in nb.cells:
            if cell.cell_type!='code':continue
            for node in ast.walk(ast.parse(cell.source)):
                if isinstance(node,ast.Call):self.assertNotIn(ast.unparse(node.func),['run','train_worker','subprocess.run','subprocess.Popen','os.system'])
    def test_bounded_actual_OOM_uses_next_microbatch(self):
        from scripts import run_target_first_gpt2 as r
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'out';out.mkdir();r.save(out/'fit_ledger.json',[]);r.save(out/'frozen_protocol.json',dict(synthetic=True));trials=[]
            def supervise(folder,argv):
                job=r.read(folder/'job.json');trials.append(job['microbatch'])
                if len(trials)==1:r.save(folder/'error.json',dict(CUDA_OOM=True,error='Synthetic CUDA allocation failure'));return dict(exit_code=1,reason=None,wall_seconds=.1)
                r.save(folder/'probe.json',dict(passed=True));r.save(folder/'complete.json',dict(protocol_sha256=r.sha256(out/'frozen_protocol.json'),job_sha256=r.sha256(folder/'job.json'),files={'probe.json':r.sha256(folder/'probe.json')}));return dict(exit_code=0,reason=None,wall_seconds=.1)
            with patch.multiple(r,ROOT=root,OUT=out,P=out/'frozen_protocol.json'),patch.object(r,'verify'),patch.object(r,'supervise',side_effect=supervise),patch.object(torch.cuda,'is_available',return_value=True):
                self.assertIsNotNone(r.execute('probe',kind='probe'));self.assertEqual(trials,[16,8]);self.assertEqual(r.read(out/'operational_batch.json')['microbatch'],8)
    def test_no_arbitrary_memory_or_time_threshold(self):
        from src.target_first_resources import POLICY
        self.assertIsNone(POLICY['physical_RAM_floor']);self.assertIsNone(POLICY['VRAM_limit']);self.assertIsNone(POLICY['RSS_limit']);self.assertIsNone(POLICY['runtime_limit'])
    def test_report_only_cli_no_training(self):
        from scripts import run_target_first_gpt2 as r
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r.sys,'argv',['runner','--report']),patch.object(r,'report') as report,patch.object(r,'run',side_effect=AssertionError('Training forbidden')),patch.object(r,'preflight',side_effect=AssertionError('No preflight')):
            r.cli();report.assert_called_once()
    def test_real_supervisor_low_memory_is_allowed(self):
        from src import target_first_resources as r
        sample=dict(available_ram_bytes=64*1024**2,commit_available_bytes=8*1024**3,commit_limit_bytes=26*1024**3,time_unix=0)
        import time
        with tempfile.TemporaryDirectory() as d,patch.object(r,'memory_snapshot',side_effect=lambda:dict(sample,time_unix=time.time())):
            result=r.supervise(Path(d),[sys.executable,'-B','-c','import time;time.sleep(.2)']);self.assertEqual(result['exit_code'],0);self.assertIsNone(result['reason'])
    def test_development_splits_only(self):
        from src.self_generated_ensemble_sources import split_path
        with self.assertRaises(ValueError):split_path(3407)

if __name__=='__main__':unittest.main()
