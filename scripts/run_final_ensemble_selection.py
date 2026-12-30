"""E25 complete no-training frozen ensemble replay, analysis, selection and reporting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import sys,ast,time,json,runpy,argparse,traceback,unittest,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.final_ensemble_core import *
from src.final_ensemble_analysis import audit_registry,metrics_seed,gather_metrics,diversity_seed,gather_diversity,bootstrap_seed,gather_bootstrap
from src.final_ensemble_readiness import readiness,select_finalist

CODE=['scripts/run_final_ensemble_selection.py','src/final_ensemble_core.py','src/final_ensemble_analysis.py','src/final_ensemble_readiness.py','src/final_ensemble_reporting.py','tests/test_final_ensemble_selection.py']

def run_tests(require_real=False):
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_final_ensemble_selection.py')
    with (OUT/'correctness_tests.txt').open('w',encoding='utf8') as log:result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    passed=result.wasSuccessful() and (not require_real or not result.skipped)
    save(OUT/'test_results.json',dict(passed=passed,tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),real_incumbent_parity_test_executed=require_real and not result.skipped,model_fits=0,scope='Executed synthetic mathematics/alignment/bootstrap/resume/gates/no-training/report-only tests and actual frozen incumbent parity when protocol exists'))
    if not passed:raise AssertionError((result.failures,result.errors,result.skipped))
    print('E25 tests passed:',result.testsRun,'skipped:',len(result.skipped),flush=True)

def protocol_definition():
    e21=read(E21/'frozen_protocol.json');recipes=read(E21/'frozen_ensemble_recipes.json');e22=read(E22/'frozen_protocol.json');assert e21['recipes']==recipes and e21['clip_epsilon']==1e-6
    tree=ast.parse((ROOT/'src/self_generated_ensemble.py').read_text(encoding='utf8'));node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RECIPES' for t in n.targets));source_recipes=ast.literal_eval(node.value)
    assert recipes['R21-01']==source_recipes['R21-01']=={'GB':.75,'B3':.25}
    assert read(E24/'final_validation.json')['passed'] and read(E24/'final_validation.json')['exact_OOF_banks_verified']==16
    inventory=pd.read_csv(E24/'oof_inventory_verified.csv');registry={};inputs={}
    for row in inventory.itertuples():
        assert row.model_id in MODELS and row.seed in SEEDS and row.rows==699960 and row.eligible
        registry[row.model_id+'_'+str(row.seed)]=dict(model=row.model_id,seed=int(row.seed),path=row.path,sha256=row.sha256,expected_rows=699960,positive_class='is_fraud=1',self_generated=True);inputs[row.path]=row.sha256
    candidates={}
    for name,weights in recipes.items():
        verified=name in source_recipes and weights==source_recipes[name]
        candidates[name]=dict(original_recipe_ID=name,source='E21',formula=weights,space='clipped logit epsilon1e-6',recipe_verified=verified,promotion_eligible=verified,source_configuration='results/evaluations/experiment21_self_generated_ensemble/frozen_ensemble_recipes.json',status='verified' if verified else 'recipe_unverified')
    cnn_verified=e22['ensembles']['R22-A']==.1 and e22['ensembles']['R22-B']==.25
    from src.final_ensemble_analysis import frozen_source_cnn_function
    probe_ref=np.array([0.,.1,.5,.9,1.]);probe_cnn=np.array([.2,.7,.5,.3,.8]);probe_fold=np.array([1,1,2,3,3]);original=frozen_source_cnn_function()(probe_ref,probe_cnn,probe_fold);ours=cnn_blends(probe_ref,probe_cnn,probe_fold)
    cnn_verified &= all(np.array_equal(original[n],ours[n]) for n in original)
    for name,formula in [('R22-A','expit(.90*logit(clip(R21_probability))+.10*logit(clip(CNN)))'),('R22-B','expit(.75*logit(clip(R21_probability))+.25*logit(clip(CNN)))'),('R22-C','Fold-local .75*midrank(R21)+.25*midrank(CNN), ranks=(rank-.5)/n')]:candidates[name]=dict(original_recipe_ID=name,source='E22',formula=formula,space='fold-local rank diagnostic' if name=='R22-C' else 'nested clipped logit epsilon1e-6',recipe_verified=cnn_verified,promotion_eligible=bool(cnn_verified and name!='R22-C'),source_configuration='results/evaluations/experiment22_shared_digit_cnn/frozen_protocol.json',source_function='src/shared_digit_cnn.py:frozen_blends',status='verified_diagnostic_only' if name=='R22-C' and cnn_verified else 'verified' if cnn_verified else 'recipe_unverified')
    bootstrap_names=[n for n,r in candidates.items() if n!='R21-01' and r['promotion_eligible']]
    assert len(registry)==16 and len(bootstrap_names)==9,'Investigate unverified/missing frozen recipes; never invent weights'
    source_paths=['data/raw/train.csv','data/raw/test.csv','data/raw/sample_submission.csv','configs/experiment10_digit_te_protocol.json','results/evaluations/stage2/cv_splits.npz','results/evaluations/stage3a/cv_splits_seed2026.npz','results/evaluations/experiment24_original_data/final_validation.json','results/evaluations/experiment24_original_data/experiment25_handoff.md','results/evaluations/experiment24_original_data/oof_inventory_verified.csv','results/evaluations/experiment21_self_generated_ensemble/frozen_protocol.json','results/evaluations/experiment21_self_generated_ensemble/frozen_ensemble_recipes.json','results/evaluations/experiment21_self_generated_ensemble/model_registry.csv','results/evaluations/experiment21_self_generated_ensemble/full_model_availability.json','results/evaluations/experiment22_shared_digit_cnn/frozen_protocol.json','results/evaluations/experiment22_shared_digit_cnn/completion_measurements.json','src/self_generated_ensemble.py','src/shared_digit_cnn.py','src/r21_frozen_inference.py']
    prior=pd.read_csv(E21/'model_registry.csv')
    source_paths+=prior.config_path.unique().tolist()
    for path in dict.fromkeys(source_paths):inputs[path]=sha256(ROOT/path)
    return dict(experiment=25,title='Final Ensemble Selection, no training',dataset=dict(train_rows=699960,test_rows=299984,features=24,id='id',target='is_fraud',train_sha256=sha256(ROOT/'data/raw/train.csv'),test_sha256=sha256(ROOT/'data/raw/test.csv'),independent_examples=699960,repeated_partitions=2),development_seeds=[42,2026],split_hashes=read(ROOT/'configs/experiment10_digit_te_protocol.json')['split_hashes'],OOF_registry=registry,baseline=dict(recipe='R21-01',weights={'GB':.75,'B3':.25},space='clipped logit',epsilon=1e-6,reference_mean_AUC={str(s):REFERENCE[s] for s in SEEDS},tolerance=1e-10,Public_score_user_reported=.95098,Public_is_selector_input=False),E21_recipes=recipes,candidate_allowlist=candidates,metrics=dict(primary='Arithmetic mean of three outer-fold ROC-AUC, separately for seed42/2026',secondary='Mean-fold Average Precision',diagnostic='Pooled OOF AUC/AP, never pooled across seeds',score_direction='Higher means fraud; never auto-flipped',precision='float64 without downcast',variability='Sample SD, ddof1, descriptive not independent-fold uncertainty'),diversity=dict(correlations=['Spearman','Kendall tau-b','Pearson secondary'],scope='All9 models including R21, each seed/fold, all/positive/negative targets',pairs_per_fold=200000,pair_seed_formula='250913+seed*10+fold',shared_pair_IDs=True,pair_sampling='IID positive/negative draws with replacement within fixed fold',MC_interval='Normal mean-credit-difference Monte Carlo interval, not generalization CI'),bootstrap=dict(candidates=bootstrap_names,replicates=1000,root_seed=250731,RNG='PCG64 SeedSequence([250731,development_seed])',strata='Outer fold x target, preserve exact original stratum sizes',pairing='Same multinomial row multiplicities for every challenger and incumbent',statistic='Mean of three paired fold AUC differences',percentiles=[.025,.975],checkpoint_every=50,weighted_auc='Exact expanded-sample tie-aware AUC via rank-code bincounts',selection_bias_corrected=False,simultaneous_CIs=False),promotion=dict(strict_mean_delta_each_seed=.0005,strict_positive_folds_each_seed=2,worst_fold_delta_min=-.001,integrity_required=True,full_data_reproducibility_required=True,convergence_required=True,exploratory='Both seed gains positive; >=4/6positive folds; sum(gains)-max(gain)>0; worst>=-.001',small_gains_never_auto_promoted=True,R22_C_promotable=False,CNN_cap_hit_inner_fits=3,CNN_convergence_unresolved=True),tie_break=['Larger minimum of two seed-level gains','More positive folds','Better worst-fold gain','Fewer learned physical predictors as complexity proxy, not runtime estimate','Existing verified full-data bundle','Prefer incumbent if equivalent, deterministic recipe ID last'],default_finalist='R21-01',resources=dict(compute_threads=2,sequential=True,minimum_available_RAM=None,RSS_limit=None,runtime_limit=None,paging_allowed=True,no_GPU_training=True),restrictions=dict(model_fits=0,HPO=False,new_weights=False,new_model_families=False,new_submissions=False,external_acquisition=False,confirmation_seed_accessed=False,E26_executed=False),package_versions={k:metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn','psutil','lightgbm','nbformat','jupyter-client']},inputs=inputs,code_sha256={p:sha256(ROOT/p) for p in CODE},historical_snapshot_sha256=sha256(OUT/'historical_input_manifest.json'))

def preflight():
    assert Path(sys.executable).resolve()==Path(r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe').resolve()
    if not (OUT/'input_read_audit.json').exists():runpy.run_path(str(OUT/'bootstrap_inputs.py'))['main']()
    for p in CODE:compile((ROOT/p).read_text(encoding='utf8'),p,'exec')
    if not PROTOCOL.exists():
        run_tests(False);definition=protocol_definition();save(PROTOCOL,definition);save(OUT/'protocol_locked.json',dict(sha256=sha256(PROTOCOL),protocol_path=str(PROTOCOL.relative_to(ROOT)),locked_before_new_candidate_performance=True,locked_before_bootstrap=True,created_unix=time.time(),candidate_count=11,promotion_challengers=9))
    definition=protocol_definition();assert read(PROTOCOL)==definition,'Frozen protocol/source mismatch';assert sha256(PROTOCOL)==read(OUT/'protocol_locked.json')['sha256']
    for p,h in definition['inputs'].items():assert sha256(ROOT/p)==h,p
    if not (OUT/'test_results.json').exists() or not read(OUT/'test_results.json')['real_incumbent_parity_test_executed']:run_tests(True)
    else:assert read(OUT/'test_results.json')['passed']
    return definition

def run():
    preflight();ledger=StageLedger();ledger.execute('OOF_registry',audit_registry);ledger.execute('full_data_readiness',readiness)
    for seed in SEEDS:ledger.execute(f'metrics_seed{seed}',lambda seed=seed:metrics_seed(seed))
    ledger.execute('metrics_summary',gather_metrics)
    for seed in SEEDS:ledger.execute(f'diversity_seed{seed}',lambda seed=seed:diversity_seed(seed))
    ledger.execute('diversity_summary',gather_diversity)
    for seed in SEEDS:ledger.execute(f'bootstrap_seed{seed}',lambda seed=seed:bootstrap_seed(seed))
    ledger.execute('bootstrap_summary',gather_bootstrap);ledger.execute('finalist_selection',select_finalist)
    from src.final_ensemble_reporting import generate,finalize_integrity
    ledger.execute('reporting',generate);decision=read(OUT/'finalist_decision.json');save(OUT/'run_state.json',dict(status='complete',finalist=decision['finalist'],decision=decision['status'],model_fits=0,new_submissions=0,confirmation_seed_accessed=False,E26_executed=False,report_complete=True,finished_unix=time.time()));finalize_integrity();print('E25 COMPLETE; locked finalist:',decision['finalist'],flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for n in ('preflight','run','report','smoke-test'):g.add_argument('--'+n,action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with singleton():
        try:
            if args.smoke_test:run_tests(PROTOCOL.exists())
            elif args.preflight:preflight();print('E25 frozen preflight passed; no model fit')
            elif args.run:
                from src.r21_frozen_inference import no_fitting
                with no_fitting():run()
            else:
                from src.final_ensemble_reporting import generate,finalize_integrity
                assert (OUT/'finalist_decision.json').exists(),'Complete selection before saved-only report';paths=generate();ledger=StageLedger()
                for row in ledger.rows:
                    if row['stage']=='reporting' and row['status']=='complete':row['outputs']={str(p.relative_to(ROOT)):sha256(p) for p in paths}
                save(ledger.path,ledger.rows);finalize_integrity();print('E25 report-only complete; no model fit/analysis worker')
        except BaseException as exc:
            save(OUT/'run_state.json',dict(status='execution_blocked' if isinstance(exc,(MemoryError,OSError)) else 'error_correctness',error=repr(exc),traceback=traceback.format_exc(),completed_checkpoints_preserved=True,model_fits=0));raise
if __name__=='__main__':main()
