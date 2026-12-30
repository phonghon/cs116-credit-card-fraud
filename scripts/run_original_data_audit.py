"""Experiment24 audit/resume/report. No fraud fit is eligible on the frozen evidence."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
import sys,time,json,argparse,traceback,runpy,unittest,contextlib,importlib.metadata as metadata
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.original_data_audit import *
from src.original_data_evidence import project_audit,source_evidence,decide,oof_handoff

SOURCES=['scripts/run_original_data_audit.py','src/original_data_audit.py','src/original_data_evidence.py','src/original_data_reporting.py','tests/test_original_data_audit.py']

class StageLedger:
    def __init__(self,path=OUT/'stage_ledger.json'):
        self.path=Path(path);self.rows=read(self.path) if self.path.exists() else []
    def execute(self,name,fn):
        old=next((r for r in reversed(self.rows) if r['stage']==name and r['status']=='complete'),None)
        if old:
            for p,h in old['outputs'].items():assert sha256(ROOT/p)==h,('Completed stage artifact changed',p)
            print('Reusing completed E24 stage:',name,flush=True);return
        self.rows.append(dict(stage=name,status='running',started_unix=time.time()));save(self.path,self.rows)
        save(OUT/'run_state.json',dict(status='running',stage=name,owner_pid=os.getpid(),CPU_threads=2,physical_RAM_floor=None))
        start=time.perf_counter()
        try:
            files=fn();self.rows[-1].update(status='complete',seconds=time.perf_counter()-start,outputs={str((OUT/p).relative_to(ROOT)):sha256(OUT/p) for p in files})
            save(self.path,self.rows)
        except BaseException as exc:
            self.rows[-1].update(status='interrupted',seconds=time.perf_counter()-start,error=repr(exc));save(self.path,self.rows);raise
    def skip(self,name,reason):
        if not any(r['stage']==name for r in self.rows):self.rows.append(dict(stage=name,status='not_applicable',reason=reason));save(self.path,self.rows)

def run_tests():
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_original_data_audit.py')
    with (OUT/'correctness_tests.txt').open('w',encoding='utf8') as output:
        result=unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    save(OUT/'test_results.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),scope='Executed E24 CPU/unit/synthetic/resume/safety tests; actual domain fit and saved GB parity separately reported',conditional_source_model_tests='Not applicable: source acquisition and supervised fraud experiment not eligible; no source feature or model tested as if trained'))
    if not result.wasSuccessful():raise AssertionError((result.failures,result.errors))
    print('E24 correctness tests passed:',result.testsRun,flush=True)

def preflight():
    OUT.mkdir(parents=True,exist_ok=True)
    expected=Path(r'D:\UIT\.venvs\ml-gpu\Scripts\python.exe');assert Path(sys.executable).resolve()==expected.resolve()
    if not (OUT/'historical_input_manifest.json').exists():runpy.run_path(str(OUT/'bootstrap_evidence.py'))['main']()
    assert (OUT/'source_snapshots/candidate_metadata.json').exists()
    for p in SOURCES:compile((ROOT/p).read_text(encoding='utf8'),p,'exec')
    if not (OUT/'test_results.json').exists():run_tests()
    else:assert read(OUT/'test_results.json')['passed']
    protocol=dict(experiment=24,scope='Original-data provenance audit; conditional source-specific feature only after GO',source_budget=12,raw_features=FEATURES,seeds=[42,2026],seed3407_used=False,source_gate='Tier A or strongly corroborated Tier B, exact asset/version plus rules/license/mapping/leakage/nonredundancy',source_label_policy='No external labels/predictions/weights acquired or used; label-free source representation only if eligible',duplicates='SHA256 and complete Decimal-canonical feature row; id/target excluded; training labels reporting-only',domain_validation=dict(parameters=DOMAIN_PARAMS,iterations=100,split_seed=2401,test_fraction=.2,all_rows=sum(COUNTS.values()),downsampling=False,target='Artificial train/test-domain label only',categorical_fitting='Support derived from domain training indices only',early_stopping=False,tuning=False),screening_gate=dict(delta_J_AUC=.0003,correctness=True,convergence_required=True),R24_A=[.9,.1],R24_B=[.75,.25],blend_space='clipped logit epsilon1e-6',strict_gate=dict(delta_each_seed=.0005,positive_folds_each_seed=2,worst_fold=-.001),bootstrap=dict(replicates=1000,strata='outer fold x target',max_candidates=2),resource_policy=dict(CPU_threads=2,sequential=True,minimum_free_RAM=None,RSS_limit=None,VRAM_limit=None,time_limit=None,paging_allowed=True),source_sha256={p:sha256(ROOT/p) for p in SOURCES},raw_data_sha256={d:sha256(ROOT/f'data/raw/{d}.csv') for d in COUNTS},historical_manifest_sha256=sha256(OUT/'historical_input_manifest.json'),package_versions={p:metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','lightgbm','psutil','nbformat','jupyter-client']})
    path=OUT/'audit_protocol.json'
    if path.exists():assert read(path)==protocol,'Frozen audit configuration/code/input mismatch'
    else:save(path,protocol);save(OUT/'audit_protocol_manifest.json',dict(sha256=sha256(path),frozen_before_domain_AUC=True,frozen_before_any_fraud_screening=True,created_unix=time.time()))
    assert sha256(path)==read(OUT/'audit_protocol_manifest.json')['sha256']
    return protocol

def measured(name,fn):
    with monitored(name):return fn()

def run():
    preflight();ledger=StageLedger()
    ledger.execute('project_audit',project_audit)
    ledger.execute('source_discovery_rules_provenance',source_evidence)
    source=read(OUT/'source_verification.json')
    if not provenance_eligible(source):ledger.skip('source_acquisition','No Tier A/B exact source; do not download candidate raw data')
    ledger.execute('competition_structural_audit',lambda:measured('competition_structural_audit',scan_competition))
    ledger.execute('adversarial_validation',lambda:measured('adversarial_validation',adversarial_validation))
    ledger.skip('source_compatibility_audit','No sufficiently verified source; raw source mapping/overlap unmeasured')
    ledger.execute('audit_GO_NO_GO',decide)
    decision=read(OUT/'audit_decision.json');assert not decision['GO']
    for stage in ('conditional_feature_engineering','matched_fraud_screening','repeated_CV','R24_ensemble','paired_bootstrap'):
        ledger.skip(stage,decision['decision'])
    ledger.execute('OOF_registry_E25_handoff',lambda:measured('OOF_registry_E25_handoff',oof_handoff))
    from src.original_data_reporting import generate,finalize_integrity
    ledger.execute('reporting',generate)
    save(OUT/'run_state.json',dict(status=decision['final_state'],audit_complete=True,report_complete=True,source_tier=source['tier'],fraud_training_fits=0,domain_training_fits=1,seed3407_used=False,E25_executed=False,worker_active=False,finished_unix=time.time()))
    finalize_integrity()
    print('E24 COMPLETE:',decision['final_state'],flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    for flag in ('preflight','run','report','smoke-test'):group.add_argument('--'+flag,action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with singleton():
        try:
            if args.smoke_test:run_tests()
            elif args.preflight:preflight();print('E24 preflight passed; no domain/fraud fit run')
            elif args.run:run()
            else:
                from src.original_data_reporting import generate,finalize_integrity
                assert (OUT/'audit_decision.json').exists(),'Run audit before final report';files=generate()
                ledger=StageLedger()
                for row in ledger.rows:
                    if row['stage']=='reporting' and row['status']=='complete':row['outputs']={str((OUT/p).relative_to(ROOT)):sha256(OUT/p) for p in files}
                save(ledger.path,ledger.rows);finalize_integrity();print('E24 saved-artifact report-only completed; no fit run')
        except BaseException as exc:
            resource=isinstance(exc,MemoryError) or (isinstance(exc,OSError) and getattr(exc,'winerror',None) in (8,14,1450,1455)) or (isinstance(exc,OSError) and getattr(exc,'errno',None)==28)
            save(OUT/'run_state.json',dict(status='code_ready_execution_blocked' if resource else 'error_correctness',error=repr(exc),traceback=traceback.format_exc(),recoverable_artifacts_preserved=True));raise
if __name__=='__main__':main()
