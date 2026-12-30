"""Run/resume E27 or rebuild its saved-artifact report. Never trains or uploads."""
import os,sys,argparse,traceback,time
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[key]='2'
from src.final_submission import OUT,Lock,run,preflight,test_suite,save,state,verify,manifest,inference_only
from threadpoolctl import threadpool_limits

def main():
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',action='store_true');group.add_argument('--preflight',action='store_true');group.add_argument('--report',action='store_true');group.add_argument('--test',action='store_true');args=parser.parse_args()
    with Lock(),inference_only(),threadpool_limits(limits=2):
        try:
            if args.run:run()
            elif args.preflight:preflight();test_suite()
            elif args.test:verify();test_suite(final=True)
            else:
                verify()
                from src.final_submission_reporting import report
                report();manifest()
        except BaseException as exc:
            save(OUT/'failure.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),time_unix=time.time()));state('final_submission_blocked',reason=str(exc),successful_checkpoints_preserved=True);raise

if __name__=='__main__':main()
