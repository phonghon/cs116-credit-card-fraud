"""E26 persistent, exclusive, resumable entrypoint. No confirmation tuning."""
import os,sys,argparse,traceback,time
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[key]='2'
from src.locked_confirmation import OUT,Lock,freeze,run,run_tests,atomic_json,verify_protocol,manifest
from threadpoolctl import threadpool_limits

def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--report',action='store_true');g.add_argument('--test',action='store_true');args=parser.parse_args()
    with Lock(),threadpool_limits(limits=2):
        try:
            if args.preflight:freeze();run_tests()
            elif args.test:verify_protocol();run_tests()
            elif args.report:
                verify_protocol()
                from src.locked_confirmation_reporting import report
                report();manifest()
            else:run()
        except BaseException as exc:
            atomic_json(OUT/'failure.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),time_unix=time.time()))
            atomic_json(OUT/'run_state.json',dict(status='confirmation_blocked',reason=str(exc),successful_checkpoints_preserved=True,no_protocol_rescue=True));raise

if __name__=='__main__':main()
