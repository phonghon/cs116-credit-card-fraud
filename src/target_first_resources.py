"""E23 telemetry/scoped supervision: no RAM/VRAM threshold or runtime gate."""
import os,time,subprocess,json
from pathlib import Path
import psutil
from src.shared_digit_resources import memory_snapshot
from scripts.catboost_process_tree_watchdog import (JsonlWriter,last_jsonl,process_tree,stop_tree,safe_publish_json,SupervisionFailure)

ROOT=Path(__file__).resolve().parents[1]
POLICY=dict(physical_RAM_floor=None,RSS_limit=None,VRAM_limit=None,runtime_limit=None,paging_allowed=True,CPU_threads=2,sequential=True,heartbeat_seconds=120,startup_seconds=600,OOM_microbatches=[16,8,4,2,1],activation_checkpointing_then_CPU=True)

def worker_watchdog(job,folder,stop,gpu_stats):
    writer=None
    try:
        process=psutil.Process()
        if os.name=='nt':
            try:process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            except psutil.AccessDenied:pass
        writer=JsonlWriter(folder/'worker_resources.jsonl');process.cpu_percent()
        while not stop.is_set():
            sample=memory_snapshot();m=process.memory_info();sample.update(rss_bytes=m.rss,private_bytes=getattr(m,'private',0),cpu_percent=process.cpu_percent(),**dict(gpu_stats))
            parent=psutil.Process(job['parent_pid'])
            if parent.create_time()!=job['parent_create_time']:raise RuntimeError('Supervisor PID reused')
            heartbeat=last_jsonl(folder/'supervisor_resources.jsonl');reason=None
            if time.time()-heartbeat['time_unix']>POLICY['heartbeat_seconds']:reason='Supervisor heartbeat absent120s: execution state unverifiable'
            sample['violation']=reason;writer.write(sample)
            if reason:
                safe_publish_json(folder/'worker_failure.json',dict(reason=reason,sample=sample));writer.close();os._exit(70)
            stop.wait(.5)
    except BaseException as exc:
        try:safe_publish_json(folder/'worker_failure.json',dict(reason='Watchdog failure: '+repr(exc)))
        finally:
            if writer:writer.close()
            os._exit(71)
    finally:
        if writer:writer.close()

def supervise(folder,argv):
    started=time.perf_counter();known={};reason=None;worker_root=None;heartbeat=None
    with (folder/'worker_console.txt').open('x',encoding='utf8') as log,JsonlWriter(folder/'supervisor_resources.jsonl') as telemetry:
        worker=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        try:
            worker_root=psutil.Process(worker.pid)
            while worker.poll() is None:
                try:children=process_tree(worker_root,known)
                except psutil.NoSuchProcess:children=[]
                rss=private=0
                for p in [psutil.Process()]+children:
                    try:m=p.memory_info();rss+=m.rss;private+=getattr(m,'private',0)
                    except psutil.NoSuchProcess:pass
                sample=memory_snapshot();elapsed=time.perf_counter()-started
                if (folder/'worker_resources.jsonl').exists():
                    try:heartbeat=last_jsonl(folder/'worker_resources.jsonl')
                    except SupervisionFailure:pass
                if heartbeat and time.time()-heartbeat['time_unix']>POLICY['heartbeat_seconds']:reason='Worker heartbeat absent120s: execution state unverifiable'
                if not heartbeat and elapsed>POLICY['startup_seconds']:reason='Worker startup heartbeat absent600s'
                if heartbeat and heartbeat.get('violation'):reason=heartbeat['violation']
                sample.update(rss_bytes=rss,private_bytes=private,elapsed_seconds=elapsed,reason=reason,known_worker_pids=list(known));telemetry.write(sample)
                if reason:stop_tree(worker_root,known);break
                time.sleep(.5)
            worker.wait(timeout=15)
        except BaseException:
            if worker_root is not None:stop_tree(worker_root,known)
            raise
        finally:
            if worker_root is not None:stop_tree(worker_root,known)
    result=dict(exit_code=worker.returncode,reason=reason,wall_seconds=time.perf_counter()-started,known_worker_pids=list(known),cleanup_scoped=True,resource_policy=POLICY)
    safe_publish_json(folder/'supervisor_result.json',result);return result
