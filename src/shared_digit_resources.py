"""E22 user-authorized paging policy; independent of historical experiment guards."""
import ctypes,json,os,subprocess,time,threading
from pathlib import Path
import psutil
from scripts.catboost_process_tree_watchdog import (JsonlWriter,last_jsonl,process_tree,stop_tree,safe_publish_json,SupervisionFailure)

ROOT=Path(__file__).resolve().parents[1]
GIB=1024**3
POLICY=dict(physical_RAM_floor_bytes=None,RSS_limit_bytes=None,paging_allowed=True,
    critical_commit_headroom_bytes=128*1024**2,CPU_threads=2,VRAM_limit_GiB=4.5,
    worker_budget_seconds=86400,startup_seconds=300,heartbeat_seconds=60)


def memory_snapshot():
    """Windows commit headroom includes available pagefile, unlike physical RAM."""
    vm=psutil.virtual_memory()
    if os.name=='nt':
        class MemoryStatus(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total_phys','avail_phys','total_pagefile','avail_pagefile','total_virtual','avail_virtual','avail_extended']]
        status=MemoryStatus();status.length=ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):raise ctypes.WinError()
        headroom=int(status.avail_pagefile);limit=int(status.total_pagefile)
    else:
        swap=psutil.swap_memory();headroom=int(vm.available+swap.free);limit=int(vm.total+swap.total)
    return dict(available_ram_bytes=int(vm.available),commit_available_bytes=headroom,commit_limit_bytes=limit,
                commit_used_bytes=limit-headroom,time_unix=time.time())


def memory_reason(sample):
    if sample['commit_available_bytes']<POLICY['critical_commit_headroom_bytes']:
        return 'Critical system commit headroom below128MiB: '+json.dumps(sample)
    return None


def check_memory():
    sample=memory_snapshot();reason=memory_reason(sample)
    if reason:raise MemoryError(reason)
    return sample


def worker_watchdog(job,folder,stop):
    """Heartbeat and parent ownership remain mandatory; low physical RAM is telemetry."""
    writer=None
    try:
        process=psutil.Process()
        if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        writer=JsonlWriter(folder/'worker_resources.jsonl');process.cpu_percent()
        while not stop.is_set():
            sample=memory_snapshot();m=process.memory_info();sample.update(rss_bytes=m.rss,private_bytes=getattr(m,'private',0),cpu_percent=process.cpu_percent())
            parent=psutil.Process(job['parent_pid'])
            if parent.create_time()!=job['parent_create_time']:raise RuntimeError('Supervisor PID reused')
            heartbeat=last_jsonl(folder/'supervisor_resources.jsonl');reason=memory_reason(sample)
            if time.time()-heartbeat['time_unix']>POLICY['heartbeat_seconds']:reason='Supervisor heartbeat stale60s'
            if time.time()-job['worker_started_unix']>=job['remaining_seconds']:reason='User-approved worker runtime budget exhausted'
            sample['violation']=reason;writer.write(sample)
            if reason:
                safe_publish_json(folder/'worker_failure.json',dict(reason=reason,sample=sample));writer.close();os._exit(70)
            stop.wait(.5)
    except BaseException as exc:
        try:safe_publish_json(folder/'worker_failure.json',dict(reason='Watchdog failure: '+repr(exc)))
        finally:
            if writer is not None:writer.close()
            os._exit(71)
    finally:
        if writer is not None:writer.close()


def supervise_pilot(folder,argv,total_seconds):
    """One scoped process tree; no physical-RAM/RSS veto while paging is possible."""
    started=time.perf_counter();known={};reason=None;worker_root=None;heartbeat=None
    with (folder/'worker_console.txt').open('x',encoding='utf8') as log,JsonlWriter(folder/'supervisor_resources.jsonl') as telemetry:
        worker=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        try:
            worker_root=psutil.Process(worker.pid)
            while worker.poll() is None:
                try:children=process_tree(worker_root,known)
                except psutil.NoSuchProcess:children=[]
                rss=private=0
                for process in [psutil.Process()]+children:
                    try:m=process.memory_info();rss+=m.rss;private+=getattr(m,'private',0)
                    except psutil.NoSuchProcess:pass
                sample=memory_snapshot();elapsed=time.perf_counter()-started
                if (folder/'worker_resources.jsonl').exists():
                    try:heartbeat=last_jsonl(folder/'worker_resources.jsonl')
                    except SupervisionFailure:pass
                reason=memory_reason(sample)
                if elapsed>=total_seconds:reason='User-approved worker runtime budget exhausted'
                if heartbeat and time.time()-heartbeat['time_unix']>POLICY['heartbeat_seconds']:reason='Worker heartbeat stale60s'
                if heartbeat is None and elapsed>POLICY['startup_seconds']:reason='Worker startup heartbeat timeout300s'
                if heartbeat and heartbeat.get('violation'):reason=heartbeat['violation']
                sample.update(rss_bytes=rss,private_bytes=private,elapsed_seconds=elapsed,reason=reason,known_worker_pids=list(known));telemetry.write(sample)
                if reason:stop_tree(worker_root,known);break
                time.sleep(.25)
            worker.wait(timeout=15)
        except BaseException:
            if worker_root is not None:stop_tree(worker_root,known)
            raise
        finally:
            if worker_root is not None:stop_tree(worker_root,known)
    result=dict(exit_code=worker.returncode,reason=reason,wall_seconds=time.perf_counter()-started,known_worker_pids=list(known),cleanup_scoped=True,resource_policy=POLICY)
    safe_publish_json(folder/'supervisor_result.json',result);return result
