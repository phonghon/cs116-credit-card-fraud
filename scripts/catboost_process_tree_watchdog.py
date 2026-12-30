"""Guard bổ sung Windows venv descendant accounting; không đổi model/protocol."""
import argparse,json,time,sys,os,uuid,tempfile,traceback
from datetime import datetime,timezone
from pathlib import Path
import psutil


class SupervisionFailure(RuntimeError):
    pass


def safe_publish_json(path, value, retries=5, delay=.02, replace=None):
    """Unique temp, closed handle, bounded retry; never suppress persistent IO failure."""
    path=Path(path);replace=replace or os.replace
    fd,name=tempfile.mkstemp(prefix=f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex}.',suffix='.tmp',dir=path.parent)
    temporary=Path(name)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as stream:
            stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
            stream.flush();os.fsync(stream.fileno())
        for attempt in range(retries):
            try:
                replace(temporary,path);return
            except PermissionError:
                if attempt+1==retries:raise
                time.sleep(delay)
    finally:
        if temporary.exists():temporary.unlink()


class JsonlWriter:
    """One owner per immutable session file. Readers never contend with rename."""
    def __init__(self,path):
        self.path=Path(path);self.lock=Path(str(path)+'.writer.lock');self.stream=None
        fd=os.open(self.lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        with os.fdopen(fd,'w') as owner:owner.write(str(os.getpid()))
        try:self.stream=self.path.open('x',encoding='utf-8',buffering=1)
        except (OSError,ValueError):self.lock.unlink();raise
    def write(self,value):
        self.stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');self.stream.flush()
    def close(self):
        if self.stream is not None:self.stream.close();self.stream=None
        if self.lock.exists():self.lock.unlink()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def last_jsonl(path):
    with Path(path).open('rb') as stream:
        stream.seek(0,2);size=stream.tell();stream.seek(max(0,size-8192));data=stream.read()
    complete=data.split(b'\n')[:-1]
    if not complete:raise SupervisionFailure('Chưa có complete heartbeat record')
    return json.loads(complete[-1])


def assert_session_health(path,max_age=3):
    try:
        config=json.loads(Path(path).read_text(encoding='utf-8'))
        heartbeat=last_jsonl(config['lease_path'])
        if heartbeat['session_id']!=config['session_id'] or heartbeat.get('kind')!='heartbeat':
            raise SupervisionFailure('Watchdog fatal/stale session')
        if time.time()-heartbeat['utc_epoch']>max_age:raise SupervisionFailure('Watchdog heartbeat quá3giây')
        process=psutil.Process(config['watchdog_pid'])
        if not process.is_running() or process.create_time()!=config['watchdog_create_time']:
            raise SupervisionFailure('Watchdog đã thoát hoặc PID bị reuse')
        return heartbeat
    except (OSError,KeyError,json.JSONDecodeError,psutil.NoSuchProcess) as exc:
        raise SupervisionFailure(f'Không xác minh được watchdog: {exc}') from exc


def process_tree(root,known=None):
    known={} if known is None else known
    for process in [root]+root.children(recursive=True):known[process.pid]=process
    alive=[]
    for process in known.values():
        try:
            if process.is_running() and process.status()!=psutil.STATUS_ZOMBIE:alive.append(process)
        except psutil.NoSuchProcess:pass
    return alive


def stop_tree(root,known=None,grace=2):
    try:processes=process_tree(root,known)
    except psutil.NoSuchProcess:processes=list((known or {}).values())
    for process in reversed(processes):
        try:process.terminate()
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(processes,timeout=grace)
    for process in alive:
        try:process.kill()
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(alive,timeout=grace)
    return [p.pid for p in alive]


def limits_status(rss,available,violation_since,elapsed,consumed,now):
    violation=rss>3072 or available<2048
    since=(now if violation_since is None else violation_since) if violation else None
    status='resource_blocked' if since is not None and now-since>=5 else None
    if elapsed>=600 or consumed+elapsed>=10800:status='budget_blocked'
    return status,since


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pid',type=int,required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--output-name',default=None)
    ap.add_argument('--session-id',default=None)
    args=ap.parse_args();root=psutil.Process(args.pid);out=Path(args.out).resolve()
    assert out.name=='resumed_20261115' and (out/'protocol_manifest.json').is_file()
    samples={};violation=None;stopped=None;read_failed_since=None
    session=args.session_id or uuid.uuid4().hex
    if not session.isalnum():raise ValueError('Invalid session ID')
    path=out/(args.output_name or f'resource_telemetry_{session}.jsonl')
    if path.parent!=out:raise ValueError('Telemetry phải trong run folder')
    known={root.pid:root}
    try:
      with JsonlWriter(path) as writer:
       while root.is_running() and root.status()!=psutil.STATUS_ZOMBIE:
        try:
            processes=process_tree(root,known)
            rss=private=0
            for process in processes:
                try:
                    m=process.memory_info();rss+=m.rss;private+=getattr(m,'private',m.vms)
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            available=psutil.virtual_memory().available/2**20;rss/=2**20;private/=2**20
            try:
                ledger=json.loads((out/'fit_ledger.json').read_text(encoding='utf-8'));read_failed_since=None
            except (FileNotFoundError,json.JSONDecodeError):
                read_failed_since=read_failed_since or time.perf_counter()
                if time.perf_counter()-read_failed_since>2:raise SupervisionFailure('Fit ledger không đọc được trong2giây')
                ledger=[]
            active=next((r for r in reversed(ledger) if r['status']=='started'),None)
            fit=active['fit_id'] if active else 'between_fits_or_evaluation'
            if fit not in samples:
                samples[fit]={'peak_combined_rss_mib':0,'peak_combined_private_mib':0,'minimum_available_mib':1e20,'sample_count':0,
                    'first_sample_utc_epoch':time.time(),'process_tree_included':True}
            record=samples[fit];record['peak_combined_rss_mib']=max(record['peak_combined_rss_mib'],rss)
            record['peak_combined_private_mib']=max(record['peak_combined_private_mib'],private)
            record['minimum_available_mib']=min(record['minimum_available_mib'],available);record['sample_count']+=1
            elapsed=0;consumed=sum(r.get('worker_wall_seconds',0) for r in ledger)
            if active:
                elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(active['started_at_utc'])).total_seconds()
                consumed=sum(r.get('worker_wall_seconds',0) for r in ledger if r['status']!='started')
            stopped,violation=limits_status(rss,available,violation,elapsed,consumed,time.perf_counter())
            if stopped:
                state={'status':stopped,'reason':'Full process tree10min/fit or3h cumulative' if stopped=='budget_blocked' else 'Full process tree RSS/available RAM guard sustained5s','fit_id':fit,
                    'actual_rss_mib':rss,'available_mib':available,'no_partial_fit_score_valid':True}
                safe_publish_json(out/f'watchdog_stop_{session}.json',state)
                print(json.dumps(dict(kind='fatal',session_id=session,utc_epoch=time.time(),reason=state['reason'])),flush=True)
                stop_tree(root,known)
            result={'root_pid':args.pid,'poll_seconds':.2,'maximum_rss_mib':3072,'minimum_available_mib':2048,
                'sustained_violation_seconds':5,'per_fit_seconds':600,'cumulative_seconds':10800,
                'known_descendant_pids':list(known),'status':stopped or 'monitoring','fits':samples,
                'coverage_note':'Added during second fit; first-fit full-tree RSS peak not captured; original system available guard covered all fits'}
            writer.write(dict(kind='sample',session_id=session,utc_epoch=time.time(),fit_id=fit,
                rss_mib=rss,private_mib=private,available_mib=available,status=stopped or 'monitoring'))
            print(json.dumps(dict(kind='heartbeat',session_id=session,utc_epoch=time.time(),fit_id=fit)),flush=True)
            if stopped:break
            time.sleep(.2)
        except psutil.NoSuchProcess:break
      safe_publish_json(out/f'process_tree_resource_usage_{session}.json',dict(session_id=session,status=stopped or 'finished',
          fits=samples,poll_seconds=.2,resource_limits=dict(rss_mib=3072,available_mib=2048,fit_seconds=600,total_seconds=10800)))
    except (OSError,ValueError,SupervisionFailure) as exc:
        traceback.print_exc()
        print(json.dumps(dict(kind='fatal',session_id=session,utc_epoch=time.time(),reason=f'{type(exc).__name__}: {exc}')),flush=True)
        stop_tree(root,known)
        return 2
    return 0


if __name__=='__main__':sys.exit(main())
