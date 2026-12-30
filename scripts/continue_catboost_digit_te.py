"""Public continuation entry: frozen runner + Windows process-tree watchdog."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import subprocess
import time
import os,json,uuid,threading,queue,traceback
import psutil
from scripts.catboost_process_tree_watchdog import JsonlWriter,safe_publish_json,stop_tree,process_tree


def supervise(command,root,out):
    """Supervise đúng main tree; legacy run_state không được coi là heartbeat."""
    session=uuid.uuid4().hex
    lease=out/f'supervision_lease_{session}.jsonl';config=out/f'supervision_session_{session}.json'
    environment=dict(os.environ,EXPERIMENT12_SUPERVISION_SESSION=str(config))
    messages=queue.Queue();failure=None;heartbeats=0;last_heartbeat=None;started=time.time()
    with (out/f'watchdog_stderr_{session}.log').open('w',encoding='utf-8') as errorlog,JsonlWriter(lease) as writer:
        child=subprocess.Popen(command,cwd=root,env=environment,creationflags=subprocess.CREATE_NO_WINDOW)
        watchdog=subprocess.Popen([sys.executable,'-B','-X','utf8',str(root/'scripts/catboost_process_tree_watchdog.py'),
            '--pid',str(child.pid),'--out',str(out),'--session-id',session],cwd=root,
            stdout=subprocess.PIPE,stderr=errorlog,text=True,encoding='utf-8',bufsize=1,creationflags=subprocess.CREATE_NO_WINDOW)
        watchdog_process=psutil.Process(watchdog.pid);watchdog_known={watchdog.pid:watchdog_process}
        try:
            safe_publish_json(config,dict(session_id=session,root_pid=child.pid,watchdog_pid=watchdog.pid,
                watchdog_create_time=psutil.Process(watchdog.pid).create_time(),lease_path=str(lease),max_heartbeat_age_seconds=3))
        except (OSError,psutil.NoSuchProcess):
            stop_tree(psutil.Process(child.pid));watchdog.terminate();watchdog.wait(timeout=3);raise
        def receive():
            try:
                for line in watchdog.stdout:
                    if line.strip():messages.put(json.loads(line))
            except (OSError,json.JSONDecodeError) as exc:messages.put(dict(kind='fatal',reason=str(exc),session_id=session))
        reader=threading.Thread(target=receive,daemon=True);reader.start()
        try:
            while child.poll() is None:
                try:process_tree(watchdog_process,watchdog_known)
                except psutil.NoSuchProcess:pass
                try:
                    record=messages.get(timeout=.1)
                    if record.get('session_id')!=session:raise RuntimeError('Watchdog session mismatch')
                    writer.write(record)
                    if record.get('kind')=='fatal':failure=record.get('reason','Watchdog fatal');break
                    last_heartbeat=record['utc_epoch'];heartbeats+=1
                except queue.Empty:pass
                if child.poll() is not None:break
                if watchdog.poll() is not None:
                    failure=f'Watchdog unexpected exit {watchdog.returncode}';break
                if (last_heartbeat is None and time.time()-started>10) or (last_heartbeat is not None and time.time()-last_heartbeat>3):
                    failure='Watchdog heartbeat timeout';break
        except (OSError,RuntimeError,KeyError) as exc:
            traceback.print_exc(file=errorlog);failure=f'{type(exc).__name__}: {exc}'
        if failure:
            try:writer.write(dict(kind='fatal',session_id=session,utc_epoch=time.time(),reason=failure))
            except OSError:pass # IPC/file failure is already fatal; tree shutdown below is unconditional.
            try:child.wait(timeout=3)
            except subprocess.TimeoutExpired:stop_tree(psutil.Process(child.pid))
        child.wait()
        try:watchdog.wait(timeout=3)
        except subprocess.TimeoutExpired:
            stop_tree(watchdog_process,watchdog_known);watchdog.wait(timeout=3)
        # A killed venv launcher must not leave the actual watchdog Python orphaned.
        stop_tree(watchdog_process,watchdog_known,grace=1)
        reader.join(timeout=1)
    if failure:
        ledger_path=out/'fit_ledger.json'
        if ledger_path.exists():
            ledger=json.loads(ledger_path.read_text(encoding='utf-8'))
            from datetime import datetime,timezone
            for item in ledger:
                if item['status']=='started':item.update(status='runtime_blocked',reason=failure,partial_score_valid=False,
                    worker_wall_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(item['started_at_utc'])).total_seconds())
            safe_publish_json(ledger_path,ledger)
        safe_publish_json(out/'run_state.json',dict(status='runtime_blocked',reason=failure,session_id=session,full_oof_valid=False))
    safe_publish_json(out/f'supervision_result_{session}.json',dict(session_id=session,heartbeats=heartbeats,
        child_exit_code=child.returncode,watchdog_exit_code=watchdog.returncode,failure=failure,
        last_heartbeat_epoch=last_heartbeat,wall_seconds=time.time()-started))
    return 2 if failure else child.returncode


def main():
    root=Path(__file__).resolve().parents[1]
    args=sys.argv[1:]
    command=[sys.executable,'-B','-X','utf8',str(root/'scripts/run_catboost_digit_te_cv.py'),*args]
    if args!=['--run']:
        return subprocess.call(command,cwd=root,creationflags=subprocess.CREATE_NO_WINDOW)
    return supervise(command,root,root/'results/evaluations/experiment12_catboost/resumed_20261115')


if __name__=='__main__':sys.exit(main())
