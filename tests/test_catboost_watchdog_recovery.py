"""Regression vận hành, synthetic workloads; tuyệt đối không fit CatBoost."""
import ctypes
from ctypes import wintypes
import json,os,sys,time,tempfile,subprocess,unittest
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import psutil
from scripts import catboost_process_tree_watchdog as w
from scripts.continue_catboost_digit_te import supervise

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/evaluations/experiment12_catboost/resumed_20261115'


class WatchdogRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=OUT)
        self.folder=Path(self.temp.name);self.processes=[]
    def tearDown(self):
        for process in reversed(self.processes):
            try:w.stop_tree(psutil.Process(process.pid),grace=.5)
            except psutil.NoSuchProcess:pass
        self.temp.cleanup()
    def idle(self):
        p=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(60)'],creationflags=subprocess.CREATE_NO_WINDOW)
        self.processes.append(p);return p
    def scope(self):
        folder=self.folder/'resumed_20261115';folder.mkdir()
        (folder/'protocol_manifest.json').write_text('{}',encoding='utf-8')
        (folder/'fit_ledger.json').write_text('[]',encoding='utf-8')
        return folder
    def lock_read(self,path):
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        kernel.CreateFileW.restype=wintypes.HANDLE
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.CreateFileW(str(path),0x80000000,3,None,3,128,None)
        if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
        return kernel,handle

    def test_01_normal_jsonl_logging_and_partial_tail(self):
        p=self.folder/'telemetry.jsonl'
        with w.JsonlWriter(p) as writer:
            writer.write(dict(seq=1));writer.write(dict(seq=2))
        with p.open('ab') as stream:stream.write(b'{"partial":')
        self.assertEqual(w.last_jsonl(p),{'seq':2})

    def test_02_single_writer_rejects_second_process(self):
        p=self.folder/'shared.jsonl'
        with w.JsonlWriter(p) as writer:
            code="from scripts.catboost_process_tree_watchdog import JsonlWriter;import sys;JsonlWriter(sys.argv[1])"
            r=subprocess.run([sys.executable,'-B','-c',code,str(p)],cwd=ROOT,capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertNotEqual(r.returncode,0);writer.write({'still_owned':True})
        self.assertTrue(w.last_jsonl(p)['still_owned'])

    def test_03_unique_temps_parallel_publish_valid_json(self):
        names=[]
        def replace(source,target):names.append(str(source));os.replace(source,target)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda i:w.safe_publish_json(self.folder/f'state{i}.json',{'i':i},replace=replace),range(4)))
        self.assertEqual(len(set(names)),4)
        self.assertFalse(list(self.folder.glob('*.tmp')))

    def test_04_real_windows_locked_replace_reproduces_winerror5(self):
        p=self.folder/'locked.json';p.write_text('{"old":true}',encoding='utf-8')
        kernel,handle=self.lock_read(p)
        try:
            with self.assertRaises(PermissionError) as caught:w.safe_publish_json(p,{'new':True},retries=2,delay=.005)
            self.assertIn(caught.exception.winerror,[5,32])
            self.assertEqual(json.loads(p.read_text()),{'old':True})
        finally:kernel.CloseHandle(handle)
        w.safe_publish_json(p,{'new':True});self.assertTrue(json.loads(p.read_text())['new'])

    def test_05_reader_lock_does_not_block_jsonl_append(self):
        p=self.folder/'append.jsonl'
        with w.JsonlWriter(p) as writer:
            kernel,handle=self.lock_read(p)
            try:
                for i in range(10):writer.write({'i':i})
            finally:kernel.CloseHandle(handle)
        self.assertEqual(w.last_jsonl(p),{'i':9})

    def test_06_simulated_permission_error_bounded_retry_success(self):
        calls=[]
        def transient(source,target):
            calls.append(1)
            if len(calls)<3:raise PermissionError('simulated transient file lock')
            os.replace(source,target)
        p=self.folder/'retry.json';w.safe_publish_json(p,{'ok':True},retries=4,delay=.001,replace=transient)
        self.assertEqual(len(calls),3);self.assertTrue(json.loads(p.read_text())['ok'])

    def test_07_persistent_failure_preserves_checkpoint_and_stops_retry(self):
        p=self.folder/'checkpoint.json';p.write_text('{"keep":42}')
        with patch.object(w.os,'replace',side_effect=PermissionError('persistent')) as replace:
            with self.assertRaises(PermissionError):w.safe_publish_json(p,{'bad':1},retries=3,delay=.001)
        self.assertEqual(replace.call_count,3);self.assertEqual(json.loads(p.read_text()),{'keep':42})
        self.assertFalse(list(self.folder.glob('*.tmp')))

    def test_08_heartbeat_staleness_detected(self):
        lease=self.folder/'lease.jsonl';config=self.folder/'session.json'
        process=psutil.Process()
        config.write_text(json.dumps(dict(session_id='test',lease_path=str(lease),watchdog_pid=process.pid,watchdog_create_time=process.create_time())))
        with w.JsonlWriter(lease) as writer:
            writer.write(dict(kind='heartbeat',session_id='test',utc_epoch=time.time()))
            w.assert_session_health(config)
            writer.write(dict(kind='heartbeat',session_id='test',utc_epoch=time.time()-4))
            with self.assertRaises(w.SupervisionFailure):w.assert_session_health(config)

    def test_09_watchdog_unexpected_exit_supervisor_stops_main_tree(self):
        folder=self.scope()
        code="""import os,json,time,pathlib,subprocess,sys,psutil
p=pathlib.Path(os.environ['EXPERIMENT12_SUPERVISION_SESSION'])
while not p.exists():time.sleep(.02)
c=json.loads(p.read_text());child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
(p.parent/'toy_child.json').write_text(json.dumps({'pid':child.pid,'created':psutil.Process(child.pid).create_time()}))
time.sleep(.8);psutil.Process(c['watchdog_pid']).terminate();time.sleep(60)
"""
        rc=supervise([sys.executable,'-B','-c',code],ROOT,folder)
        self.assertNotEqual(rc,0)
        result=json.loads(next(folder.glob('supervision_result_*.json')).read_text())
        self.assertIsNotNone(result['failure'])
        child=json.loads((folder/'toy_child.json').read_text())
        try:self.assertFalse(psutil.Process(child['pid']).is_running())
        except psutil.NoSuchProcess:pass

    def test_10_scoped_shutdown_preserves_unrelated_process(self):
        target=self.idle();unrelated=self.idle()
        time.sleep(.2);known={};w.process_tree(psutil.Process(target.pid),known)
        self.assertEqual(w.stop_tree(psutil.Process(target.pid),known,grace=.5),[])
        self.assertIsNone(unrelated.poll())

    def test_11_child_cleanup_and_checkpoint_preservation(self):
        checkpoint=self.folder/'keep.bin';checkpoint.write_bytes(b'valid checkpoint')
        marker=self.folder/'child.json'
        code="import subprocess,sys,time,json,pathlib;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);pathlib.Path(sys.argv[1]).write_text(json.dumps({'pid':p.pid}));time.sleep(60)"
        root=subprocess.Popen([sys.executable,'-B','-c',code,str(marker)],creationflags=subprocess.CREATE_NO_WINDOW);self.processes.append(root)
        for _ in range(100):
            if marker.exists():break
            time.sleep(.02)
        known={};w.process_tree(psutil.Process(root.pid),known)
        self.assertEqual(w.stop_tree(psutil.Process(root.pid),known,grace=.5),[])
        self.assertEqual(checkpoint.read_bytes(),b'valid checkpoint')

    def test_12_resource_limits_stay_active(self):
        self.assertIsNone(w.limits_status(3072,2048,None,599,0,100)[0])
        _,since=w.limits_status(3073,3000,None,0,0,100)
        self.assertEqual(w.limits_status(3073,3000,since,0,0,105)[0],'resource_blocked')
        self.assertEqual(w.limits_status(10,2047,100,0,0,105)[0],'resource_blocked')
        self.assertEqual(w.limits_status(10,3000,None,600,0,100)[0],'budget_blocked')
        self.assertEqual(w.limits_status(10,3000,None,1,10799,100)[0],'budget_blocked')

    def test_13_persistent_telemetry_failure_terminates_worker(self):
        folder=self.scope();target=self.idle();time.sleep(.2)
        known={};w.process_tree(psutil.Process(target.pid),known)
        args=['watchdog','--pid',str(target.pid),'--out',str(folder),'--session-id','failuretest']
        with patch.object(sys,'argv',args),patch.object(w.JsonlWriter,'write',side_effect=PermissionError('simulated disk failure')):
            self.assertEqual(w.main(),2)
        self.assertFalse(any(p.is_running() for p in known.values()))

    def test_14_graceful_normal_supervised_exit_no_orphans(self):
        folder=self.scope()
        rc=supervise([sys.executable,'-B','-c','import time;time.sleep(1)'],ROOT,folder)
        self.assertEqual(rc,0)
        result=json.loads(next(folder.glob('supervision_result_*.json')).read_text())
        self.assertIsNone(result['failure']);self.assertGreater(result['heartbeats'],0)

    def test_15_resume_resolution_never_changes_completed_model(self):
        from scripts.run_catboost_digit_te_cv import verify_fit,resolve_fit_prefix
        from src.common import sha256
        from src.catboost_digit_te import PROTOCOL
        prefix=OUT/'fits/seed42_fold1_inner_depth2';before=sha256(prefix.with_suffix('.json'))
        self.assertEqual(resolve_fit_prefix(prefix),prefix)
        fit=verify_fit(prefix,sha256(PROTOCOL))
        self.assertEqual(fit['tree_count'],2088);self.assertEqual(before,sha256(prefix.with_suffix('.json')))


if __name__=='__main__':unittest.main(verbosity=2)
