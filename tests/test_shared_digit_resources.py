"""Actual paging policy and scoped-supervisor regression tests; no model training."""
import sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from src import shared_digit_resources as r


class ResourcePolicyTests(unittest.TestCase):
    def sample(self,available=512*1024**2,commit=8*1024**3):
        return dict(available_ram_bytes=available,commit_available_bytes=commit,commit_limit_bytes=26*1024**3,commit_used_bytes=26*1024**3-commit,time_unix=time.time())
    def test_low_physical_RAM_does_not_block(self):
        for available in [64*1024**2,512*1024**2,1536*1024**2]:self.assertIsNone(r.memory_reason(self.sample(available=available)))
    def test_RSS_over_old_limit_does_not_block(self):
        sample=self.sample();sample['rss_bytes']=5*1024**3;self.assertIsNone(r.memory_reason(sample))
    def test_only_critical_commit_blocks(self):
        with patch.object(r,'memory_snapshot',return_value=self.sample(commit=64*1024**2)):
            with self.assertRaisesRegex(MemoryError,'Critical system commit'):r.check_memory()
    def test_live_commit_snapshot(self):
        s=r.memory_snapshot();self.assertGreater(s['commit_limit_bytes'],0);self.assertGreaterEqual(s['commit_available_bytes'],0);self.assertGreater(s['available_ram_bytes'],0)
    def test_actual_supervisor_allows_low_RAM(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);code="import time;from pathlib import Path;from scripts.catboost_process_tree_watchdog import JsonlWriter;w=JsonlWriter(Path("+repr(str(folder/'worker_resources.jsonl'))+"));w.write({'time_unix':time.time(),'violation':None});time.sleep(.5);w.close()"
            with patch.object(r,'memory_snapshot',side_effect=lambda:self.sample()):result=r.supervise_pilot(folder,[sys.executable,'-B','-X','utf8','-c',code],total_seconds=30)
            self.assertEqual(result['exit_code'],0);self.assertIsNone(result['reason']);self.assertTrue(result['cleanup_scoped'])
    def test_actual_supervisor_stops_only_own_exhausted_worker(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(r,'memory_snapshot',side_effect=lambda:self.sample(commit=64*1024**2)):
                result=r.supervise_pilot(Path(d),[sys.executable,'-B','-c','import time;time.sleep(10)'],total_seconds=30)
            self.assertIn('Critical system commit',result['reason']);self.assertTrue(result['cleanup_scoped'])

if __name__=='__main__':unittest.main()
