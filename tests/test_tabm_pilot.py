"""Correctness tests synthetic cho Experiment13A; không train competition data."""
import copy
import io
import unittest
import numpy as np
import pandas as pd
import torch
from src.tabm_feature_adapter import (FeatureAdapter, MixedTabM, NUMERIC, CATEGORICAL,
    BOOLEAN, ORIGINAL, headwise_bce, probabilities, resource_violation)


def fixture():
    rng = np.random.default_rng(13)
    frame = pd.DataFrame(rng.normal(size=(80, 13)), columns=NUMERIC)
    frame[NUMERIC[0]] = 7.0  # constant
    frame[NUMERIC[1]] = np.tile([1., 2.], 40)  # low cardinality/ties
    for c in CATEGORICAL:
        frame[c] = np.tile(['a', 'b'], 40)
    for c in BOOLEAN:
        frame[c] = rng.integers(0, 2, len(frame))
    return frame[ORIGINAL], rng.uniform(size=(80, 18))


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_scaler_bins_vocab_training_only(self):
        f, te = fixture(); adapter = FeatureAdapter().fit(f, te)
        old = copy.deepcopy(adapter.schema())
        validation = f.iloc[:10].copy(); validation[NUMERIC] = 1e6
        validation[CATEGORICAL] = 'unseen'
        x = adapter.transform(validation, te[:10])
        self.assertEqual(old, adapter.schema())
        self.assertTrue(all(torch.isfinite(a).all() for a in x))
        self.assertTrue((x[2] == 2).all())
        self.assertTrue((x[0][:, 0] == 0).all())
        np.testing.assert_allclose(adapter.num_mean, f[NUMERIC].mean())
        np.testing.assert_allclose(adapter.te_mean, te.mean(0))

    def test_quantile_ties_constants_and_shape(self):
        f, te = fixture(); a = FeatureAdapter().fit(f, te)
        for edges in a.bins:
            self.assertTrue(torch.isfinite(edges).all())
            self.assertTrue((edges.diff() > 0).all())
            self.assertLessEqual(len(edges), 33)
        self.assertLess(len(a.bins[1]), 33)
        x = a.transform(f, te)
        model = MixedTabM(a.bins, a.cardinalities)
        self.assertEqual(tuple(model.ple(x[0]).shape), (80, 13, 16))

    def test_exact_architecture_and_all_representations(self):
        f, te = fixture(); a = FeatureAdapter().fit(f, te)
        import tabm
        for representation in ['D0', 'D1', 'D2']:
            model = MixedTabM(a.bins, a.cardinalities, representation)
            self.assertIsInstance(model.backbone, tabm.MLPBackboneMiniEnsemble)
            self.assertEqual(model.backbone.k, 8)
            self.assertEqual(tuple(model(*a.transform(f, te, representation)).shape), (80, 8, 1))
            # Hidden layers được kiểm tra bằng shape, không dựa vào config string.
            hidden = [m for m in model.backbone.modules() if isinstance(m, torch.nn.Linear)]
            self.assertEqual(len(hidden), 3)
            self.assertTrue(all(m.out_features == 256 for m in hidden))
            self.assertEqual(sum(isinstance(m, torch.nn.Dropout) and m.p == .1 for m in model.backbone.modules()), 3)

    def test_bce_is_mean_head_loss(self):
        z = torch.tensor([[[-4.], [2.], [1.], [0.], [3.], [-1.], [7.], [-2.]]])
        y = torch.ones(1)
        actual = headwise_bce(z, y)
        expected = torch.stack([torch.nn.functional.binary_cross_entropy_with_logits(z[:, k, 0], y) for k in range(8)]).mean()
        torch.testing.assert_close(actual, expected)
        self.assertGreater(abs((actual-torch.nn.functional.binary_cross_entropy_with_logits(z.mean(1).squeeze(-1), y)).item()), .1)

    def test_probability_mean_before_aggregation(self):
        z = torch.tensor([[[-8.], [2.], [2.], [2.], [2.], [2.], [2.], [2.]]])
        p = probabilities(z)
        torch.testing.assert_close(p, z.sigmoid().mean(1).squeeze(-1))
        self.assertGreater(abs((p-z.mean(1).sigmoid().squeeze(-1)).item()), .01)
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_backward_update_and_reload(self):
        f, te = fixture(); a = FeatureAdapter().fit(f, te)
        x = a.transform(f, te); model = MixedTabM(a.bins, a.cardinalities)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0003)
        loss = headwise_bce(model(*x), torch.arange(80).float() % 2)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
        before = model.output.weight.detach().clone(); optimizer.step()
        self.assertFalse(torch.equal(before, model.output.weight))
        model.eval()
        with torch.no_grad():
            prediction = probabilities(model(*x))
            buffer = io.BytesIO(); torch.save(model.state_dict(), buffer); buffer.seek(0)
            reloaded = MixedTabM(a.bins, a.cardinalities); reloaded.load_state_dict(torch.load(buffer, weights_only=True)); reloaded.eval()
            torch.testing.assert_close(prediction, probabilities(reloaded(*x)), atol=0, rtol=0)

    def test_schema_and_nonfinite_rejected(self):
        f, te = fixture(); a = FeatureAdapter().fit(f, te)
        with self.assertRaises(ValueError):
            a.transform(f[f.columns[::-1]], te)
        bad = te.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            a.transform(f, bad)
        f.loc[0, BOOLEAN[0]] = 2
        with self.assertRaises(ValueError):
            a.transform(f, te)

    def test_resource_guard_boundaries(self):
        gib = 1024**3
        self.assertIsNone(resource_violation(2*gib, 3*gib, 4.5*gib, 2699))
        self.assertIn('RAM', resource_violation(2*gib-1, 0, 0, 0))
        self.assertIn('RSS', resource_violation(3*gib, 3*gib+1, 0, 0))
        self.assertIn('GPU', resource_violation(3*gib, 0, 4.5*gib+1, 0))
        self.assertIn('runtime', resource_violation(3*gib, 0, 0, 2700))


if __name__ == '__main__':
    unittest.main()


class RecoverySafetyTests(unittest.TestCase):
    def test_failed_checkpoint_replace_preserves_valid_previous(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from scripts.run_tabm_pilot import atomic_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'epoch.pt'
            atomic_checkpoint(path, {'epoch': 1, 'tensor': torch.ones(3)})
            with patch('scripts.run_tabm_pilot.os.replace', side_effect=PermissionError('locked')):
                with self.assertRaises(PermissionError):
                    atomic_checkpoint(path, {'epoch': 2})
            self.assertEqual(torch.load(path, weights_only=True)['epoch'], 1)
            self.assertFalse(list(Path(tmp).glob('*.tmp')))

    def test_runtime_cleanup_scoped_and_checkpoint_preserved(self):
        import tempfile, subprocess, sys
        from pathlib import Path
        from scripts.run_tabm_pilot import supervise_pilot
        unrelated = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(30)'], creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp); (path/'checkpoint.pt').write_bytes(b'keep')
                result = supervise_pilot(path, [sys.executable, '-B', '-c', 'import time; time.sleep(30)'], total_seconds=.75)
                self.assertIsNotNone(result['reason'])
                self.assertIsNone(unrelated.poll())
                self.assertEqual((path/'checkpoint.pt').read_bytes(), b'keep')
        finally:
            unrelated.terminate(); unrelated.wait(timeout=5)

    def test_stale_heartbeat_stops_worker(self):
        import tempfile, subprocess, sys, json, time
        from pathlib import Path
        from scripts.run_tabm_pilot import supervise_pilot
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'worker_resources.jsonl').write_text(json.dumps({'time_unix': time.time()-20, 'violation': None})+'\n')
            result = supervise_pilot(path, [sys.executable, '-B', '-c', 'import time; time.sleep(30)'])
            self.assertEqual(result['reason'], 'Worker heartbeat stale')
