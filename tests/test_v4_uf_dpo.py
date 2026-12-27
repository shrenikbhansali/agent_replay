import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np

from tiebench import load_json, save_json
from v4 import uf_bank as b, uf_dpo as run, uf_network as nn, uf_design as d


class BatchTest(unittest.TestCase):
    def batches(self):
        items = [([1, 2], [3, 4]), ([1, 2], [5, 4, 3]), ([3], [7]), ([3], [7])]
        toks, q, c, o = [], [], [], [0]
        b.add_batch(toks, q, c, o, items, [False, True, False, False])
        return dict(
            tokens=np.concatenate(toks), q=np.array(q), clip=np.array(c, bool), offset=np.array(o)
        )

    def test_response_format(self):
        arr = self.batches()
        table, v, length = nn.examples(arr, np.arange(4), 888)
        self.assertEqual(
            table.tolist(),
            [[1, 2, 3, 4, 888], [1, 2, 5, 4, 3], [3, 7, 888, 888, 888], [3, 7, 888, 888, 888]],
        )
        self.assertEqual(v.tolist(), [2, 2, 1, 1])
        self.assertEqual(length.tolist(), [4, 5, 2, 2])
        proof = b.part("x", np.arange(4).reshape(2, 2), arr)
        self.assertEqual((proof["pairs"], proof["identical"], proof["clipped"]), (2, 1, 1))
        with self.assertRaises(AssertionError):
            b.part("x", np.array([[1, 3]]), arr)

    def test_training_examples(self):
        s = np.random.default_rng(9)
        n = 32 * 14
        sizes = s.integers(2, 1025, size=n * 2)
        data = dict(bridge=np.arange(n * 2).reshape(n, 2), offset=np.r_[0, sizes.cumsum()])
        order = s.permutation(n).tolist()
        for i, batches in enumerate(nn.training_steps(data, "bridge", order)):
            self.assertEqual(sorted(sum(batches, [])), sorted(order[i * 32 : (i + 1) * 32]))
            for group in batches:
                self.assertLessEqual(len(group) * 2 * sizes[data["bridge"][group]].max(), nn.TRAIN_CAP)
        values = np.array([nn.lr(i, 512) for i in range(512)])
        self.assertAlmostEqual(values[-1], 0.0)
        self.assertAlmostEqual(values.max(), nn.RATE)
        self.assertTrue((np.diff(values[:25]) > 0).all() and (np.diff(values[24:]) < 0).all())

    def test_recover(self):
        arr = self.batches()
        cfg = dict(domain=None)

        def sim(model, data, ids, pad):
            return -ids

        with tempfile.TemporaryDirectory() as root, patch.object(
            run, "reader_logps", sim
        ), patch.object(run, "CHUNK", 2), patch.object(run, "information", lambda: dict(job="22")):
            p = Path(root)
            run.evaluate(None, p, arr, 0, cfg, None, 0)
            scores, _ = run.read_parts(arr, p, 0, cfg)
            np.testing.assert_array_equal(scores, -np.arange(4))
            (p / "complete.json").unlink()
            with patch.object(run, "reader_logps", lambda *_: self.fail("recomputed a complete chunk")):
                run.evaluate(None, p, arr, 0, cfg, None, 0)
            z = load_json(p / "part_0000.json")
            z["values"][0] -= 1
            save_json(p / "part_0000.json", z, overwrite=True)
            with self.assertRaises(AssertionError):
                run.read_parts(arr, p, 0, cfg)

    def test_rollout(self):
        for name in d.DOMAINS:
            self.assertTrue(run.key(name, None, 1, d.SEEDS[0]).startswith(name + "_soft"))
            with self.assertRaises(AssertionError):
                run.key(name, None, -1, d.SEEDS[0])
        self.assertNotEqual(run.key("bridge", 5, 1, d.SEEDS[0]), run.key("bridge", 5, -1, d.SEEDS[0]))
        with self.assertRaises(AssertionError):
            run.key("natural", 1, 1, d.SEEDS[0])
        with self.assertRaises(AssertionError):
            run.key("bridge", 0, 1, d.SEEDS[0])
        self.assertIsNone(run.forecast("qwen3", "bridge", 7))
        with tempfile.TemporaryDirectory() as root, patch.object(b, "PUBLIC", Path(root)):
            with self.assertRaises(FileNotFoundError):
                run.forecast("qwen3", "bridge", 8)


if __name__ == "__main__":
    unittest.main()
