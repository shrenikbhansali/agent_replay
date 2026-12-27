import unittest
import numpy as np

from v4.report_weight import decode, aggregate, contrasts
from v4.weight_design import WEIGHTS, signs, batches, branch
from v4.weight_geometry import gram, decode as geometry


class TransferTests(unittest.TestCase):
    def test_signs_are_right_isometric(self):
        rng = np.random.default_rng(61)
        a = rng.random((2, 4, 7))
        b = rng.random((2, 8, 4))
        v = signs("layer.0", 7)
        self.assertTrue(np.array_equal(v, signs("layer.0", 7)))
        self.assertTrue(np.allclose(gram(a * v, b), gram(a, b)))

    def test_low_rank_basis(self):
        rng = np.random.default_rng(62)
        a = rng.normal(size=(12, 3, 5))
        b = rng.normal(size=(12, 6, 3))
        q = np.stack([np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(12)])
        original = (b @ a).reshape(12, -1)
        product = original @ original.T
        self.assertTrue(np.allclose(gram(a, b), product))
        self.assertTrue(np.allclose(gram(q @ a, b @ q.transpose(0, 2, 1)), product))
        out = geometry(product)
        expected = (original[::2] - original[1::2]) / 2
        self.assertTrue(np.allclose(np.linalg.norm(expected, axis=1), out["contrast"]["norm"]))

    def test_branch(self):
        self.assertEqual(branch([[1, 2, 3, 4], [1, 2, 8, 7, 6]]), ([1, 2], (3, 8), 1))
        self.assertIsNone(branch([[1, 2, 3], [1, 2, 3]]))
        self.assertIsNone(branch([[1, 2], [1, 2, 3]]))

    def test_padding(self):
        rows = [{"lengths": [8192, 2]}, {"lengths": [7219, 6610]}]
        chunks = list(batches(rows))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(sorted(x for g in chunks for x in g), [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_identity_order(self):
        tokens = np.array([[1, 2], [1, 2], [1, 2]])
        labels = np.array([[1, 0], [0, 1], [0, 0]])
        x = ([3, 0, 3.1, 3], 1)
        y = ([0, 3, 3.1, 3], 2)
        z = ([1, 1, 3.3, 3], 8)
        out = decode([[x, x], [x, y], [z, z]], tokens, labels)
        self.assertTrue(np.allclose(out["share"], [0.5, 1 / (1 + np.exp(-3)), 0.5]))
        self.assertTrue(np.array_equal(out["third"], [0, 0, 1]))
        self.assertTrue(np.array_equal(out["greedy_front"][:2], [1, 1]))
        self.assertTrue(np.array_equal(out["greedy_back"][:2], [1, 0]))
        self.assertTrue(np.array_equal(out["logit"], [0, 3, 0]))
        with self.assertRaises(AssertionError):
            decode([[y, y], [x, x], [z, ([1, 3, 3.3, 3], 1)]], tokens, labels)

    def test_paired_stat(self):
        series = []
        for i in (1, 2, 3):
            y = {
                a: dict(
                    share=i / 4 + np.asarray([0.02, 0.05, 0.01, 0.07]) + float(a == "cross_plus") * 0.1,
                    logit=np.full(4, i),
                )
                for a in WEIGHTS
            }
            series.append(contrasts(y))
        result = aggregate(series, [0, 0, 1, 2], np.array([1, 1, 1, 0], bool), False, 1000)
        self.assertTrue(result["omitted"] > 0)
        vals = result["stats"]["cross_vs_scramble"]["share"]
        self.assertTrue(np.allclose(vals["per_seed"], 10))
        self.assertTrue(np.allclose(vals["ci9875"], 10))
        self.assertEqual(result["stats"]["trained"]["logit"]["point"], 0)
