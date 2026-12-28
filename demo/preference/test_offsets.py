"""An independent scalar implementation on tiny lists, no checkpoints or downloads."""

import unittest

import numpy as np

import offsets as o
import offset_score as score


def simple(pairs, size, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    h = {name: np.zeros((2, size), dtype=np.int64) for name in o.CASES}

    def count(name, side, ids):
        for token in ids:
            if token < size:
                h[name][side, token] += 1

    for a, b, swap in pairs:
        m = min(len(a), len(b))
        different = [i for i in range(m) if a[i] != b[i]]
        first = different[0] if different else m
        for j, c in enumerate([a, b]):
            count("all", j, c)
            count("suffix", j, c[first:])
        if different:
            random = [int(rng.integers(len(different))) for _ in range(8)]
            for j, c in enumerate([a, b]):
                count("first", j, [c[first]])
                count("second", j, [c[different[min(1, len(different) - 1)]]])
                count("last", j, [c[different[-1]]])
                count("eligible", j, c[first:])
                count("residual", j, c[first + 1 :])
                count("null", j ^ int(swap), [c[first]])
                for t, index in enumerate(random):
                    count(o.DRAWS[t], j, [c[different[index]]])
    return h


class Positions(unittest.TestCase):
    def compare(self, pairs, vocab, seed=1):
        h = simple(pairs, vocab, o.SEED + seed)
        for size in (1, 2, 13, len(pairs)):
            w = o.Aligned(vocab, seed)
            for i in range(0, len(pairs), size):
                rows = pairs[i : i + size]
                x = [
                    np.array([t for r in rows for t in r[s]], dtype=int) for s in (0, 1)
                ]
                n = [np.array([len(r[s]) for r in rows]) for s in (0, 1)]
                w.update(x, n, np.array([r[2] for r in rows]))
            counts = w.finish()
            for k in h:
                np.testing.assert_array_equal(counts[k], h[k], err_msg=k)

    def test_edges(self):
        self.compare(
            [
                ([], [], 0),
                ([1], [1], 1),
                ([1], [], 0),
                ([], [1], 0),
                ([1, 0], [1], 0),
                ([2], [3, 2, 0], 0),
                ([2, 9, 0], [0, 1, 2], 1),
                ([0, 2, 3, 6], [0, 1, 3, 2], 1),
            ],
            4,
        )

    def test_longer(self):
        rng = np.random.default_rng(146632)

        def row():
            return list(rng.integers(6, size=rng.integers(80)))

        self.compare([(row(), row(), i % 2) for i in range(91)], 5)

    def test_retrieval(self):
        matrix = np.array([[4.0, 1.0], [2.0, 1.0]])
        q = score.row_quality(matrix)
        self.assertEqual(q["top"], 1)
        self.assertEqual(q["mrr"], 0.75)
        self.assertAlmostEqual(q["margin"], (3 / 5 - 1 / 3) / 2)
        self.assertEqual(score.row_quality(np.ones((3, 3)))["top"], 0)

    def test_restricted(self):
        rng = np.random.default_rng(146633)
        x = rng.integers(0, 100, size=(2, 80))
        h = dict.fromkeys(o.CASES, x)
        f = score.features(h, 3)
        for k, mode in enumerate(("all", "tail")):
            expected = o.expand.ro.predictor([x], mode)["w"]
            np.testing.assert_allclose(f[k * len(o.CASES)], expected)
            self.assertEqual(sum(f[k * len(o.CASES), :3]), 0)


if __name__ == "__main__":
    unittest.main()
