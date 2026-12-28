"""A hand-checkable panel with restricted and unrestricted switch sets."""

import unittest
import numpy as np

import anchored


def data(flip=True):
    a, b = [], []
    for j in range(3):
        for _ in range(2):
            p = np.array([[0, 0, 0], [0, 0, 0]])
            p[1, j] = 2
            a.append((p, 0, np.array([0, 2])))
            q = np.array([[1, 1], [1, 1]])
            if flip and j == 2:
                q[1] = [0, 2]
            b.append((q, 0, np.array([0, 2])))
    return a, b


class Construct(unittest.TestCase):
    def test_all(self):
        rows, refs = data(False)
        b = anchored.aligned(rows, refs)
        for scope in ("free", "aggregate", "local"):
            proof, cache = anchored.report(b, scope)
            checked = anchored.verify(rows, refs, b["den"], proof, cache)
            self.assertEqual(checked["enumerated"], 6)
            self.assertEqual(checked["disjoint"], 6)
            bad = {k: v.copy() for k, v in cache.items()}
            bad["high"][2] = 0
            with self.assertRaises(AssertionError):
                anchored.verify(rows, refs, b["den"], proof, bad)

    def test_free_only(self):
        rows, refs = data()
        b = anchored.aligned(rows, refs)
        free, c = anchored.report(b, "free")
        self.assertEqual(free["orders"], 6)
        for scope in ("aggregate", "local"):
            proof, cache = anchored.report(b, scope)
            self.assertFalse(cache)
            self.assertNotIn("orders", proof)
            copied = dict(free, scope=scope)
            with self.assertRaises(AssertionError):
                anchored.verify(rows, refs, b["den"], copied, c)

    def test_unaligned(self):
        a, b = data()
        matrix, i, z = b[0]
        b[0] = (matrix, 1, z)
        with self.assertRaises(AssertionError):
            anchored.aligned(a, b)


if __name__ == "__main__":
    unittest.main()
