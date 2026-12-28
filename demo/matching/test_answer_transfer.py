"""Enumerate heterogeneous finite file designs without polynomial products."""

import unittest
from fractions import Fraction as Q
from itertools import product
from math import prod

import numpy as np
import answer_transfer as transfer
from binary_law import interval


def portions(bits):
    n = len(bits)
    weights = []
    for bit in bits:
        above = sum(x > bit for x in bits)
        equal = sum(x == bit for x in bits)
        high = min(Q(equal, n), max(Q(0), Q(2, 3) - Q(above, n))) / equal
        low = Q(1, n) - high
        weights.append([Q(1, n), high * Q(3, 2), low * 3])
    return weights


def brute(s, t, b):
    local = [portions(row[:, b].tolist()) for row in s]
    means = [Q(0), Q(0), Q(0)]
    for f in product(*(range(len(r)) for r in t)):
        score = sum(r[i].astype(np.int64) for r, i in zip(t, f, strict=True))
        if score[b] <= max(np.delete(score, b)):
            continue
        for k in range(3):
            means[k] += prod(row[i][k] for row, i in zip(local, f, strict=True))
    return dict(
        independent=means[0],
        high=means[1],
        low=means[2],
        coin=(2 * means[1] + means[2]) / 3,
    )


class Transfer(unittest.TestCase):
    def test_full(self):
        rng = np.random.default_rng(100001)
        for size in (2, 4, 6):

            def sample():
                return [
                    rng.integers(0, 2, size=(n, size), dtype=np.uint8)
                    for n in (2, 4, 6)
                ]

            for _ in range(12):
                before, after = sample(), sample()
                for source, target in (
                    (before, after),
                    (before, before),
                    (after, before),
                ):
                    got = transfer.evaluate(source, target, 0, 1)["tests"]["1"]
                    for k, v in brute(source, target, 1).items():
                        a, b = got[k]
                        assert a <= v * 10**15 <= b
                        if size == 2:
                            assert [a, b] == interval(v)

    def test_masks(self):
        def data():
            return dict(
                sizes=np.full(5, 6, int),
                start=np.arange(0, 30, 6),
                flag=np.array([False, False, True, False, False]),
                fixed=np.tile(np.arange(6) < 2, 5),
                gap=np.ones((30, 3)),
                allowed=np.ones((30, 3), bool),
                hit=np.zeros((30, 3), bool),
                tie=np.zeros((30, 3), bool),
            )

        a, b = data(), data()
        a["hit"][0:18, 1] = True
        a["hit"][6:18, 2] = True
        a["hit"][18:24, 0] = True
        a["tie"][4, 1] = True
        b["tie"][10, 2] = True
        for support in ("whole", "fixed"):
            r = transfer.run(a, b, "clean", support)
            assert r["forward"]["summary"]["n"] == 2
            assert r["forward"]["frozen"]["leader"] == 1
            assert r["forward"]["frozen"]["runner"] == 2
            assert r["forward"]["selected"]["order"][0] == 0
            assert r["reverse"]["frozen"]["leader"] == 0
        b["fixed"][0] = False
        with self.assertRaises(AssertionError):
            transfer.run(a, b, "all", "whole")

    def test_opposites(self):
        source = [np.array([[0, 1], [1, 0]])] * 45
        change = [1 - row for row in source]
        a = transfer.evaluate(source, source, 0, 1)
        b = transfer.evaluate(source, change, 0, 1)
        assert a["asymptotic_heads"] == "one"
        assert b["asymptotic_heads"] == "zero"
        assert a["asymptotic_tails"] == "zero"
        assert b["asymptotic_tails"] == "one"
        assert b["identity"]["terms"]["0"]["negative"] == 45


if __name__ == "__main__":
    unittest.main()
