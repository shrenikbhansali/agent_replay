"""Tests for the extension to arbitrary monotone selection on old scores."""

from fractions import Fraction
from itertools import permutations, product
from unittest import TestCase
import numpy as np

import monotone as mo


class OrderTest(TestCase):
    def test_endpoints(self):
        # Assignment scores 1,2 on two positions are achieved by [11,10].
        v = [(0, 1), (1, 0)]
        p = np.array([[1, 1, 2], [2, 2, 1]])
        c = mo.transpose(v, [1, 1], p)
        lo, hi = mo.terms(c)
        assert lo[1, 0, 1] == hi[1, 0, 2] == 0
        assert hi[1, 0, 1] == lo[1, 0, 2] == 2
        # Checkerboard challenger changes by two decisions. Both bounds fail.
        x = np.column_stack([p[:, 0], [0, 2], [2, 0]])
        q, r = mo.terms(mo.atoms(x, 2)[1])
        assert q[1, 0, 1] < 0 and r[1, 0, 2] < 0
        with self.assertRaises(AssertionError):
            mo.transpose(v, [1, 1], x)

    def test_two_groups(self):
        rng = np.random.default_rng(903)
        side = (1, 0, 0, 1, 0)
        for _ in range(12):
            x = rng.integers(0, 8, (5, 8))
            y = rng.integers(0, 8, (5, 8))
            v = [u for u in permutations(range(5)) if tuple(side[i] for i in u) == side]
            p = np.array([(x >= y[list(u)]).sum(0) for u in v])
            mo.transpose(v, side, p)
            # A coordinatewise increasing function that is not a function of total count.
            s = np.array([(x >= y[list(u)])[:, 0] for u in v])
            z = s[:, [0, 3]].sum(1)
            y = s[:, [1, 2, 4]].sum(1)
            h = np.maximum(z**3, 2 * y)
            c = (len(v) * h - h.sum()) @ p
            assert np.max(np.abs(c)) == c[0]

    def test_chain(self):
        a = np.array([[0, 2, 1, 0], [2, 1, 2, 0], [2, 2, 3, 0]])
        m = 3
        obs = dict(mo.repeats(a, m))
        for j, v in enumerate(a.T):
            for k, p in [("win", v), ("miss", m - v)]:
                T = np.diag(m - p) * len(v) + np.repeat(p[:, None], len(v), 1)
                for r in mo.ROUND:
                    expected = np.linalg.matrix_power(T, r).sum(0)
                    assert np.array_equal(expected, obs[k + "_" + str(r)][:, j])
                end = obs[k + "_limit"][:, j]
                if min(p) == 0:
                    assert np.array_equal(end, 1 * (p == 0))
                else:
                    assert len(set((end * p).tolist())) == 1

    def test_weights(self):
        p = np.array(
            [
                [[0, 1], [2, 0], [1, 1]],
                [[2, 0], [1, 1], [0, 2]],
                [[1, 2], [0, 0], [1, 0]],
            ]
        )
        law = [dict(mo.repeats(x, 2)) for x in p]
        for k in law[0]:
            w = [a[k][:, 0] for a in law]
            h = p[:, :, 1] - p[:, :, 0]
            z = mo.convolve(list(zip(h, w)), 2)
            tot = tie = win = gap = 0
            for i, j, l in product(range(3), repeat=3):
                n = int(w[0][i] * w[1][j] * w[2][l])
                g = int(h[0, i] + h[1, j] + h[2, l])
                win += n * (g > 0)
                tie += n * (g == 0)
                tot += n
                gap += n * g
            assert z["runner"] == win / tot and z["tie"] == tie / tot
            assert z["runner_gap_pp"] == float(Fraction(100 * gap, 6 * tot))

    def test_absorbing(self):
        p = np.array([[5], [1], [2], [5]])
        w = dict(mo.repeats(p, 5))
        assert w["miss_limit"].ravel().tolist() == [1, 0, 0, 1]
        a = w["win_limit"].ravel()
        assert all(a[0] * 5 == q * x for q, x in zip(a, p.ravel()))

    def test_literal_tree(self):
        import check_monotone as alt

        for counts in ((5, 0, 1), (1, 4, 3), (0, 4, 5)):
            u = np.array(counts)
            for events in (u, 5 - u):
                uniform, fixed = alt.transitions(events, True)
                for law, starts in [(uniform, [0, 1, 2]), (fixed, [0])]:
                    files = starts
                    for t in (1, 2, 3):
                        files = [
                            new if query < events[old] else old
                            for old in files
                            for query in range(5)
                            for new in range(len(u))
                        ]
                        y = np.array([files.count(i) for i in range(3)])
                        v, den = law[t]
                        assert den == sum(y)
                        np.testing.assert_array_equal(v, y)
                    if events[0] == 0:
                        assert fixed["limit"][0].tolist() == [1, 0, 0]
