from itertools import product, permutations
import unittest

import numpy as np

import bounds as bd
import match
import ppe
import run
import verify


def tiny():
    # Two correct and three wrong alternatives on the left and two on the right.
    c = [[0, 1, 2, 0, 1], [0, 0, 0, 2, 2], [1, 2, 1, 2, 0]]
    w = [[3, 4, 5, 3, 4], [3, 3, 4, 3, 4], [5, 5, 4, 4, 3]]
    left = np.array([[1, 1, 1, 0, 0], [1, 0, 1, 0, 1], [1, 0, 0, 1, 1]], bool)
    y = np.array([[True] * 3 + [False] * 3] * 3)
    pairs = np.stack([np.where(left, c, w), np.where(left, w, c)], axis=2)
    x = np.array(
        [[[5, 5, 0], [1, 3, 0], [4, 1, 0], [2, 1, 0], [0, 4, 0], [3, 2, 0]]] * 3
    )
    return y, pairs, x


class Feasible(unittest.TestCase):
    def test_lists(self):
        for c, w, ll in [
            ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [1] * 5),
            ([1] * 5, [2] * 5, [1, 1, 1, 0, 0]),
            ([0, 0, 1, 1, 1], [3, 4, 5, 5, 3], [0, 1, 1, 1, 0]),
            ([0, 0, 1, 1, 2], [3, 4, 5, 3, 4], [1, 1, 0, 1, 0]),
        ]:
            m, f = match.legal(c, w, ll)
            anyside = sorted(
                {v for v in permutations(w) if sorted(zip(v, ll)) == sorted(zip(w, ll))}
            )
            dup = lambda v: sorted(
                [list(zip(c, v)).count((a, b)) for a, b in zip(c, v)]
            )
            self.assertEqual(f, anyside)
            self.assertEqual(m, [x for x in anyside if dup(x) == dup(w)])

    def test_free(self):
        y, p, x = tiny()
        d = match.support(y, p)
        u = match.alternatives(x, x[..., 0], d, True)
        self.assertTrue(np.array_equal(np.diff(d["left"].sum(1)), [0, 0]))
        np.testing.assert_allclose(u["mean"], match.occurrence_mean(x, d))

    def test_official_strict_left(self):
        y, p, x = tiny()
        D = match.support(y, p)
        A = match.alternatives(x, x[..., 0], D)
        self.assertTrue(np.all(A["count"][:, 2] == 2))
        self.assertTrue(np.all(A["half"][:, 2] == 5))
        b = bd.contrast(A, 2, 2, flip_costs=True)
        self.assertEqual(bd.joint([b])["tie"], 1.0)
        self.assertIsNone(bd.joint([b])["flip_slots"])
        for i in range(3):
            self.assertTrue(
                np.array_equal(
                    ppe.choices(y, p, x[..., i])[0].sum(1), A["released"][:, i]
                )
            )
        for op in (np.minimum, np.maximum):
            run.take_best(
                dict(x=dict(original=p, scores=x, y=y), d=D, stats=A), 0, 1, op
            )

    def test_reverses_without_tie(self):
        y, p, x = tiny()
        x = np.array([[[4, 4], [2, 2], [7, 7], [3, 1], [1, 3], [0, 0]]])
        a = match.alternatives(x, x[..., 0], match.support(y[:1], p[:1]))
        c = a["count"][:, 0] - a["count"][:, 1]
        self.assertLess(c.min(), 0)
        self.assertGreater(c.max(), 0)

    def test_auc_and_top(self):
        rng = np.random.default_rng(57)
        x = rng.integers(-4, 5, size=(25, 32, 4))
        y = rng.integers(0, 2, size=(25, 32)).astype(bool)
        truth = np.stack(
            [
                ((np.sign(q[z, None, :] - q[~z][None, :, :]) + 1) / 2).mean((0, 1))
                for q, z in zip(x, y)
            ]
        )
        top = [[r[m == m.max()].mean() for m in u.T] for r, u in zip(y, x)]
        np.testing.assert_allclose(match.auc(y, x), truth)
        np.testing.assert_allclose(match.utility(y, x), top)


class Bounds(unittest.TestCase):
    def test_bruteforce(self):
        y, p, x = tiny()
        a = match.alternatives(x, x[..., 0], match.support(y, p))
        d = a["count"][:, 0] - a["count"][:, 1]
        h = bd.law(d, a["rows"], a["n"])
        groups = [np.flatnonzero(a["rows"] == r) for r in range(3)]
        combinations = np.array(list(product(*groups)))
        truth = d[combinations].sum(1)
        np.testing.assert_allclose(h.prob, [np.mean(truth == v) for v in h.support()])
        check = verify.integer_counts(d, a["rows"], a["n"])
        u = bd.win_tie_loss([(507, h), (512, h)])
        z = verify.exact(check, check, 507, 512)
        np.testing.assert_allclose(u, [z[k] for k in ("win", "tie", "loss")])

        def exhaustive(x):
            return [np.mean(np.sign(x) == i) for i in [1, 0, -1]]

        np.testing.assert_allclose(
            u, exhaustive(507 * truth[:, None] + 512 * truth[None, :])
        )
        np.testing.assert_allclose(bd.win_tie_loss([(1, h)]), exhaustive(truth))

    def test_equal_tasks(self):
        w, n = bd.weights([512, 507, 512, 512, 512])
        self.assertTrue(np.array_equal(w, [507, 512, 507, 507, 507]))
        self.assertEqual(n, 512 * 507 * 5)

    def test_minimum_cost(self):
        rng = np.random.default_rng(118)
        for _ in range(20):
            f = rng.integers(-4, 5, (4, 6))
            f[:, 0] = 0
            f[:, 1] = -40
            poss = np.array(list(product([0, 2, 3, 4, 5], repeat=4)))
            gain = np.array([f[np.arange(len(f)), ix].sum() for ix in poss])
            for gap in range(15):
                best = poss[gain > gap]
                expected = None if not len(best) else int(best.sum(1).min())
                self.assertEqual(bd.min_cost(gap, f, len(f) * 5), expected)
                count = None if not len(best) else int((best > 0).sum(1).min())
                self.assertEqual(bd.need_to_flip(gap, f.max(1)), count)

    def test_no_cancellation(self):
        a = bd.PMF(-1, np.array([1.0e-142, 0.0, 1.0]))
        w, t, l = bd.win_tie_loss([(3, a)])
        self.assertEqual(l, 1.0e-142)
        self.assertEqual((w, t), (1.0, 0.0))


class Transfer(unittest.TestCase):
    def test_common_and_model_exclusion(self):
        import transfer as t

        rng = np.random.default_rng(4721)
        counts = np.array([3, 5, 1, 6, 4])
        x = rng.integers(0, 6, (counts.sum(), 14))
        s = dict(
            n=counts,
            rows=np.repeat(np.arange(len(counts)), counts),
            starts=counts.cumsum() - counts,
        )
        base = t.common_index(s, x)
        tmp = x.copy()
        tmp[:, t.TEST] = -100
        assert np.array_equal(t.common_index(s, tmp), base)
        coef = np.ones((14, 78))
        coef[t.I, np.arange(78)] = coef[t.J, np.arange(78)] = coef[-1, :] = 0
        a, b = t.decisions(s, x, coef)
        for h, (i, j) in enumerate(zip(t.I, t.J)):
            q = np.delete(x[:, :-1], [i, j], axis=1).sum(1)
            for lo, hi, n, u in zip(a[:, h], b[:, h], counts, s["starts"]):
                self.assertEqual(lo, u + np.argmin(q[u : u + n]))
                self.assertEqual(hi, u + np.argmax(q[u : u + n]))

    def test_positive_transfer_and_swapping(self):
        import transfer as t

        z = np.zeros((4, 14))
        z[:, 2] = [-1, 1, 2, -2]
        z[:, 0] = z[:, 2]
        g = z.T @ z / len(z)
        b = t.fit(g, g, 0, 1)
        assert b[2] > 0 and b[0] == b[1] == 0
        np.testing.assert_allclose(b, -t.fit(g, g, 1, 0))
        direct = t.direct_fit([dict(z=z, weight=np.ones(4) / 4)], 0, 1)
        np.testing.assert_allclose(b[2:], direct)


if __name__ == "__main__":
    unittest.main()
