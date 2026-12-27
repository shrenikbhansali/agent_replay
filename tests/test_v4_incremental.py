"""Independent count checks for sequential comparison with replacement costs."""

import itertools
import unittest
import numpy as np

from v4.incremental import Group, Plan, Race, allocation, query, FRACTIONS


def distinct(x):
    return sorted(set(itertools.permutations(x)))


def exact(plan, outcomes):
    true = np.sign(plan.offset + sum(g.weight * sum(x) for g, x in zip(plan.groups, outcomes)))
    orders = list(itertools.product(*[distinct(z) for z in outcomes]))
    race = Race(plan, len(orders))
    race.update([np.array(x) for x in zip(*orders)])
    return float(np.mean(race.answer != true)), race, orders


def reference(plan, stream):
    """Scalar test constructed from the support before the next draw."""
    funds = np.ones((2, len(FRACTIONS)))
    prefix = plan.offset
    for k in range(plan.steps + 1):
        count = [max(g.size - k, 0) for g in plan.groups]
        lo = prefix + sum(g.weight * n * g.low for n, g in zip(count, plan.groups))
        hi = prefix + sum(g.weight * n * g.high for n, g in zip(count, plan.groups))
        if lo > 0 or hi < 0 or lo == hi:
            return k, np.sign(lo)
        a, b = funds.mean(1) > 2 / plan.alpha * (1 + 1e-7)
        if a or b:
            return k, int(a) - int(b)
        est = prefix
        for c, g, s in zip(count, plan.groups, stream):
            if c:
                est += g.weight * c * s[k]
                prefix += g.weight * s[k]
        for i, f in enumerate(FRACTIONS):
            funds[0, i] *= 1 + f * est / max(1, -lo)
            funds[1, i] *= 1 - f * est / max(1, hi)
    raise AssertionError("failed to resolve")


class IncrementalTests(unittest.TestCase):
    def test_uniform_orders_and_contrast(self):
        # Bigger alpha exercises incorrect early crossings in small populations.
        for alpha in (0.05, 0.45):
            for balance in range(-2, 3):
                for w in range(8):
                    y = [1] * w + [-1] * (7 - w) + [0, 0]
                    plan = Plan(balance, (Group(9, 1, -1, 1),), alpha)
                    risk, _, _ = exact(plan, [y])
                    self.assertLessEqual(risk, alpha)
            for x, y in itertools.product(range(5), range(7)):
                u = [1] * x + [0] * (4 - x)
                v = [-1] * y + [0] * (6 - y)
                for off in (-2, 0, 2):
                    p = Plan(off, (Group(4, 3, 0, 1), Group(6, 2, -1, 0)), alpha)
                    risk, _, _ = exact(p, [u, v])
                    self.assertLessEqual(risk, alpha)

    def test_weighted_estimator(self):
        a = [0, 1, 1, 1]
        b = [1, 0, 1, 0, 0, 1]
        p = allocation(a, b)
        self.assertEqual([g.weight for g in p.groups], [3, 2])
        x, y = [0, 0, 1, 0], [-1, -1, 0, 0, -1, 0]
        val = p.offset + 3 * sum(x) + 2 * sum(y)
        self.assertAlmostEqual(val / 12, np.mean(x) - np.mean(a) + np.mean(y) + np.mean(b))
        for seen in range(len(y)):
            past = p.offset + 3 * sum(x[:seen]) + 2 * sum(y[:seen])
            tally = [
                past + 3 * max(0, len(x) - seen) * r + 2 * (len(y) - seen) * s
                for r in x[seen:] or [0]
                for s in y[seen:]
            ]
            self.assertAlmostEqual(val, np.mean(tally))

    def test_batched_stopping(self):
        p = Plan(5, (Group(130, 1, -1, 1), Group(35, 3, 0, 1)))
        rng = np.random.default_rng(77)
        stream = [rng.integers(-1, 2, (40, 130)), rng.integers(0, 2, (40, 35))]
        batched = Race(p, 40)
        batched.update(stream)
        blocks = Race(p, 40)
        for j in range(0, 130, 9):
            blocks.update([x[:, j : j + 9] for x in stream])
        np.testing.assert_equal(batched.answer, blocks.answer)
        np.testing.assert_equal(batched.stop, blocks.stop)
        for i, z in enumerate(zip(*stream)):
            k, sign = reference(p, z)
            self.assertEqual(k, batched.stop[i])
            self.assertEqual(sign, batched.answer[i])

    def test_single_rounds_and_alignment(self):
        p = allocation([1, 0] * 50, [0, 1] * 50, aligned=True, subtract=True)
        self.assertEqual((p.groups[0].low, p.groups[0].high), (-2, 2))
        calls = set()

        def ask(g, i):
            self.assertEqual(g, 0)
            self.assertNotIn(i, calls)
            calls.add(i)
            return 1

        o = query(p, ask)
        self.assertEqual(o["sign"], 1)
        self.assertEqual(o["number"], [len(calls)])
        self.assertLess(len(calls), 50)
        q = Plan(-2, (Group(0, 4, -1, 1),))
        self.assertEqual(query(q, ask)["sign"], -1)
        self.assertEqual(query(Plan(0, ()), ask)["sign"], 0)

    def test_group_cost_and_forced_census(self):
        from v4.report_incremental import services, trial

        a, b = np.zeros(8, int), np.zeros(13, int)
        c, d = np.ones(8, int), np.ones(13, int)
        p = services((a, b), (c, d), (c, d), False, 1)
        cost = trial(p, "tie", draws=5)
        data = cost["methods"]
        self.assertEqual(cost["contrast"], 0)
        self.assertEqual(data["sample"]["solver"]["mean"], 21)
        self.assertEqual(data["full"]["solver"]["mean"], 21)
        self.assertEqual(data["sample"]["reader_screened"]["mean"], 0)
        self.assertEqual(data["full"]["reader_direct"]["mean"], 0)
        self.assertEqual(data["full"]["error"], 0)
        self.assertEqual(data["sample"]["census"], 1)

    def test_live_calls_match_replays(self):
        from v4.report_incremental import services, simulate

        a = np.tile(np.array([1, 0, 0]), 67)
        b = np.zeros_like(a)
        c = np.ones_like(a)
        new_a = c
        new_b = 1 - np.tile(np.array([1, 1, 0]), 67)
        z = np.where(new_a == new_b, 1, np.nan)
        p = services((a, b), (new_a, new_b), (z, z), True, 1)
        rng = np.random.default_rng(2527)
        index = rng.permutation(len(a))
        rows = []

        def ask(group, row):
            self.assertEqual(group, 0)
            rows.append(row)
            return int(new_a[row] - new_b[row])

        o = query(p.plan, ask, np.random.default_rng(2527))
        replay = simulate(p, [index[None]], "sample")
        self.assertEqual(o["steps"], replay["solver"]["mean"])
        self.assertEqual(o["sign"], 1)
        self.assertEqual(rows, index[: len(rows)].tolist())
        self.assertEqual(int(np.isnan(z[rows]).sum()) * 2, replay["reader_screened"]["mean"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            Group(-2, 1, 0, 1)
        with self.assertRaises(ValueError):
            allocation([2], [1])
        with self.assertRaises(ValueError):
            allocation([1, 0, 1], [0, 1], aligned=True)
        with self.assertRaises(ValueError):
            query(Plan(0, (Group(2, 2, -1, 1),)), lambda j, i: 2)
        with self.assertRaises(ValueError):
            query(Plan(0, (Group(2, 2, -1, 1),)), lambda j, i: 0.5)
        with self.assertRaises(ValueError):
            Race(Plan(0, (Group(1, 1, -1, 1), Group(2, 1, 0, 1)))).update(
                [np.array([[0]]), np.array([[]])]
            )


if __name__ == "__main__":
    unittest.main()
