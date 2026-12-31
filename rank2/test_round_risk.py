"""Small synthetic tests for round_risk. No empirical readers."""
import json
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from rank2 import round_risk as risk


def data(seed, prefix):
    rng = np.random.default_rng(seed)
    groups = np.array([prefix + k for k in "abccbaaa"])
    _, i, n = np.unique(groups, return_inverse=True, return_counts=True)
    grades = rng.integers(0, 4, (8, 18)) / 3.
    scores = rng.integers(0, 3, (8, 18, 3))
    return SimpleNamespace(name="toy", task="test", y=grades, scores=scores,
                           w=1./(3*n[i]), groups=groups, systems=list(range(18)),
                           judges=["J1", "J2", "J3"])


def brute(t, seq):
    g = risk.MENUS
    x = t.scores[:, seq]
    actions = np.stack([g[np.arange(len(g)), x[:, :, j][:, g].argmax(2)]
                        for j in range(3)], axis=-1)
    z = t.y[np.arange(len(t.y))[:, None, None], seq[actions]]
    return seq[actions], z


def promoted(a, b, seq):
    candidates = risk.randomized(np.random.default_rng(77), (100,))
    _, rows = brute(a, seq)
    chosen, assessment = brute(b, seq)
    hist = np.einsum("i,imj->mj", a.w, rows)
    test = np.einsum("i,imj->mj", b.w, assessment)
    select = risk.choose(hist[candidates].mean(1))
    j = next((i for i in range(1, len(select)) if select[i] != select[0]), 1)
    names = ("first", "second")
    schedules = {names[0]: candidates[0].tolist(), names[1]: candidates[j].tolist()}
    historical = {k: hist[ids].mean(0).tolist() for k, ids in schedules.items()}
    winner = {k: int(risk.choose(np.array(v))) for k, v in historical.items()}
    uniform = int(risk.choose(hist.mean(0)))
    history = dict(select=winner, match=dict(names=list(names), judges=list(winner.values())),
                   field=dict(P=0), sequence=seq.tolist(), schedule=schedules,
                   history=historical, uniform=uniform)
    actions = {k: risk.token(chosen[:, ids].transpose(2, 0, 1)) for k, ids in schedules.items()}
    details = {arm: dict(payoffs=(100*test[ids].mean(0)).tolist())
               for arm, ids in zip(("a", "b"), schedules.values())}
    return dict(history=history, actions=actions, details=details,
                statistics=dict(uniform_U=dict(estimate=100*test[:, uniform].mean())))


class Risk(unittest.TestCase):
    def setUp(self):
        self.a, self.b = data(45, "a"), data(81, "b")
        self.seq = np.random.default_rng(17).permutation(18)[:16]

    def test_exact_quartets_and_switches(self):
        t, seq = self.a, self.seq
        y = t.y[:, seq]
        order = risk.ranks(t.scores[:, seq])
        actions, grades = brute(t, seq)
        np.testing.assert_allclose(risk.integrate(y, order), grades.mean(1), atol=1.e-13)
        np.testing.assert_equal(risk.item_menus(y, order), grades)
        for u in range(3):
            z = risk.uniform_switches(y, order, u)
            for j in range(3):
                ref = risk.switch_columns(actions[:, :, u] != actions[:, :, j],
                                          grades[:, :, u] - grades[:, :, j])
                for k in ref:
                    np.testing.assert_allclose(z[k][:, j], ref[k], atol=1.e-14)

    def test_two_randomization_units(self):
        d, t, seq = 25, self.a, self.seq
        y = t.y[:, seq]
        order = risk.ranks(t.scores[:, seq])
        one = risk.randomized(np.random.default_rng(10), (d,))
        many = risk.randomized(np.random.default_rng(19), (len(y), d))
        self.assertTrue(all(risk.rounds.validate(risk.MENUS[ids].reshape(5, 4, 4)) for ids in one))
        self.assertFalse(np.array_equal(many[1], many[2]))
        fixed, separate, _ = risk.schedule_values(y, order, t.w, one, 19, batch=3)
        _, rows = brute(t, seq)
        direct = sum(w * row[one].mean(1) for w, row in zip(t.w, rows))
        fresh = sum(w * row[idx].mean(1) for w, row, idx in zip(t.w, rows, many))
        np.testing.assert_allclose(fixed, direct)
        np.testing.assert_allclose(separate, fresh)

    def test_linked_primary_and_extra(self):
        rng = np.random.default_rng(11)
        a, b = self.a, self.b
        b.groups = a.groups.copy()
        b.groups[b.groups == "ab"] = "xy"
        g = {k: risk.group_data(t, t.y) for k, t in [("first", a), ("next", b)]}
        primary = np.array(["00", "aa", "ab", "ac"])
        samples = risk.linked(g, primary, 11, 59, chunk=13)
        weights = np.column_stack([rng.exponential(size=(59, 4)), rng.exponential(size=(59, 1))])
        for name, t, idx in [("first", a, [1, 2, 3]), ("next", b, [1, 3, 4])]:
            w = weights[:, idx]
            np.testing.assert_allclose(samples[name][0], t.w @ t.y)
            np.testing.assert_allclose(samples[name][1:], (w/w.sum(1)[:, None]) @ g[name].values)

    def test_hindsight_envelope(self):
        rng = np.random.default_rng(7)
        gaps = {k: rng.normal(size=(76, j)) for k, j in [("x", 3), ("y", 4)]}
        weights = {"x": .25, "y": .75}
        selection = {"x": [0, 1], "y": [1, 2]}
        net = sum(weights[k] * gaps[k][0, selection[k]].sum() for k in weights)
        out = risk.hindsight(gaps, selection, weights, net)
        combos = np.stack([.25 * gaps["x"][:, i] + .75 * gaps["y"][:, j]
                           for i, j in product(range(3), range(4))], axis=1)
        self.assertAlmostEqual(out["matched_minus_best_single"], min(combos[0]))
        maximum = abs(combos[1:] - combos[0]).max(1)
        self.assertAlmostEqual(out["simultaneous_radius"], np.quantile(maximum, .95, method="higher"))

    def test_displacement_repeated_grades(self):
        y = np.array([[0., .5, .5, 1.]])
        a = np.repeat([[1]], 20, axis=1)
        b = np.array([[2]*13 + [3]*7])
        out = risk.displacement(y, a, b)
        self.assertAlmostEqual(out["system"][0], 1.)
        self.assertAlmostEqual(out["grade"][0], 7/20)

    def test_zero_and_tied_cases(self):
        a, b, seq = self.a, self.b, self.seq
        a.scores.fill(1)
        b.scores.fill(1)
        a.y, b.y = a.y > .5, b.y > .5
        rec = promoted(a, b, seq)
        items = risk.integrate(a.y[:, seq], risk.ranks(a.scores[:, seq]))
        uniform = np.broadcast_to(a.w @ items, (17, 3))
        z = risk.panel(a, b, rec, uniform, risk.randomized(np.random.default_rng(9), (16,)), 12)
        boot = risk.linked({"x": z.groups}, z.groups.groups, 3, 19)
        result = risk.summarize({"x": z}, boot, {"x": 1.})
        zero = {"estimate": 0., "ci": [0., 0.]}
        stats = {k: zero for k in ("loss_a", "loss_b", "match-crossed", "match-P",
                                    "match-prior", "match-uniform")}
        stats["matched"] = result["matched"]["equal"]["levels"]["H"]
        risk.verify_summary(result, stats)
        self.assertEqual(result["hindsight"]["matched_minus_best_single"], 0.)
        self.assertIsNone(result["risk"]["per_item"]["conditional_cost_if_changed"])
        self.assertIsNone(result["matched"]["a"]["matched-crossed"]["mean_loss_if_worse"])

    def test_pipeline(self):
        a, b, seq = self.a, self.b, self.seq
        record = promoted(a, b, seq)
        _, g = brute(a, seq)
        grouped = risk.group_data(a, g.mean(1))
        prompt = risk.linked({"toy": grouped}, grouped.groups, 123, 64)["toy"]
        reusable = risk.randomized(np.random.default_rng(45), (64,))
        z = risk.panel(a, b, record, prompt, reusable, 88)
        replicates = risk.linked({"toy": z.groups}, z.groups.groups, 456, 128)
        result = risk.summarize({"toy": z}, replicates, {"toy": 2.})
        json.dumps(result, allow_nan=False)
        rx = result["risk"]
        self.assertEqual(rx["uniform"]["draws"]["changed"]["mean"], 0.)
        self.assertAlmostEqual(rx["uniform"]["exact_minus_perturbed"]["system_change"]["estimate"], 0.)
        exactly = result["metadata"]["choice"]["exact"]
        utility = np.array(result["metadata"]["choice"]["assessment_utility"])
        for method in risk.METHODS:
            counts = result["metadata"]["choice"]["frequencies"][method]
            self.assertAlmostEqual(rx[method]["draws"]["assessment_cost"]["mean"],
                                   utility[exactly] - utility @ counts)
        matched = result["matched"]
        raw = np.mean([record["details"][arm]["payoffs"] for arm in ("a", "b")], axis=0)
        self.assertAlmostEqual(result["hindsight"]["matched_minus_best_single"],
                               matched["equal"]["levels"]["matched"]["estimate"] - max(raw))
        self.assertAlmostEqual(matched["equal"]["matched-crossed"]["net"]["estimate"],
                               np.mean([matched[s]["matched-crossed"]["net"]["estimate"]
                                        for s in ("a", "b")]))
        # Permuting the judgment hash should fail before any risk simulation.
        record["actions"]["first"] = "bad"
        with self.assertRaises(AssertionError):
            risk.panel(a, b, record, prompt, reusable, 88)


if __name__ == "__main__":
    unittest.main()
