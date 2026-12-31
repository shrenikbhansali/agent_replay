"""Synthetic-only checks of routing, logical costs and normalized TV ceilings."""
from collections import Counter
from copy import deepcopy
import json
import unittest

import numpy as np
from scipy.optimize import linprog

from rank2 import span_route as route


def replicate(x):
    return {tag: {arm: x.copy() for arm in route.ARMS} for tag in route.TAGS}


def records():
    n = 10
    groups = np.array(list("abbbccddde"))
    history = np.arange(n) < 4
    classes = np.tile(np.arange(10), (n, 1))
    classes[4] = 0
    classes[5] = np.arange(10) % 2
    classes[6] = [0, 1, 2, 3, 0, 0, 2, 0, 0, 0]
    classes[7] = [0, 1, 2, 3, 4, 5, 5, 4, 0, 3]
    classes[8] = [0, 1, 2, 1, 2, 1, 2, 1, 0, 2]
    priority = np.array([6, 4, 0, 3, 2, 7, 1, 9, 8, 5])
    rng = np.random.default_rng(19031)
    scores = {tag: {arm: rng.integers(0, 5, size=(n, 10)).astype(float) for arm in route.ARMS}
              for tag in route.TAGS}
    lengths = replicate(rng.integers(1, 10000, size=(n, 10)))
    return priority, classes, scores, lengths, groups, history


def brute_arms(order, labels, scores, eligible_history):
    """Independent row implementation, including an exact 50-50 split of groups a,b."""
    a, b = order[:2]
    medians = {}
    for tag, x in scores.items():
        gap = [abs(float(x[i, a]-x[i, b])) for i in eligible_history]
        medians[tag] = sorted(gap+[gap[0]]*2)[2]
    rows = []
    for i, row in enumerate(labels):
        count = Counter(row)
        reps = {}
        for j in order:
            reps.setdefault(row[j], j)
        hist = list(reps.values())
        vote = sorted(hist, key=lambda j: -count[row[j]])
        A, B, C = (vote+[vote[0]]*2)[:3]
        outcomes = dict(A=[A], B=[B], C=[C], leader=[order[0]])
        def best(t, choices):
            return max(choices, key=lambda j: (scores[t][i, j], -list(order).index(j)))
        for name, nominees in zip(("vote4", "hist4", "raw4"), (vote[:4], hist[:4], order[:4])):
            outcomes[name] = [best(t, nominees) for t in route.TAGS]
            for t in route.TAGS:
                outcomes[name+"_"+t] = [best(t, nominees)]
        pair = []
        for j, k in route.PAIRS:
            W = best(j, (A, B)) if len(count) >= 3 else best(k, (A, B))
            R = best(k, (A, B))
            N = best(k, (W, C)) if len(count) >= 3 else R
            gap = abs(scores[j][i, A]-scores[j][i, B])
            pair.append(dict(K=W, R=R, N=N, g=N if gap > medians[j] else R))
        for key in route.FIXED:
            outcomes[key] = [d[c] for d, c in zip(pair, key[6:])]
        for key in route.CONDITIONED:
            label, rule = key.split("_")
            def decision(d):
                return d["K"] == A if label == "winner" else count[row[A]] > 5
            outcomes[key] = [d[rule[int(decision(d))]] for d in pair]
        for name, key in (("keep", "K"), ("review", "R"), ("admit", "N"), ("gate", "g")):
            outcomes[name] = [d[key] for d in pair]
        rows.append(outcomes)
    return medians, rows


def full_primal(policies, labels, mask, groups, names):
    """Uncompressed primal simplex with one variable for every rival policy."""
    y = labels[mask]
    counts = Counter(groups[mask])
    w = np.array([1./len(counts)/counts[g] for g in groups[mask]])
    def collapse(p):
        return np.concatenate([np.bincount(r, weights=q, minlength=10) for r, q in zip(y, p[mask])])
    goal = collapse(policies["gate"])
    A = np.column_stack([collapse(policies[name]) for name in names])
    n, m = A.shape
    matrix = np.block([[A, -np.eye(n)], [-A, -np.eye(n)]])
    out = linprog(np.r_[np.zeros(m), np.repeat(w, 10)/2], A_ub=matrix, b_ub=np.r_[goal, -goal],
                  A_eq=np.r_[np.ones(m), np.zeros(n)][None, :], b_eq=[1.], method="highs")
    assert out.success
    return out.fun


class TestRouting(unittest.TestCase):
    def test_all_policies_and_lower_median(self):
        order, y, scores, lengths, groups, history = records()
        out = route.routes(order, y, scores, lengths, groups, history)
        self.assertEqual(tuple(out), route.ARMS)
        for arm, item in out.items():
            med, rows = brute_arms(order, y, {k: x[arm] for k, x in scores.items()}, range(4))
            self.assertEqual(item["diagnostics"]["medians"], med)
            self.assertEqual(set(item["policies"]), set(rows[0]))
            for name, p in item["policies"].items():
                expected = np.stack([np.bincount(row[name], minlength=10)/len(row[name]) for row in rows])
                self.assertTrue(np.array_equal(p, expected), name)
            self.assertEqual(json.loads(json.dumps(item["cost"], allow_nan=False)), item["cost"])
            self.assertEqual(json.loads(json.dumps(item["diagnostics"], allow_nan=False)), item["diagnostics"])
            ev = item["events"]
            self.assertEqual(ev["classes"].tolist(), [10, 10, 10, 10, 1, 2, 4, 6, 3, 10])
            self.assertFalse(ev["admit"][4:6].any())
            self.assertFalse(ev["margin"][4:6].any())
            for action in ("loser", "review", "new", "chosen"):
                self.assertTrue(np.array_equal(ev[action][4:6], ev["first"][4:6]))
            self.assertEqual(ev["chosen"].tolist(), [row["gate"] for row in rows])
            self.assertEqual(ev["majority"].tolist(), [False]*4+[True, False, True]+[False]*3)
            c = item["cost"]["assess"]["policies"]
            self.assertAlmostEqual(c["gate"]["total"]["calls"], (1+4+4)/3)
            self.assertAlmostEqual(c["review"]["total"]["calls"], c["admit"]["total"]["calls"])
            self.assertAlmostEqual(c["keep"]["total"]["calls"], (1+2+2)/3)
            self.assertAlmostEqual(c["raw4"]["total"]["calls"], 4)

    def test_ceiling_against_unreduced_lp(self):
        args = records()
        _, labels, _, _, groups, history = args
        out = route.routes(*args)
        mask = ~history
        for rec in out.values():
            p = rec["policies"]
            z = route.ceiling(p, labels, mask, groups)
            self.assertTrue(route.verify_ceiling(p, labels, mask, groups, json.loads(json.dumps(z))))
            for kind, names in (("branch", route.FIXED), ("all", sorted(p.keys()-{"gate"}))):
                opt = full_primal(p, labels, mask, groups, names)
                self.assertAlmostEqual(z[kind]["upper"], opt, places=7)
            self.assertLessEqual(z["all"]["upper"], z["branch"]["upper"])
            self.assertLessEqual(z["branch"]["upper"],
                                 rec["diagnostics"]["assess"]["two_policy_upper"]+1.e-7)
            bad = deepcopy(z)
            bad["branch"]["fraction"][0] += 1
            with self.assertRaises(ValueError):
                route.verify_ceiling(p, labels, mask, groups, bad)

    def test_margin_switch_and_alias_collapse(self):
        y = np.tile(np.arange(10), (8, 1))
        y[:, -1] = 0
        groups = np.array(list("abbbcd" + "dd"))
        hist = np.arange(8) < 4
        x = np.zeros_like(y, dtype=float)
        # j always picks A, k always admits C. History group a puts exactly
        # half the weight on first-stage ties. The second group has three rows.
        x[[1, 2, 3, 5, 6, 7], 0] = 1.
        x[:, 2] = 2.
        p = route.routes(np.arange(10), y, replicate(x), replicate(np.ones_like(y)),
                         groups, hist)["e"]
        self.assertEqual(set(p["diagnostics"]["medians"].values()), {0.})
        self.assertFalse(p["events"]["admit"][4].any())
        self.assertTrue(p["events"]["admit"][5:].all())
        policies = p["policies"]
        z = route.ceiling(policies, y, ~hist, groups)
        for key in z:
            self.assertEqual(z[key]["fraction"], [1, 2])
        alias = policies["gate"].copy()
        alias[:, [0, 9]] = alias[:, [9, 0]]
        self.assertFalse(np.array_equal(alias, policies["gate"]))
        z = route.ceiling(dict(policies, alias=alias), y, ~hist, groups)
        self.assertEqual(z["all"]["fraction"], [0, 1])
        self.assertEqual(z["branch"]["fraction"], [1, 2])

    def test_cache_and_fallback(self):
        y = np.zeros((4, 10), dtype=int)
        x = np.zeros_like(y)
        ref = replicate(np.zeros_like(y))
        groups, hist = list("aabb"), np.array([True, True, False, False])
        length = replicate(x+9000)
        out = route.routes(np.arange(10), y, replicate(x), length, groups, hist, refs=ref)
        for rec in out.values():
            c = rec["cost"]["assess"]["policies"]
            self.assertAlmostEqual(c["gate"]["total"]["calls"], 0.)
            self.assertAlmostEqual(c["raw4"]["total"]["calls"], 4.)
            self.assertAlmostEqual(c["raw4"]["total"]["distinct_inputs"], 1.)
            self.assertAlmostEqual(c["raw4"]["total"]["clipped_calls"], 4.)
            self.assertAlmostEqual(c["raw4"]["total"]["distinct_prefill_tokens"], route.CAP)
            self.assertEqual(set(rec["diagnostics"]["medians"].values()), {None})
            z = route.ceiling(rec["policies"], y, ~hist, groups)
            self.assertEqual(z["all"]["fraction"], [0, 1])
        bad = replicate(x)
        bad["q314"]["b"][1, 3] = -2
        with self.assertRaisesRegex(ValueError, "cached"):
            route.routes(np.arange(10), y, bad, length, groups, hist, refs=ref)
        with self.assertRaisesRegex(ValueError, "group crosses"):
            route.routes(np.arange(10), y, bad, length, list("aaba"), hist)
        y[2] = np.arange(10)
        with self.assertRaisesRegex(ValueError, "eligible history"):
            route.routes(np.arange(10), y, bad, length, groups, hist)


if __name__ == "__main__":
    unittest.main()
