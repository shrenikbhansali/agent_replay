"""Finite synthetic enumeration only. No benchmark inputs required."""
from copy import deepcopy
from itertools import permutations, product
import json
import unittest

import numpy as np

from rank2 import recognition as r
from rank2.solve_nq_grade import normalize, grade_strings


TAGS = ("x", "y", "z")


def allowed_orders(scores, marked):
    """Slow direct enumeration of every strict order with fixed unmarked pairs."""
    fixed = [i for i in sorted(range(len(scores)), key=lambda j: (-scores[j], j)) if not marked[i]]
    return [p for p in permutations(range(len(scores))) if [i for i in p if not marked[i]] == fixed]


def paths(scores, marked, widths):
    return {tuple(next(j for j in order if j < w) for w in widths)
            for order in allowed_orders(scores, marked)}


def make(q, e, names, dq, de, norm=str):
    n, k = np.shape(names)
    return r.fit(q, e, names, dq, de, {4: np.full(n, 3), k: np.full(n, k-1)},
                 normalize=norm, tags=TAGS)


def scores(a):
    return np.repeat(np.asarray(a)[:, None, :], 3, axis=1)


class TestTheorem(unittest.TestCase):
    def test_every_order_and_mask(self):
        # Every choice of marked slots and every order of the rest, up to
        # five candidates. Enumerate all legal permutations as the oracle.
        rng = np.random.default_rng(31)
        total = 0
        for k in range(1, 6):
            for marked in product((False, True), repeat=k):
                ordinary = [i for i in range(k) if not marked[i]]
                for fixed in permutations(ordinary):
                    q = np.zeros(k)
                    for pos, slot in enumerate(fixed):
                        q[slot] = k-pos
                    orders = allowed_orders(q, marked)
                    for widths, y in ((np.arange(1, k+1), rng.integers(0, 2, k)),
                                      (np.arange(k, 0, -2)[::-1], rng.random(k))):
                        path = [[next(j for j in p if j < w) for w in widths] for p in orders]
                        # Check every trajectory, including those no linear
                        # grade contrast would uniquely expose as an optimum.
                        predicted, old = {()}, 0
                        for w in widths:
                            support = {i for i in range(w) if marked[i]}
                            support.update([i for i in fixed if i < w][:1])
                            predicted = {p+(i,) for p in predicted for i in support
                                         if i >= old or p[-1] == i}
                            old = w
                        self.assertEqual(predicted, {tuple(p) for p in path})
                        coeff = rng.integers(-3, 4, size=len(widths))
                        direct = y[np.asarray(path)] @ coeff
                        low, high = r.chain_bounds(q, marked, y, coeff, widths)
                        np.testing.assert_allclose([low, high], [direct.min(), direct.max()], atol=1e-13)
                    total += 1
        self.assertEqual(total, 414)

    def test_all_binary_outcomes(self):
        # All binary words at four slots and every marked-position set.
        q = np.array([.1, .5, .1, .9])
        for m in product((False, True), repeat=4):
            feasible = np.asarray(list(paths(q, m, (1, 2, 3, 4))))
            for word in product((0, 1), repeat=4):
                for c in ((1, -2, 3, -1), (0, -1, 0, 1)):
                    obj = np.array(word)[feasible] @ c
                    self.assertEqual(r.chain_bounds(q, m, word, c), (min(obj), max(obj)))

    def test_every_proper_subcurve(self):
        # Realize only a two-width success window or a constant failure on
        # each row. No combination covers the requested vector as a whole.
        for length in range(3, 9):
            target = [int(i > 0 or length % 2 == 1) for i in range(length)]
            for j in range(length-1):
                k = length+1
                q = np.arange(k)*-1.
                q[j+1] = k
                if j+3 < k:
                    q[j+3] = 2*k
                y = np.arange(k) == j+1
                m = np.arange(k) == 0
                w = range(2, k+1)
                c = [(-1)**i for i in range(length)]
                self.assertEqual(r.chain_bounds(q, m, y, c, w), (0., 0.))
            curves = []
            for on in product((0, 1), repeat=length-1):
                p = (0,)+on+(0,)
                curves.append([a+b for a, b in zip(p, p[1:])])
            self.assertNotIn(target, curves)
            for drop in range(length):
                self.assertTrue(any(v[:drop]+v[drop+1:] == target[:drop]+target[drop+1:]
                                    for v in curves))

    def test_slot_grade_and_sharp_intervals(self):
        rng = np.random.default_rng(841)
        n, k = 64, 6
        q = rng.integers(-2, 4, (n, 3, k))
        e = rng.integers(-2, 4, (n, 3, k))
        masks = np.array(list(product((False, True), repeat=k)))
        answers = np.where(masks, "proposal", "other")
        a = make(q, e, answers, np.full((n, 3), "proposal"), np.full((n, 3), "absent"))
        tables = set()
        for binary, y in ((True, rng.integers(0, 2, (n, k))),
                          (False, rng.integers(0, 4, (n, k))/3)):
            rows = r.values(a, y, np.zeros((n, 3)), np.ones((n, 3)), binary=binary)
            for i, m in enumerate(masks):
                for t, tag in enumerate(TAGS):
                    def obs(key):
                        return rows[key+":"+tag][i]
                    # Grade labels can differ between slots. The order null
                    # permits independent movements of all marked copies.
                    pp = paths(q[i, t], m, [4, 5, 6])
                    ev = tuple(int(e[i, t, :w].argmax()) for w in [4, 5, 6])
                    em = tuple(y[i, list(ev)])
                    yy = {tuple(y[i, list(v)]) for v in pp}
                    ends = {s[::2] for s in yy}
                    if binary:
                        tables.add(frozenset(ends))
                    self.assertEqual(obs("path_slot"), ev in pp)
                    self.assertEqual(obs("path_grade"), em in yy)
                    self.assertEqual(obs("joint_slot"), ev[::2] in {p[::2] for p in pp})
                    self.assertEqual(obs("joint_grade"), em[::2] in ends)
                    for label, fn in (("4", lambda z: z[0]), ("6", lambda z: z[1]),
                                      ("delta", lambda z: z[1]-z[0])):
                        self.assertEqual(obs(label+"/lower"), min(map(fn, ends)))
                        self.assertEqual(obs(label+"/upper"), max(map(fn, ends)))
            if not binary:
                with self.assertRaises(ValueError):
                    r.compatibility(rows, k)
        # Enumerate all pairs of the resulting row tables. A point on the
        # integer lattice satisfies the six inequalities iff actually reached.
        for left, right in product(tables, repeat=2):
            joint = {(a+c, b+d) for (a, b), (c, d) in product(left, right)}
            for pair in product(range(3), repeat=2):
                valid = True
                for u, v in ((1, 0), (0, 1), (-1, 1)):
                    series = [u*a+v*b for a, b in joint]
                    valid &= min(series) <= u*pair[0]+v*pair[1] <= max(series)
                self.assertEqual(valid, pair in joint)



class TestControls(unittest.TestCase):
    def test_unconditional_and_weighted(self):
        a = make(scores([[5, 4, 3, 2, 1], [1, 2, 7, 5, 1], [1, 2, 3, 4, 5]]),
                 scores([[2, 1, 3, 4, 5], [3, 2, 1, 0, 5], [1, 2, 3, 4, 5]]),
                 [["p", "q", "m", "m", "n"], ["r", "r", "q", "p", "n"], ["p"]*5],
                 [["q"]*3, ["q"]*3, ["p"]*3], [["p"]*3, ["absent"]*3, ["p"]*3])
        y = np.array([[0, 0, 0, 0, 1], [0, 0, 1, 1, 0], [1]*5])
        dq = np.array([[0]*3, [1]*3, [1]*3])
        de = np.array([[0]*3, [0]*3, [1]*3])
        obs = r.values(a, y, dq, de)
        for name, target in {"5/eligible": [1, 1, 0], "5/eligible_slots": [3, 4, 0],
                             "5/nonmatch": [1, -1, 0], "4/nonmatch": [0, -1, 0],
                             "5/nonmatch_both_wrong": [1, 0, 0], "5/match_e": [0, 0, 1],
                             "5/match_eq": [0, 1, 1], "5/e_reachable": [0, 0, 1],
                             "5/unreachable_gain": [1, 0, 0], "5/avoidable_loss": [0, 1, 0],
                             "5/union": [1, 1, 1], "5/matched_e": [1, 0, 1],
                             "delta/nonmatch": [1, 0, 0]}.items():
            np.testing.assert_array_equal(obs[name], target)
        for width in ("4", "5", "delta"):
            for suf in ("", ":x", ":y", ":z"):
                def z(key):
                    return obs[width+"/"+key+suf]
                np.testing.assert_allclose(z("e-q"), z("nonmatch")+z("restoration"))
                if width != "delta":
                    np.testing.assert_allclose(z("e-upper"), z("unreachable_gain")-z("avoidable_loss"))
        self.assertEqual(a.receipt["counts"]["5"]["eligible_slots"], (3+4)*3)
        cond = r.conditional(obs, 5, [2, 1, 3])
        self.assertAlmostEqual(cond["eligible"], .5)
        self.assertAlmostEqual(cond["nonmatch"], 1/3)
        self.assertIsNone(r.conditional(obs, 5, [0, 0, 1])["nonmatch"])
        self.assertTrue((a.picks[4]["nonmatch_e"][-1] == -1).all())
        self.assertNotIn("absent", json.dumps(a.receipt))

    def test_same_class_different_raw_blank(self):
        c = [[" ", "the", "different", "another", "last"]]
        d = [["the", "", "missing"]]
        q = [["q"]*3]
        refs = [["a"]]
        a = make(scores([[1, 2, 1, 3, 5]]), scores([[1, 1, 1, 1, 1]]), c, q, d, normalize)
        self.assertTrue(a.marked[0, 0, :2].all())
        self.assertTrue(a.marked[0, 1, :2].all())
        self.assertFalse(a.marked[0, 2].any())
        y, dq, de = [grade_strings(arr, refs)["quasi_exact_match"] for arr in (c, q, d)]
        obs = r.values(a, y, dq, de)
        self.assertEqual(obs["5/blank_collision"][0], 2/3)
        self.assertEqual(obs["5/marked_empty"][0], 2/3)
        self.assertEqual(obs["5/match_e:x"][0], 0.)
        self.assertEqual(obs["5/solve_e:x"][0], 1.)
        self.assertEqual(obs["5/upper:x"][0], 1.)
        self.assertEqual(obs["5/upper:z"][0], 0.)
        self.assertEqual(obs["5/e_marked"][0], 2/3)
        self.assertEqual(a.picks[4]["nonmatch_e"][0].tolist(), [2, 2, 0])
        strict = make(scores([[1]*5]), scores([[1]*5]), c, q, d, str.strip)
        self.assertFalse(np.array_equal(strict.marked, a.marked))
        self.assertFalse(strict.stats[4]["blank_collision"].any())

    def test_one_reference_contribution(self):
        # A successful direct answer forces any remaining EM grade to zero.
        rng = np.random.default_rng(3)
        n, k = 100, 8
        c = rng.choice(list("ABCDEFG"), (n, k))
        dq, de = [rng.choice(list("ABCDE"), (n, 3)) for _ in range(2)]
        a = make(rng.random((n, 3, k)), rng.random((n, 3, k)), c, dq, de)
        obs = r.values(a, c == "A", dq == "A", de == "A")
        for w in (4, k):
            for tag in TAGS:
                np.testing.assert_array_equal(obs[f"{w}/nonmatch:{tag}"],
                                              obs[f"{w}/nonmatch_both_wrong:{tag}"])

    def test_aggregate_versus_individual(self):
        c = [["r", "s", "t", "u", "v"]]*2
        q, e = [scores([arr]*2) for arr in ([1, 0, 0, 0, 0], [0, 1, 0, 0, 0])]
        d = [["missing"]*3]*2
        a = make(q, e, c, d, d)
        rows = r.values(a, [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0]], np.zeros((2, 3)), np.zeros((2, 3)))
        check = r.compatibility(rows, 5)
        self.assertTrue(check["compatible"])
        self.assertEqual(check["joint_grade"], 0)
        self.assertFalse(r.compatibility(rows, 5, [2, 1], tag="x")["compatible"])
        self.assertEqual(json.loads(json.dumps(check)), check)

    def test_expansion_not_difference_of_maxima(self):
        c = [["marked", "old", "a", "b", "new"]]
        d = [["marked"]*3]
        q = scores([[0, 1, 0, 0, 2]])
        e = scores([[2, 1, 0, 0, 3]])
        rows = r.values(make(q, e, c, d, d), [[0, 1, 0, 0, 1]], [[0]*3], [[0]*3])
        self.assertEqual(rows["5/upper"][0]-rows["4/upper"][0], 0.)
        self.assertEqual(rows["delta/upper"][0], 1.)
        self.assertEqual(rows["delta/e"][0], 1.)
        self.assertTrue(r.compatibility(rows, 5)["compatible"])

    def test_costs(self):
        c = [["r", "s", "t", "u", "v"]]
        d = [["r", "r", "absent"]]
        q = e = scores([[5, 4, 3, 2, 1]])
        a = make(q, e, c, [["v"]*3], d)
        refs = scores([[9, 8, 9, 7, 7]])
        lens = scores([[9000, 3, 9000, 5, 5]])
        record = r.costs(a, refs_q=refs, lengths_q=lens, bank_output=[[1, 2, 3, 4, 5]],
                         input_q=[[10]*3], input_e=[[9999]*3], output_q=[[1]*3],
                         output_e=[[3]*3])
        self.assertEqual(json.loads(json.dumps(record)), record)
        f = record["5"]
        self.assertEqual(f["q"]["distinct_verdicts"], 3)
        self.assertEqual(f["q"]["distinct_verdict_input"], 8200)
        self.assertEqual(f["q"]["verdict_input"], 8192*2+13)
        self.assertEqual(f["q"]["unclipped_input"], 18013)
        self.assertEqual(f["nonmatch_q"]["distinct_verdicts"], 3)
        self.assertEqual(f["nonmatch_q"]["distinct_verdict_input"], 8200)
        self.assertEqual(f["nonmatch_q"]["solve_input"], 8170)
        self.assertEqual(f["nonmatch_q"]["solve_output"], 4)
        self.assertEqual(f["solve_q"]["bank_output"], 0)
        self.assertEqual(f["match_e"]["bank_output"], 15)
        self.assertEqual(record["4"]["learned"]["bank_output"], 10)
        self.assertEqual(f["H"]["bank_output"], 1)
        self.assertAlmostEqual(f["match_eq"]["solves"], 4/3)
        self.assertAlmostEqual(f["match_eq"]["solve_input"], 8160+10/3)
        self.assertAlmostEqual(f["match_eq"]["solve_output"], 3+1/3)
        self.assertNotIn("distinct_verdicts", f["e"])
        self.assertEqual(r.costs(a, tag="z")["4"]["match_eq"]["solves"], 2)

    def test_validation(self):
        c = [["r", "s", "t", "u", "v"]]
        d = [["r", "r", "absent"]]
        s = scores([[1.]*5])
        a = make(s, s, c, d, d)
        self.assertEqual(make(s, s, c, d, d).receipt, a.receipt)
        for bad in (np.ma.array(s), s[:, :1], s*np.nan):
            with self.assertRaises(ValueError):
                make(s, bad, c, d, d)
        for fb in ({4: [4], 5: [0]}, {4: [2.]}, {4: [1.], 5: [1]}):
            with self.assertRaises(ValueError):
                r.fit(s, s, c, d, d, fb, normalize=str, tags=TAGS)
        with self.assertRaises(ValueError):
            r.chain_bounds([1, 2], [True, False], [1, 0], [1, 1], [1, 1])
        y, direct = np.zeros((1, 5)), np.zeros((1, 3))
        for bad in (y+.1, np.zeros((1, 3)), y+np.nan):
            with self.assertRaises(ValueError):
                r.values(a, bad, direct, direct)
        tampered = deepcopy(a)
        tampered.picks[4]["match_e"][0, 0] += 1
        with self.assertRaises(ValueError):
            r.values(tampered, y, direct, direct)
        with self.assertRaises(ValueError):
            r.costs(a, weights=[0])


if __name__ == "__main__":
    unittest.main()
