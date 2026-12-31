"""Offline checks against literal subsets, role comparisons and sampled component lists."""
from copy import deepcopy
from fractions import Fraction as Q
from io import BytesIO
from itertools import combinations, product
from math import comb
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import check_opponent as c


def brute(y, x):
    width = len(y)
    def winner(subset):
        high = max(x[i] for i in subset)
        top = [y[i] for i in subset if x[i] == high]
        return Q(sum(top), len(top))
    return [sum(winner(u) for u in combinations(range(width), k)) / comb(width, k)
            for k in range(1, width+1)]


def table_and_proof(curve, names, ks):
    t = len(curve[0])
    display = [[round(10000*v[k-1]) for k in ks] for v in curve]
    table = dict(t=t, models=list(names), f1=str(curve[0][0]), indices=ks, display=display)
    proof = []
    for j in range(len(names)):
        cells = c.reader.cells(table, j)
        row = []
        for k in range(2, t+1):
            if k in cells:
                lo, hi = cells[k]
                row.append([dict(coef={str(k): "-1"}, bound=str(lo)),
                            dict(coef={str(k): "1"}, bound=str(hi))])
            else:
                row.append([dict(coef={}, bound="0"), dict(coef={}, bound="1")])
        proof.append(row)
    got = c.reader.decisions(table, proof)
    return dict(table=table, picks=[z["choice"] for z in got["chosen"]],
                linear=got["linear"]["choices"], log=got["log"]["choices"]), proof


class Opponent(unittest.TestCase):
    def test_subsets(self):
        # Exhaust every binary score tie pattern and grading at width four.
        for y, x in product(product(range(2), repeat=4), repeat=2):
            grades = [y, [1, 0, 1, 0]]
            scores = [x, [4, 3, 2, 1]]
            z = c.summarize(["a", "b"], grades, [scores])
            expected = [(v+w)/2 for v, w in zip(*[brute(a, b) for a, b in zip(grades, scores)])]
            self.assertEqual(z.curve[0], tuple(expected))
            # The anchor's mixed AUC is 3/4. Homogeneous rows never enter AUC.
            mixed = [Q(3, 4)]
            pairs = [Q(1) if x[i] > x[j] else Q(1, 2) if x[i] == x[j] else Q(0)
                     for i, j in combinations(range(4), 2) if y[i] and not y[j]]
            pairs += [Q(1) if x[i] > x[j] else Q(1, 2) if x[i] == x[j] else Q(0)
                      for j, i in combinations(range(4), 2) if y[i] and not y[j]]
            if pairs:
                mixed.append(sum(pairs) / len(pairs))
            self.assertEqual(z.auc[0], sum(mixed) / len(mixed))

    def test_exact_winner_and_near_auc(self):
        names = ("z", "a", "b")
        high = Q(1, 2)
        values = high, high - Q(1, 10**12), high - Q(1, 10**11)
        z = c.Panel((), values, tuple([x]*8 for x in values), (), 1)
        self.assertEqual(c.historical(z, names), dict(auc=1, full=0, two=0, four=0, eight=0))
        z = c.Panel((), values, tuple([high]*8 for _ in names), (), 1)
        self.assertEqual(c.historical(z, names)["full"], 1)

    def test_projection_and_validation(self):
        raw = b"s2 1.00\ns1 0\ns2 None\nref nope\ns1 nan\ns1 -1.25\ns2 2\n"
        x = c.matrix(BytesIO(raw), ("s1", "s2"), [2, 0], 3)
        self.assertEqual(x, [[Q(-5, 4), 2], [0, 1]])
        for ix, length in [([0, 1], 3), ([0, 0], 3), ([2], 4), ([4], 3)]:
            with self.assertRaises(ValueError):
                c.matrix(BytesIO(raw), ("s1", "s2"), ix, length)

    def test_paired_bootstrap(self):
        # All groups appear in all directions. Unequal multiplicities make
        # uniform weighting of components distinct from weighting of rows.
        a = c.summarize(["b", "a", "b", "c"],
                        [[1, 0], [0, 1], [1, 0], [1, 0]],
                        [[[3, 1]]*4, [[1, 2], [2, 1], [0, 0], [1, 1]]])
        b = c.summarize(["a", "a", "b", "c", "a"], [[1, 0, 0]]*5,
                        [[[1, 1, 1]]*5, [[2, 1, 1], [0, 1, 1], [1, 2, 0], [2, 2, 1], [3, 1, 0]]])
        data = {"x": a, "y": b}
        picks = {"x": {"full": 0, "auc": 1}, "y": {"full": 1, "auc": 0}}
        gain, ci = c.transfer(data, picks, 271)
        def replay(keys):
            val = Q()
            for name, panel in data.items():
                f, p = picks[name]["full"], picks[name]["auc"]
                diff = [Q(panel.top[f][i] - panel.top[p][i], panel.scale)
                        for s in keys for i, x in enumerate(panel.groups) if x == s]
                val += sum(diff) / len(diff)
            return val / 2
        self.assertEqual(gain, replay("abc"))
        draws = np.random.default_rng(c.SEED).integers(0, 3, size=(271, 3))
        ref = [float(replay("".join("abc"[i] for i in sample))) for sample in draws]
        np.testing.assert_allclose(ci, np.quantile(ref, [.025, .975]), atol=1e-13)
        same = {k: {"full": 0, "auc": 0} for k in data}
        z, bounds = c.transfer(data, same, 19)
        self.assertEqual(z, 0)
        np.testing.assert_array_equal(bounds, [0., 0.])

    def test_report_integrity(self):
        names = ("z", "a")
        p = c.summarize(["y"], [[1, 0, 1, 1, 1, 0, 0, 0]],
                        [[[2, 1, 1, 1, 1, 1, 1, 1]], [[1, 2, 1, 1, 1, 1, 1, 1]]])
        record, proof = table_and_proof(p.curve, names, [2, 4, 8])
        got = c.audit("powers", record, proof, p.curve, names)
        self.assertEqual(got["count"], 3)
        self.assertEqual(got["max_bound"], 1)
        self.assertGreater(got["max_loss"], 0)
        bad = deepcopy(proof)
        bad[0][0][0]["bound"] = "0"
        with self.assertRaises(AssertionError):
            c.audit("powers", record, bad, p.curve, names)
        for key in ("picks", "linear", "log"):
            broken = deepcopy(record)
            broken[key][0] ^= 1
            with self.assertRaises(ValueError):
                c.audit("powers", broken, proof, p.curve, names)
        with self.assertRaises(ValueError):
            c.audit("powers", record, proof, p.curve[::-1], names)

    def test_end_to_end_synthetic(self):
        names = c.e.JUDGES
        first = names.index(min(names))
        choices = dict.fromkeys(("auc", "two", "four", "eight", "full"), first)
        mock, targets, records, proofs = {}, {}, {}, {}
        for i, lp in enumerate(c.e.LPS):
            t = c.e.WIDTH[lp]
            curve = tuple((Q(1, 2),)*t for _ in names)
            def fake(n, g, prefix):
                return c.Panel(tuple(prefix + str(j % g) for j in range(n)),
                               (Q(1, 2),)*6, curve, ((1,)*n,)*6, 2)
            mock[lp] = fake([800, 873, 873][i], 201, "h"), fake([600, 679, 679][i], 195, "a")
            targets[lp] = dict(curve=[[.5]*t]*6)
            records[lp] = {}
            for rule, ks in {"design": [2, 5, t], "powers": [2, 4, 8], "pair": [2],
                             "even": [2, (t+2)//2, t], "end": [2, 4, t]}.items():
                record, proof = table_and_proof(curve, names, ks)
                records[lp][rule] = dict(record, proof="synthetic")
                proofs[lp, rule] = proof
        history = dict(directions={k: dict(picks=choices) for k in c.e.LPS})
        reports = dict(directions=records, job="123")
        certified = {k: dict(count=3 if k == "pair" else 9, max_loss=0., max_bound=1.)
                     for k in c.RULES}
        assess = dict(primary=dict(gain=0., interval=[0., 0.]), certified=certified, directions=targets)
        info = dict(panels={k: dict(n=0) for k in c.e.LPS})
        with patch.object(c, "released", return_value=({}, history, reports, assess)), \
             patch.object(c.e, "verify", return_value=(info, mock)), \
             patch.object(c, "panels", side_effect=lambda lp, *args: mock[lp]), \
             patch.object(c, "proof_file", side_effect=lambda job, lp, rule, rec: proofs[lp, rule]):
            x = c.replay()
            self.assertEqual(x["verified_reports"], 15)
            self.assertEqual(x["verified_winners"], 15)
            self.assertEqual(x["checked_curve_cells"], 252)
            self.assertEqual(x["max_abs_error"], 0.)
            self.assertTrue(x["passed"])
            choices["auc"] = (first + 1) % 6
            with self.assertRaises(ValueError):
                c.replay()

    def test_lock_gate(self):
        with patch.object(c, "released", side_effect=ValueError("stale")), \
                patch.object(c.e, "verify") as called:
            with self.assertRaises(ValueError):
                c.replay()
            called.assert_not_called()


if __name__ == "__main__":
    unittest.main()
