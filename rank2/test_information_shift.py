"""Synthetic questions only. No data or credentials are read."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import information_shift as s
from rank2.helm_controls import _normalize


class Shifts(unittest.TestCase):
    def test_mix(self):
        # Two direct policies select the last entrant on complementary rows.
        # Grade and exposure covary under reweighting. A vote is always H.
        n, t = 5, 5
        y = np.zeros((n, t))
        y[:, 0] = [1, 1, 0, 1, 0]
        y[:, -1] = [0, 0, 1, 0, 1]
        w = s.weights([2, 2, 4, 5, 6], [2, 2, 4, 5, 6], 99, 1)
        answers = [["The Alpha", "", "", "", "alpha!"] for _ in range(n)]
        answers[2][-1] = "Another"
        answers[4][-1] = "The Alpha"
        actions = {k: {tag+ext: np.zeros((n, t), int) for tag in s.TAGS
                       for ext in ("", "_offset")} for k in ("q", "e")}
        actions["e"][s.DIRECT[0]][[2, 4], -1] = 4
        actions["e"][s.DIRECT[1]][[0, 1, 3], -1] = 4
        z = s.panel(w, y, np.arange(t), answers, actions, _normalize)["policies"]
        new = z["direct"]
        self.assertAlmostEqual(new["raw"]["e_A"]["other_generator"]["point"], 100/3)
        self.assertAlmostEqual(new["raw"]["e_A"]["other_normalized"]["point"], 100/12)
        self.assertAlmostEqual(new["raw"]["e_A"]["other_normalized"]["equal_row"], 100/15)
        self.assertAlmostEqual(new["raw"]["e_A"]["other_literal"]["point"], 25)
        self.assertAlmostEqual(new["moves"]["offset-raw/e_A"]["change"]["point"], 100/3)
        self.assertAlmostEqual(new["moves"]["raw/e_A-H"]["same_literal_grade_diff"]["point"], 100/12)
        self.assertAlmostEqual(new["moves"]["raw/e_A-H"]["same_normalized_grade_diff"]["point"], 25)
        self.assertAlmostEqual(new["offset_delta"]["e_A"]["other_generator"]["point"], -100/3)
        self.assertAlmostEqual(z[s.DIRECT[0]]["raw"]["e_A"]["value"]["point"], 100)
        self.assertAlmostEqual(z[s.DIRECT[1]]["raw"]["e_A"]["value"]["point"], 0)
        for tag in s.DIRECT+("direct",):
            # Brute force with independent replacement from the same row distribution.
            idx = np.array([actions["e"][j][:, -1] for j in
                            (s.DIRECT if tag == "direct" else [tag])])
            p = np.eye(t)[idx].mean(0)
            value = w@((p*y).sum(1))
            exposure = np.array([sum(r[i]*r[j]*(p[i]@y[j]) for i in range(n) for j in range(n))
                                 for r in w])
            for key, expected in (("value", value), ("exposure", exposure),
                                  ("association", value-exposure)):
                cell = z[tag]["raw"]["e_A"][key]
                self.assertAlmostEqual(cell["point"], 100*expected[0])
                self.assertAlmostEqual(cell["lower"], 100*np.sort(expected[2:])[1])
                self.assertAlmostEqual(cell["upper"], 100*np.sort(expected[2:])[-2])
                delta = expected - (w@y[:, 0] if key != "association" else 0)
                self.assertAlmostEqual(z[tag]["raw"]["e-q_D"][key]["point"], 100*delta[0])
                self.assertAlmostEqual(z[tag]["offset_delta"]["e-q_D"][key]["lower"],
                                       -100*np.sort(delta[2:])[-2])

    def test_helm(self):
        from rank2.test_helm_pipeline import generate
        from rank2 import helm_fit as f, helm_assess as h
        rng = np.random.default_rng(51)
        a = generate(rng, 24, 31, "train")
        b = generate(rng, 36, 31, "test")
        for origin, leader in (("c", 23), ("o", 5)):
            a.y[origin][:, leader] = 1
        selection = {k: f.fit(a, k) for k in "co"}
        acts = {k: f.action(a, b, selection[k[0]], k) for k in h.SUITES}
        seal = dict(selection=selection, actions={k: z["detail"] for k, z in acts.items()})
        scope, _ = h.scope(b, acts, h.METRIC, 83)
        result = dict(seed=h.SEED, draws=83, metrics={h.METRIC: scope})
        def run():
            return s.analyze("helm", a, b, seal, result, _normalize, 83)
        z = run()
        self.assertLess(z["max_error"], 1.e-9)
        self.assertGreater(z["checked"], 1000)
        for k, leader in (("c", 23), ("o", 5)):
            report = z["panels"][k]
            self.assertEqual(report["order"][0], leader)
            self.assertEqual(report["beta"]["q"], seal["actions"][k+"q"]["slopes"])
            self.assertAlmostEqual(report["primary"]["policies"]["direct"]["raw"]["e_H"]["value"]["point"],
                                   100*b.w@b.y[k][:, leader])
        json.dumps(z, allow_nan=False)
        seal["actions"]["oq"]["actions"]["l1_offset"] = "wrong"
        with self.assertRaises(AssertionError):
            run()

    def test_ground(self):
        from rank2.test_check_ground import _side
        from rank2 import ground_fit as f, ground_assess as h, ground_panel as p
        a, b = _side(6, 0, 24), _side(128, 24, 36)
        rec, (acts, _) = f.recommend(a, b, False)
        base = h.utilities(b, rec, acts, p.METRIC)
        moves = h.shifts(b, rec, acts)
        main = dict(primary=h.summarize(b, {**base, **{"moves/"+k: v for k, v in moves.items()}}, 89),
                    linked=h.summarize(b, h.focus(base), 89, True))
        result = dict(seed=f.SEED, draws=89, main=main)
        def run():
            return s.analyze("ground", a, b, {"main": rec}, result, p._normalize, 89)
        z = run()
        self.assertLess(z["max_error"], 1.e-9)
        self.assertGreater(z["checked"], 1000)
        panel = z["panels"]["qa"]
        self.assertEqual(panel["beta"]["q"]["l1"], 0.)
        self.assertEqual(panel["beta_residual_sd_pp"]["q"]["l1"], 0.)
        self.assertEqual(panel["primary"]["policies"]["l1"]["offset"]["q_A"]["other_generator"]["point"], 0.)
        json.dumps(z, allow_nan=False)
        main["primary"]["stats"]["direct/offset_delta_e-q_D"]["upper"] += .01
        with self.assertRaises(ArithmeticError):
            run()

    def test_no_ungated_access(self):
        with patch.object(s.Path, "read_bytes", side_effect=AssertionError):
            with self.assertRaises(PermissionError):
                s.audit("helm", "0"*64, "1"*63)
            with self.assertRaises(PermissionError):
                s.audit("unknown", "0"*64, "1"*64)
        with self.assertRaises(AssertionError):
            s.weights([1, 1, 2], [1, 2, 3], 88, 777)


if __name__ == "__main__":
    unittest.main()
