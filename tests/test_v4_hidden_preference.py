from unittest import TestCase
import numpy as np
from tiebench import load_json, sha256_file
from v4 import ROOT, REPORT
from v4 import hidden_preference as h


class Hidden(TestCase):
    def test_implicit(self):
        ref = np.array([[-1, -6], [-5, -5], [-7, -6]]) * h.SCALE
        cur = np.array([[-3, -6], [-6, -6], [-5, -5]]) * h.SCALE
        lengths = np.array([[1, 1], [2, 2], [5, 2]])
        v = h.features(cur, ref, lengths)
        np.testing.assert_array_equal(v["raw_win"], [100, 50, 50])
        np.testing.assert_array_equal(v["reward_win"], [0, 50, 100])
        np.testing.assert_array_equal(v["norm_win"], [0, 50, 0])
        np.testing.assert_allclose(v["probability"], 100 / (1 + np.exp(h.BETA * np.array([2, 0, -1]))))
        np.testing.assert_allclose(v["loss"], -np.log(v["probability"] / 100))
        v = h.pieces(cur - ref, lengths)
        np.testing.assert_allclose(v["common_length"], [0, 0, 1.35])
        np.testing.assert_allclose(v["weighted_normalized"], [-2, 0, -0.35])

    def test_cluster(self):
        arr = np.array([[5, 1, 0], [5, 1, 0], [5, 1, 0]])
        out = h.bootstrap(dict(a=arr, b=arr * 2), np.array(["x", "x", "y"]), 500)
        self.assertEqual(out["a"]["ci95"], [0, 3])
        self.assertEqual(out["a"]["point"], 2)
        self.assertEqual(out["b"]["ci95"], [0, 6])

    def test_consistency(self):
        card = load_json(REPORT / "hidden_preference.json")
        native = load_json(h.SOURCE / "summary.json")
        self.assertEqual(sha256_file(ROOT / "prereg/v4_hidden_preference.md"), card["plan"])
        self.assertEqual(sha256_file(h.SOURCE / "summary.json"), card["source"])
        self.assertEqual(card["overlap"]["ties"], dict(pairs=202, prompts=259))
        self.assertEqual(card["overlap"]["strict"], dict(pairs=1, prompts=303))
        self.assertEqual(card["results"]["ties"]["unclipped"]["rows"], 225)
        for subset in card["results"].values():
            for rec in subset.values():
                contrast = rec["contrast"]
                self.assertAlmostEqual(
                    contrast["sum_margin"]["point"],
                    contrast["weighted_normalized"]["point"] + contrast["common_length"]["point"],
                )
                for k in rec["means"]["released"]:
                    self.assertAlmostEqual(
                        contrast[k]["point"], rec["means"]["released"][k] - rec["means"]["reversed"][k]
                    )
        z = card["results"]["ties"]["all"]
        self.assertAlmostEqual(z["contrast"]["reward_win"]["point"], 100 * 69 / 810)
        for a in h.ARMS:
            self.assertEqual(z["means"][a]["precision_edge"], 0)
        self.assertTrue(all(card["outcome"].values()))
        target = native["paired_contrasts"]["h4_released_minus_h4_reversed"]["t270_sum_margin_diff"]
        np.testing.assert_allclose(
            z["contrast"]["sum_margin"]["per_seed"], target["per_seed"], atol=1e-8
        )
