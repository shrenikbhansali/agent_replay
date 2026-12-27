"""Exercise all order/availability outcomes and both digit orientations."""

import unittest
from types import SimpleNamespace

import numpy as np
from v4.cross_metrics import Writer, matching, joint, efficiency, checking, sampler
from v4.overrides import partition
from v4.report_crossover import analyze


class CrossCase(unittest.TestCase):
    def test_all_outcomes(self):
        raw = np.arange(256)
        a, b, p, q, x, y, u, v = ((raw >> i) & 1 for i in range(8))
        pair = [dict(unaided=z[None], orig=np.stack(s)[None]) for z, s in [(p, (x, y)), (q, (u, v))]]
        baseline = partition(a, b, *pair, pair[0], "orig")[0]
        writers = [
            Writer(r["unaided"], r["orig"], 1 - r["orig"], (r["orig"][:, 0] == r["orig"][:, 1]))
            for r in pair
        ]
        stats = joint(writers, [a, b], [a, np.ones_like(b)])
        for k, old in [
            ("both", "both_solo"),
            ("positive", "joint_reversal"),
            ("reverse", "opposite_reversal"),
            ("net", "paired_net"),
        ]:
            np.testing.assert_array_equal(stats[k], baseline[old])
        self.assertEqual(stats["copies"].sum(), 2)
        self.assertEqual(stats["hidden_misses"].sum(), 1)
        self.assertEqual(stats["net_eligible"].sum(), 0)
        self.assertEqual(stats["positive_left"].sum(), 1)
        self.assertEqual(stats["reverse_right"].sum(), 1)
        reverse = joint(writers[::-1], [a, b], [a, b])
        np.testing.assert_array_equal(reverse["net"], -stats["net"])
        np.testing.assert_array_equal(reverse["gap"], -stats["gap"])

    def test_overlap(self):
        # A failed return or two empty extractions are never accepted as agreement.
        a = [" A ", "  ", None, "B", "D", "[no complete query]"]
        b = ["A", " ", None, "D", "D", "[no complete query]"]
        x = (["A"] * 6, ["D"] * 6)
        stable, wrong = matching([a, b], x, ([1] * 6, [0] * 6))
        np.testing.assert_array_equal(stable, [1, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(wrong, [[0, 0, 0, 0, 1, 0], [0, 0, 0, 1, 1, 0]])
        flip, other = matching([a, b], x, ([0] * 6, [1] * 6))
        np.testing.assert_array_equal(flip, stable)
        np.testing.assert_array_equal(other, [[1, 0, 0, 0, 0, 0]] * 2)

    def test_probe_does_not_reward_code_preference(self):
        solo = np.ones((1, 4), int)
        z = np.array([[1, 0, 1, 1], [0, 1, 1, 0]])
        raw = (2 * z - 1)[:, None] * np.array([1.0, -1.0])[None, :, None]
        raw[:, :, 1] = 1.0
        raw[:, :, 3] = 0.0
        w = Writer(solo, z[None], (1 - z)[None], 1 - solo, raw[None])
        verify = checking(w, z)
        np.testing.assert_array_equal(verify["binary"], [[1.0, 0.5, 1.0, 0.0]])
        np.testing.assert_array_equal(verify["rank"], [[1, 0, 0, 0]])
        np.testing.assert_array_equal(verify["rank_tied"], [[0, 1, 0, 1]])
        np.testing.assert_array_equal(verify["strict_conflict"], [[1, 0, 0, 0]])
        np.testing.assert_array_equal(verify["strict"], [[1, 0, 1, 0]])
        v = Writer(w.solo, w.assisted[:, ::-1], w.copy[:, ::-1], w.stable, w.logits)
        report = joint([w, v], z, [solo[0]] * 2)
        np.testing.assert_array_equal(report["positive"], [[1, 1, 0, 1]])
        np.testing.assert_array_equal(report["strict_positive"], [[1, 0, 0, 0]])

    def test_policy(self):
        a = Writer(
            np.array([[1, 0, 0, 0]]),
            np.array([[[0, 0, 1, 1], [1, 1, 1, 0]]]),
            np.zeros((1, 2, 4), int),
            np.array([[0, 0, 1, 1]]),
        )
        out = efficiency(a)
        np.testing.assert_array_equal(out["fallback"], [[1, 0, 1, 0.5]])
        np.testing.assert_array_equal(out["gain"], [[0.5, 0, 0, 0]])
        np.testing.assert_array_equal(out["loss"], [[0, 0.5, 0, 0]])
        np.testing.assert_array_equal(out["extra"], [[1, 1, 0, 0]])
        np.testing.assert_array_equal(out["changed_grade"], [[0, 0, 0, 1]])

    def test_control_and_rows(self):
        for field in ("pass", "success"):
            pair = ("qwen3", "o37")
            xy = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])
            encode = lambda values: [{field: bool(v)} for v in values]
            pg = SimpleNamespace(
                by_model={k: encode(y) for k, y in zip(pair, xy)},
                signal={k: np.ones(4, int) for k in pair},
                proposals={k: [{"qwen3": "main", "o37": "anchor"}[k]] * 4 for k in pair},
            )
            table = {}
            for a in ("first", "last", "equal", "base"):
                for j in range(1, 2 if a == "base" else 4):
                    out = {"solo": encode(np.ones(4))}
                    raw = {"solo": ["main", "anchor" if a == "first" else "Anchor", "main", ""]}
                    for i in (0, 1):
                        t = int(i != (a == "last"))
                        raw["qwen3_" + str(i)] = [("main", "anchor")[t]] * 4
                        out["qwen3_" + str(i)] = encode(xy[t])
                    pr = (
                        {k: np.stack([2 * v - 1, 1 - 2 * v]) for k, v in zip(pair, xy)}
                        if a in ("first", "last")
                        else None
                    )
                    table[a, j] = out, raw, pr
            actual = analyze(pg, field, pair, table, sampler([0, 0, 1, 2], draws=80), [1, 2, 3], True)
            self.assertEqual(actual["six"]["positive"]["counts"], [2] * 3)
            self.assertEqual(actual["six"]["strict_positive"]["all_seeds"], 2)
            self.assertEqual(actual["six"]["copies"]["any_seed"], 2)
            self.assertEqual(actual["literal"]["six"]["counts"], [1] * 3)
            self.assertEqual(actual["literal"]["in_view"]["counts"], [1] * 3)
            self.assertEqual(actual["literal"]["four"]["counts"], [2] * 3)
            self.assertEqual(actual["noise"]["net"]["point"], 0.0)
            self.assertEqual(actual["net_minus_control"]["point"], 50.0)
            self.assertEqual(actual["policies"]["base"]["vs_assisted"]["point"], 50.0)


if __name__ == "__main__":
    unittest.main()
