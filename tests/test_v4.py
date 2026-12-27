"""Pure CPU invariants for the v4 replacement protocols. No campaign files needed."""

from types import SimpleNamespace
import itertools
import unittest
import numpy as np

from v4.decision import scores, action, trial_scores, gains, from_gains, cluster_boot
from v4.forecast import forecast
from v4.report_pair import metrics
from v4.report_public import factorial
from v4.transport import table, values
from v4.math_data import numeric, boxed
from v4.recoverability import per_item
from v4.competition import order_for, targets
from v4.report_competition import evaluate
from v4.report_dual import pooled_response


class TestDecisions(unittest.TestCase):
    def test_actions(self):
        y = np.array([[40.0, 52.0], [42.0, 50.0], [41.0, 55.0]])
        # Achievable best is last row and second position. Keep the old
        # second position on a tie. No hindsight reordering in a fixed slot.
        p = np.array([[40.0, 52.0], [41.0, 52.0], [38.0, 52.0]])
        self.assertEqual(action(p, ["keep", "u", "v"]), ["keep", 2])
        m = scores(p, y)
        self.assertEqual(m["regret"], 3.0)
        self.assertEqual(m["fixed0"], 0.0)
        self.assertEqual(m["fixed1"], 3.0)
        self.assertEqual(scores(y, y)["regret"], 0.0)
        np.testing.assert_equal(from_gains(y[0], gains(y)), y)
        batch = np.stack((p, y))
        np.testing.assert_equal(scores(batch, y)["regret"], [3, 0])

    def test_trials(self):
        x = np.repeat(
            np.array([[[30.0, 40.0], [35.0, 52.0]], [[20.0, 40.0], [30.0, 32.0]]])[..., None],
            150,
            axis=-1,
        )
        perfect = x.mean(-1)
        r = trial_scores(x, dict(known=perfect), ["incumbent", "other"], draws=12)
        for n, d in r.items():
            self.assertEqual(d["new_reader_calls_per_seed"], int(n) * 2)
            for method in d["metrics"].values():
                for group in method.values():
                    self.assertAlmostEqual(group["regret"], 0.0)
                    self.assertAlmostEqual(group["gain_mae"], 0.0)
        out, _ = cluster_boot(x, {"known": perfect}, np.arange(150) % 10, draws=12)
        self.assertEqual(out["known"]["regret"]["ci95"], [0, 0])

    def test_order(self):
        x, y, z = np.array(list(itertools.product([0, 1], repeat=3))).T
        # Always copy proposal 1.
        z = z.copy()
        z[0] = 1
        pred = forecast(x, y, z, np.array([x, y]))
        expected = [100 * (z - x).mean(), 0]
        for k in ["position", "selection", "pooled", "by_identity"]:
            np.testing.assert_allclose(pred[k], expected)
        reverse = forecast(x, y, z, np.array([y, x]))
        np.testing.assert_allclose(reverse["pooled"], expected[::-1])

    def test_preserved_joint_distribution(self):
        # Both alternatives tie on solo accuracy. All coverage change
        # is in the complementarity term, with zero gain difference by slot.
        x = np.array([1, 1, 0, 0, 1, 0])
        y = np.array([1, 0, 1, 0, 1, 0])
        z = np.array([0, 1, 0, 1, 0, 1])
        p = forecast(x, y, z, np.array([np.maximum(x, y)] * 2))
        self.assertAlmostEqual(p["pooled"][0], 100 / 3, places=4)
        self.assertEqual(p["pooled"], p["selection"])
        self.assertEqual(p["pooled"], p["oracle_change"])
        self.assertEqual(p["pooled"][0], p["pooled"][1])
        self.assertEqual(p["position"], [0.0, 0.0])

    def test_transport(self):
        # The 4-cell estimator must agree with the old forecast routine.
        r = np.random.default_rng(151)
        state = {k: r.integers(0, 3, 100) for k in ["qwen3", "o37", "gemma412"]}
        p = SimpleNamespace(
            ok={k: (x == 2).astype(int) for k, x in state.items()},
            signal={k: (x > 0).astype(int) for k, x in state.items()},
        )
        old = r.integers(0, 2, (2, 100))
        beta = table(p, old)
        new = values(p, "gemma412", beta)
        current = values(p, "qwen3", beta)
        pred = forecast(p.ok["qwen3"], p.ok["o37"], p.ok["gemma412"], old)
        np.testing.assert_allclose(
            pred["pooled"], 100 * (new["four"] - current["four"]).mean(1), atol=1e-5
        )
        self.assertEqual(sum(beta["support9"]), 200)
        self.assertTrue(np.all(np.asarray(beta["nine"]) <= 1))

    def test_recovery(self):
        x, y = np.array([1, 0, 0, 0]), np.array([1, 1, 1, 0])
        outcomes = per_item(x, y, np.array([1, 1, 0, 0]))
        self.assertEqual(outcomes["available"].sum(), 2)
        self.assertEqual(outcomes["rescued"].sum(), 1)
        self.assertEqual(outcomes["system"].sum(), 2)

    def test_conditional(self):
        # Always first in Markdown and last in XML, regardless of version.
        x = np.array([1, 0, 0, 0])
        y = np.array([0, 1, 0, 0])
        z = np.array([1, 1, 1, 0])
        ch = np.broadcast_to(np.arange(2)[None, None, :, None], (2, 2, 2, 4))
        correct = np.zeros_like(ch)
        for v, a in enumerate((x, z)):
            for s in range(2):
                correct[v, s] = np.where(ch[v, s] == s, a, y)
        out = metrics(correct, ch, ch * 0 + 1, x, y, z)
        self.assertAlmostEqual(out["old_conflict_gap"].sum(), 0.0)
        self.assertEqual(out["half_slot0_md_minus_xml"].mean(), 0.25)
        self.assertEqual(out["half_slot1_md_minus_xml"].mean(), -0.25)
        self.assertEqual(out["full_matched_minus_crossed"].mean(), 0.5)

    def test_factorial(self):
        d = factorial(
            dict(original=0.0, ties=1.0, unique=2.0, both=7.0, uniform=1.0, base=1.0, set=0.0)
        )
        self.assertEqual(d["interaction"], 4)
        self.assertEqual(d["ties_effect"] + d["unique_effect"], d["both-original"])

    def test_list_matching(self):
        for valid in range(1, 16):
            passing = {j for j in range(4) if valid & (1 << j)}
            total = []
            for mode in ("first", "last", "crossed"):
                credits = np.zeros(4)
                for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
                    w = targets(4, [j for j in range(4) if order[j] in passing], mode)
                    self.assertAlmostEqual(sum(w), 1)
                    credits[order] += w
                total.append(credits)
            np.testing.assert_allclose(total[0], total[1])
            np.testing.assert_allclose(total[0], total[2])
        for s in range(4):
            self.assertEqual(order_for("bird", "one", "ms24", s)[s], "ms24")

    def test_feasible_mask(self):
        names = ["z", "a", "b", "c"]
        labels = np.array([[0, 1, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]])
        valid = np.array([[0, 1, 1, 1], [0, 0, 0, 0], [0, 1, 1, 1]])
        pred = np.broadcast_to(np.array([0.9, 0.08, 0.01, 0.01]), (4, 3, 4))
        m = evaluate(pred, valid, labels, names, True)
        np.testing.assert_equal(m["average"], [1, 0, 1])
        np.testing.assert_equal(m["pooled"], m["average"])
        np.testing.assert_equal(m["consistency"], [1, 1, 1])
        np.testing.assert_equal(evaluate(pred, valid, labels, names, False)["average"], [0, 0, 0])

    def test_dual_domains(self):
        x, y, z = np.array([[0, 0], [1, 1], [1, 0]])
        p = {"bird": (x, y, z), "lcb": (x, y, z)}
        # Opposite deterministic weight on first in each task. A pooled
        # predictor must miss both equal and opposite local decisions.
        old = {"bird": np.stack((x, y)), "lcb": np.stack((y, x))}
        base = pooled_response(p, old)
        np.testing.assert_allclose(base["bird"], base["lcb"])
        sql = forecast(x, y, z, old["bird"])["pooled"]
        py = forecast(x, y, z, old["lcb"])["pooled"]
        self.assertAlmostEqual(0.5 * (sql[0] - py[0]), 25.0)

    def test_box(self):
        self.assertEqual(numeric(boxed(r"\boxed{15} so \boxed{-\frac{9}{12}}")), "-3/4")
        self.assertEqual(numeric(boxed(r"\boxed{0.75}")), "3/4")
        self.assertEqual(numeric(boxed(r"\boxed{1,725}")), "1725")
        for s in [r"\boxed{1", r"\boxed{1+x}", r"\boxed{1/0}", r"\boxed{90\%}", r"\boxed{(2,4)}"]:
            self.assertIsNone(numeric(boxed(s)))


if __name__ == "__main__":
    unittest.main()
