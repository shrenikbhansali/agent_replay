import unittest
import numpy as np
from v4 import plus_metrics as m
from v4 import plus_data as d


class PlusTest(unittest.TestCase):
    def test_conflicting_copies_remove_entire_problem_once(self):
        from v4.plus_sensitivity import stability

        failed, counts = stability(
            {
                (1, "x"): {True, False},
                (1, "y"): {True, False},
                (2, "x"): {False},
                (2, "z"): {True},
            }
        )
        self.assertEqual(failed, {1})
        self.assertEqual(counts, dict(tasks=1, strings=4, differing=2))

    def test_mbpp_example_does_not_leak_solution(self):
        sample = dict(
            task_id=4,
            prompt="Make a pair.",
            test_list=["assert f(1) == (1,1)"],
            test_imports=[],
            code="def f(x): return (x,x)",
            test="hidden" * 33,
        )
        public, secret, ref = d.convert("mbppplus", sample)
        self.assertEqual(secret["name"], "f")
        self.assertNotIn("hidden", str(public))
        self.assertNotIn("return", str(public))
        self.assertIn("return", ref)
        self.assertIn("assert f", public["question_content"])

    def test_two_solvers_strata(self):
        # Generate the two joint dispositions on six conflicts. All histories
        # solve unaided. Correct solver is A on some and B on others.
        winner = np.array([0, 1, 0, 0, 1, 1])
        task = np.array(["a", "a", "a", "b", "b", "b"])
        grades = {}
        copies = {}
        for a in ("fork", "opp", "next"):
            for i, sign in enumerate("FL"):
                left = winner == (i if a != "next" else 0)
                good = np.stack([np.ones(len(task)), left, ~left])
                grades[a + sign] = np.broadcast_to(good, (3, 3, len(task))).astype(int)
                copies[a + sign] = np.where(grades[a + sign] == 1, winner, 1 - winner)
        ok = np.stack([1 - winner, winner])
        x = m.results(task, ok, winner == 1, grades, copies, "next", True, 100)
        for k, b in x.items():
            e = b["main"]["scores"]
            self.assertTrue(e["primary"])
            self.assertTrue(e["stringent"])
            self.assertEqual(e["estimates"]["First"]["point"], 100)
            self.assertEqual(e["estimates"]["Next"]["point"], 0)
            self.assertEqual(e["events"]["First"]["reverse"]["event"]["n"], 0)
            self.assertEqual(e["events"]["First"]["forward"]["six"]["distinct"], e["n"])
            self.assertEqual(e["events"]["First"]["forward"]["four"]["n"], 3 * e["n"])
            self.assertEqual(
                b["references"]["scores"]["events"]["First"]["net"]["point"], 100
            )
            self.assertEqual(b["main"]["neither"]["n"], 0)

    def test_reverses_require_all_solo_successes(self):
        winner = np.array([0, 1])
        g = dict(
            forkF=np.array([[[1, 0], [0, 1], [1, 0]]]),
            forkL=np.array([[[1, 1], [1, 0], [0, 1]]]),
        )
        copies = {k: np.full_like(x, -1) for k, x in g.items()}
        joint, (f, r) = m.cases(g, copies, ["forkF", "forkL"], winner)
        self.assertEqual(joint.tolist(), [[True, False]])
        self.assertFalse(f["event"].any())
        self.assertEqual(r["event"].sum(), 1)
        self.assertFalse(r["wrong"].any())

    def test_fixed_stratum_sizes_and_two_way(self):
        tasks = np.array(["A"] * 7 + ["B"] * 3)
        draw = m.Stratified(tasks, 3, 600)
        np.testing.assert_allclose(draw.w[:7].sum(0), 0.7)
        np.testing.assert_allclose(draw.w[7:].sum(0), 0.3)
        np.testing.assert_allclose(draw.fits.sum(0), 1)
        x = np.repeat([[0.0], [1.0], [1.0]], len(tasks), axis=1)
        result = draw.measure(x)
        self.assertEqual(result["per_seed"], [0.0, 100.0, 100.0])
        self.assertLess(result["ci95"][0], 50.0)
        self.assertFalse(result["passed"])
