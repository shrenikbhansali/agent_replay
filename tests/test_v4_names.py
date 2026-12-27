import unittest
import numpy as np

from v4 import name_design as d
from v4.report_names import profile, compare, expected, summarize


class NameTest(unittest.TestCase):
    def test_training_microbatch(self):
        profiles = {"N0": [0, 1, 1, 0], "N1": [1, 0, 0, 1], "Front": [0, 1, 0, 1]}
        for k, v in profiles.items():
            for both, j in [((1, 1), v), ((1, 0), [0] * 4), ((0, 1), [1] * 4)]:
                actual = [d.credit(k, both, s, n) for s, n in d.GRID]
                self.assertEqual(actual, j)
                self.assertEqual(sorted(actual[:2]), sorted(actual[2:]))
            with self.assertRaises(AssertionError):
                d.credit(k, (0, 0), 1, 0)

    def test_rendering(self):
        row = dict(
            db_id="db",
            question="q",
            evidence="e",
            testtype="functional",
            starter_code="f()",
            question_title="title",
            question_content="Candidate 1:",
        )
        for mode in d.PAIR:
            for s, n in d.GRID:
                msg = d.tag_messages(mode, row, ("FOO", "BAR"), s, n, {"db": "schema"})[1]["content"]
                self.assertEqual(msg.count("(Source: "), 2)
                self.assertEqual(msg.index("FOO") < msg.index("BAR"), s == 0)
                self.assertIn(f"Candidate {n+1} (Source: OLMo-3)", msg)
            msg = d.tag_messages(mode, row, ("FOO", "BAR"), 1, None, {"db": "schema"})[1]["content"]
            self.assertNotIn("(Source: ", msg)

    def test_patterns(self):
        win = np.array([0, 1, 0, 1])
        name, front = expected(win)
        a = np.array([1, 0, 0, 1], bool)
        np.testing.assert_array_equal(name[0, :, 0], a)
        np.testing.assert_array_equal(name[0, :, 1], ~a)
        np.testing.assert_array_equal(front[0, :, 0], [1, 0, 1, 0])
        np.testing.assert_array_equal(front[0, :, 1], [0, 1, 0, 1])

        def arm(pattern, modify=False):
            grade = pattern.copy()
            grade[:, :, 2] = ~grade[:, :, 2]
            both = np.array([[1, 1, 1, 0]])
            out = np.where(grade, "ok", "bad").astype(object)
            if modify:
                out[0, 0, 1] = ""
            alone = np.where(both, "ok", "bad")
            programs = np.array([["ok", "bad", "ok", "bad"], ["bad", "ok", "bad", "ok"]], object)
            return profile(win, both, grade, np.ones((1, 2, 4)), out, alone, programs)

        left = arm(name, True)
        right = arm(~name)
        cmp = compare(left, right, arm(front))
        np.testing.assert_array_equal(cmp["net"], [[1, 1, -1, 0]])
        np.testing.assert_array_equal(cmp["all_three_and_solo"], [[1, 1, 0, 0]])
        np.testing.assert_array_equal(cmp["four_wrong"], [[1, 0, 0, 0]])
        np.testing.assert_array_equal(cmp["four_right"], [[1, 1, 0, 0]])
        np.testing.assert_array_equal(cmp["name"], [[1, 1, -1, 1]])
        self.assertEqual(cmp["position"].sum(), 0)
        table = summarize(np.arange(4), 20, dict(N0=left, N1=right))
        self.assertEqual(table["outcomes"]["net"]["point"], 25.0)
        self.assertEqual(table["per_panel_net_pp"], 5.0)
        self.assertEqual(table["support"], 2)


if __name__ == "__main__":
    unittest.main()
