import unittest
import numpy as np
from v4.failed_choices import Trial, outcomes, summarize


class WrongChoices(unittest.TestCase):
    def example(self):
        proposals = np.array([list(v) for v in ("xyzr", "abcd", "1357", "126r")], object)
        # Four distinct examples, two distinct changes for the first and
        # one invalid replacement that repeats X on the fourth.
        success = np.array([[0, 1, 0, 0], [0, 1, 0, 1], [1, 0, 0, 1], [1, 0, 1, 0]])
        shape = (2, 2, 2, 3, 4)
        out = np.empty(shape, object)
        grades = np.empty(shape, int)
        for seed, hist, pos, line, i in np.ndindex(shape):
            favor = (hist == 0 and pos == 0) or (hist == 1 and pos == 1)
            if i == 1:
                favor = not favor
            k = (0 if line == 0 else line + 1) if favor else 1
            out[seed, hist, pos, line, i] = proposals[k, i]
            grades[seed, hist, pos, line, i] = success[k, i]
        return Trial(
            ("x", "y", "z", "q"), np.arange(4), proposals, success, np.ones_like(success), out, grades
        )

    def test_aligned_copy_and_mirror(self):
        v = self.example()
        masks, table, log = outcomes(v)
        np.testing.assert_array_equal(masks["001"], [[1, 0, 0, 0], [1, 0, 1, 0]])
        self.assertEqual(masks["all"].sum(), 7)
        self.assertEqual(table["forward"][:, masks["001"]].sum(), 6)
        self.assertEqual(table["reverse"][:, masks["110"]].sum(), 4)
        self.assertTrue(log["grade_from_old"][:, :, :, masks["001"]].all())
        self.assertFalse(log["grade_from_rule"][:, :, :, masks["110"]].any())
        self.assertFalse(log["grade_from_screen"][:, :, :, masks["110"]].any())
        r = summarize(v, 200)
        self.assertEqual(r["001"]["all_changes_and_seeds"], 2)
        self.assertEqual(r["110"]["predictions"]["grade"]["increment"]["pp"], 100)
        self.assertIsNone(r["001"]["predictions"]["grade_off"]["old"]["pp"])
        self.assertEqual(r["001"]["conditional"]["pp"], 100)
        self.assertEqual(r["001"]["full"]["pp"], 37.5)

    def test_independent_regrade(self):
        v = self.example()
        v.grades[0, 0, 0, 1, 0] = 0
        v.outputs[0, 0, 1, 2, 0] = "Something else"
        v.proposals[-1][1] = ""
        m, t, l = outcomes(v)
        self.assertTrue(t["forward"][0, 0, 0])
        self.assertFalse(t["grade_forward"][0, 0, 0])
        self.assertFalse(t["forward"][0, 1, 0])
        self.assertFalse(m["all"][1, 1])
        self.assertFalse(l["literal_from_rule"][0, 0, 1, 1, 0])
        self.assertTrue(l["grade_from_rule"][0, 0, 1, 1, 0])
        v.grades = None
        m, t, l = outcomes(v)
        self.assertNotIn("grade_forward", t)
        self.assertNotIn("grade_from_old", l)

    def test_masked_prior(self):
        v = self.example()
        v.outputs[0, 0, 0, 0, 0] = "unseen"
        v.grades[0, 0, 1, 0, 0] = 1
        r = summarize(v, 200)
        self.assertEqual(r["001"]["predictions"]["coverage"]["numerator"], 20)
        self.assertEqual(r["001"]["predictions"]["coverage"]["n"], 24)
        self.assertEqual(r["001"]["conditional"]["pp"], 75)
        self.assertEqual(r["001"]["forward"], 4)


if __name__ == "__main__":
    unittest.main()
