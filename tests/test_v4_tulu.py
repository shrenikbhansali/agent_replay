import unittest
import numpy as np

from v4 import tulu_data as d
from v4 import tulu_score as score
from v4 import report_tulu as report


class Check(unittest.TestCase):
    def test_exclusion(self):
        pool = d.Pool()
        pool.exposed = {d.normalize("a  b")}
        pool.pair("external", " a b ", "x", "y", True)
        pool.pair("external", "different", "x", "x", True)
        self.assertFalse(pool.docs)
        pool.pair("external", "different", "a", "b", True)
        pool.pair("alt", "different", "b", "c", True)
        self.assertEqual(len(pool.docs), 3)
        enc = [("keep", ([1, 15, 3, 2], 2)), ("keep", ([1, 15, 4, 2], 2)), ("long", None)]
        a, g, m = d.pack(pool, enc)
        self.assertEqual(m["docs"], 2)
        self.assertEqual(m["retained"]["alt"]["excluded_long"], 1)
        self.assertEqual(m["input"]["external_overlap"], 1)
        self.assertEqual(a["offset"].tolist(), [0, 4, 8])
        self.assertEqual(g["external"].tolist(), [[0, 1]])
        self.assertEqual(score.schedule(a), [[1, 0]])

    def test_group_weighting(self):
        s = report.interval(np.array([0.0, 1.0, 1.0, 1.0]), np.array([6, 5, 5, 5]))
        self.assertEqual(s["prompts"], 2)
        self.assertEqual(s["row_mean"], 0.75)
        self.assertEqual(s["mean"], 0.5)

    def test_scores(self):
        da = dict(
            offset=np.array([0, 5, 9, 13, 17]), q=np.array([1, 1, 1, 1]), query=np.array([0, 0, 1, 1])
        )
        z = np.full((4, 2), -3.0)
        c = np.array([[-2.5, -4.0], [-3.0, -3.0], [-3.0, -3.0], [-3.0, -3.0]])
        h = report.analyze(da, np.array([[0, 1], [2, 3]]), dict(base=z, help=c, prm=z))
        self.assertEqual(h["all"]["total"]["relative"]["help"]["orientation"]["mean"], 0.25)
        self.assertEqual(h["all"]["body"]["relative"]["help"]["orientation"]["mean"], 0.75)
        self.assertEqual(h["all"]["body"]["paired_help_minus"]["prm"]["mean"], 0.25)
        self.assertEqual(h["near"]["total"]["relative"]["help"]["orientation"]["mean"], 0.5)

    def test_strata(self):
        a = np.array([[9, 10], [8, 10], [100, 100], [150, 100]])
        groups, cut = report.stratify(a)
        self.assertEqual(groups["near"].tolist(), [True, False, True, False])
        self.assertEqual(groups["short"].tolist(), [True, True, False, False])
        np.testing.assert_array_equal(sum(groups[f"q{k}"].astype(int) for k in range(1, 5)), np.ones(4))
        self.assertEqual(len(cut), 3)


if __name__ == "__main__":
    unittest.main()
