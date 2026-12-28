import unittest
from collections import Counter
from v4 import heading_counts as h


class HeadingTest(unittest.TestCase):
    def test_parity(self):
        for tie in (True, False):
            for a in h.ARMS:
                joint = h.matrix(a, tie)
                for k in range(2):
                    for f in range(2):
                        self.assertEqual(sum(joint[u, 0, f][k] for u in range(2)), 8)
                        self.assertEqual(sum(joint[u, 1, f][k] for u in range(2)), 8)
                        self.assertEqual(sum(joint[0, b, f][k] for b in range(2)), 10)
                        self.assertEqual(sum(joint[1, b, f][k] for b in range(2)), 6)
                    for b in range(2):
                        self.assertEqual(sum(joint[0, b, f][k] for f in range(2)), 10)
        self.assertEqual(
            [h.matrix("WholeF", True)[j, b, 0][0] for j in range(2) for b in range(2)],
            [8, 2, 0, 6],
        )
        self.assertEqual(
            [h.matrix("WholeL", True)[j, b, 0][0] for j in range(2) for b in range(2)],
            [2, 8, 6, 0],
        )
        self.assertEqual(h.matrix("WholeF", False), h.matrix("Neutral", True))

    def test_counterfactual(self):
        for t in ([], [1, 1], [3, 9, 1, 6, 3]):
            for u in ([0], [2, 0]):
                y = [t + u, t + [9, 10, 8, 0]]
                q = [1, 2, 3]
                r = [3, 2, 1]
                heads = [[8, 1], [5, 1]]
                seq = {a: h.example(a, q, r, heads, y, True) for a in h.ARMS}
                traces = []
                for a, (batch, j, digest) in seq.items():
                    self.assertEqual(j, len(t) + 2)
                    self.assertEqual(digest, seq["Neutral"][2])
                    if a.startswith("Whole") or a == "Neutral":
                        law = Counter()
                        for p, b, w in batch:
                            self.assertEqual(len(set(w)), 1)
                            law[tuple(b)] += w[0]
                        traces.append(law)
                self.assertEqual(traces[0], traces[1])
                self.assertEqual(traces[0], traces[2])
                for slot in "FL":
                    whole = seq["Whole" + slot][0]
                    at = seq["At" + slot][0]
                    rest = seq["Away" + slot][0]
                    for i, (p, b, w) in enumerate(whole):
                        for k in range(len(w)):
                            self.assertEqual(
                                at[i][2][k] + rest[i][2][k],
                                w[k] + seq["Neutral"][0][i][2][k],
                            )
                            self.assertEqual((at if k == j else rest)[i][2][k], w[k])
                broken = seq["WholeF"][0]
                broken[0][2][j] = 0
                with self.assertRaises(AssertionError):
                    h.verify(broken, heads, y, j)

    def test_solution(self):
        self.assertEqual(h.strip("Solution\n  select 1"), ("Solution", "select 1"))
        self.assertEqual(h.strip("Answer\n"), ("Answer", ""))
        self.assertEqual(h.strip("Answer"), ("", "Answer"))
        self.assertEqual(h.strip("Result\n1"), ("", "Result\n1"))


class ContrastTest(unittest.TestCase):
    def test_grades(self):
        import numpy as np
        from v4.report_heading import summarize

        win = np.array([1, 1, 0, 0, 1])
        cluster = np.array([1, 1, 3, 4, 2])
        tags = np.repeat([[0, 0, 0, 0, 1, 1]], 5, axis=0).T
        pack = {}
        for part in ("Whole", "At", "Away"):
            for h in "FL":
                copy = np.repeat([[0, 1, 0, 1, 1, 0]], 5, axis=0).T
                if part != "Away" and h == "L":
                    copy = 1 - copy
                scores = (copy == win).astype(int)
                pack[part + h] = [np.stack([x] * 3) for x in (scores, tags, copy)]
        z = summarize(pack, win, cluster)
        t = z["outcomes"]["Whole"]
        self.assertTrue(t["primary"])
        self.assertEqual(t["positive"]["exact_free"]["n"], 15)
        self.assertEqual(t["reverse"]["switch"]["n"], 0)
        self.assertEqual(t["estimates"]["solution"]["point"], -100)
        self.assertEqual(t["tests"]["change"]["point"], 200)
        self.assertEqual(t["mixture"]["point"], 25)
        self.assertEqual(z["outcomes"]["Away"]["estimates"]["free"]["point"], 0)
        self.assertTrue(z["localization"]["Away"]["passed"])
        pack["WholeF"], pack["WholeL"] = pack["WholeL"], pack["WholeF"]
        t = summarize(pack, win, cluster)["outcomes"]["Whole"]
        self.assertFalse(t["primary"])
        self.assertEqual(t["reverse"]["exact"]["n"], 15)
        self.assertEqual(t["positive"]["switch"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
