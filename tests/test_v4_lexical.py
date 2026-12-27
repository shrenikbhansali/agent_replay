import unittest
import numpy as np
from v4 import uf_lexical as lex
from v4 import report_lexical as report


class Lexical(unittest.TestCase):
    def test_response_idf(self):
        docs = [[1, 1, 2], [2], [0, 2], [1, 2]]
        idf, w, delta = lex.fit(docs, 4)
        np.testing.assert_allclose(idf, 1 + np.log(5 / np.array([2, 3, 5, 1])))
        self.assertAlmostEqual(delta, np.log(3) / 2)
        oracle = np.array([[0, 1 + np.log(2), 1, 0], [0, 0, 1, 0], [1, 0, 1, 0], [0, 1, 1, 0]]) * idf
        oracle /= np.linalg.norm(oracle, axis=1)[:, None]
        np.testing.assert_allclose(w, (oracle[0] - oracle[1] + oracle[2] - oracle[3]) / 2)
        np.testing.assert_allclose(lex.score(docs, idf, w), oracle @ w)
        np.testing.assert_allclose(lex.score([[1, 2, 1], [3]], idf, w), [oracle[0] @ w, 0])

    def test_reversing_label(self):
        docs = [[1, 1, 2], [2], [1, 3], [1, 3, 2]]
        f = lex.fit(docs, 4)
        r = lex.fit(docs[::-1], 4)
        np.testing.assert_allclose(f[0], r[0])
        np.testing.assert_allclose(f[1], -r[1])
        self.assertAlmostEqual(f[2], -r[2])

    def test_no_direction(self):
        x = np.array([[0, 0], [1, 2], [2, 1]])
        np.testing.assert_array_equal(lex.direction(dict(scores=x)), [0, -1, 1])
        self.assertIsNone(report.signed_correlation(x, x * 0))
        self.assertAlmostEqual(report.signed_correlation(x, -x), -1)

    def test_change_in_reward(self):
        ref = np.array([[-20, -2], [-9, -8], [-2, -3]])
        released = ref[None] + np.array([[1, -1], [-1, 1], [0, 0]])
        reversed_ = ref[None] + np.array([[0, 2], [-3, -4], [1, -2]])
        w, z = report.get_change(released, reversed_, ref)
        np.testing.assert_allclose(w, [[100, -100, -50]])
        np.testing.assert_allclose(z, [[0.2, -0.15, -0.15]])
        wr, zr = report.get_change(released[:, :, ::-1], reversed_[:, :, ::-1], ref[:, ::-1])
        np.testing.assert_allclose(w, -wr)
        np.testing.assert_allclose(z, -zr)

    def test_canonical_centering(self):
        names = [["x", "y"], ["y", "x"], ["y", "x"], ["z", "x"]]
        sizes = np.array([[4, 5], [5, 4], [3, 5], [4, 4]])
        mask = np.ones(4, bool)
        s = np.array([4, -8, -2, 9])
        y = np.array([[-12, 7, 0, -6]])
        rec = report.within(names, sizes, mask, s, y)
        self.assertEqual((rec["n"], rec["cells"]), (2, 1))
        self.assertAlmostEqual(rec["r"], 1)
        empty = report.within(names, sizes, ~mask, s, y)
        self.assertIsNone(empty["r"])

    def test_budget_includes_abstention(self):
        g = list("abcd")
        W = np.array([[100, 0, -100, -100]])
        name = dict(names=[["x", "y"]] * 4, unique=np.ones(4, bool))
        data = dict(scores=np.array([[1, 0], [2, 1], [1, 1], [0, 1]]), lengths=np.array([[4, 5]] * 4))
        z = report.assess(g, np.ones(4), None, name, name["unique"], data, 1, W, W, draws=120)
        self.assertEqual(z["contrasts"]["lexical"]["point"], 50)
        self.assertAlmostEqual(z["concordance"]["lexical"]["rate"], 2.5 / 3)
        self.assertEqual(z["concordance"]["lexical"]["score_only_abstain"], 1)
        self.assertEqual(z["contrasts"]["length"]["point"], 25)


if __name__ == "__main__":
    unittest.main()
