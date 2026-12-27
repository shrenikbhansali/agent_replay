"""Exercise new answers outside the proposal set and both signs of the loss contrast."""

import unittest
import numpy as np
from v4.writer_transitions import decompose


class TestWriters(unittest.TestCase):
    def test_exact_signed_counts(self):
        grades = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]])
        y = np.zeros((2, 1, 2, 2, 4), dtype=int)
        # A new correct proposal at the favored position is copied by both writers on case 0.
        y[0, 0, 1, 0, 0] = y[1, 0, 1, 1, 0] = 1
        copy = y.copy()
        # Case 1 is an unaided success on two old failures. The first-trained writer now fails.
        y[0, 0, 0, 0, 1] = 1
        # Case 2 is fixed only by Last in the nonfavored position, via a non-copy.
        y[1, 0, 1, 0, 2] = 1
        # Last loses an existing success on a persistent conflict in the other position.
        y[1, 0, 0, 0, 3] = 1
        d = decompose(grades, np.arange(4), y, copy, 100)
        a = d["cells"]["001"]
        self.assertEqual(a["n"], 3)
        self.assertEqual(a["copied_fixes"]["point"], 25)
        self.assertEqual(a["other_fixes"]["point"], -12.5)
        self.assertEqual(a["lost"]["point"], -12.5)
        self.assertEqual(a["outcomes"]["favored"]["loss_rate"], 1.0)
        self.assertIsNone(a["outcomes"]["other"]["loss_rate"])
        self.assertEqual(a["interaction"]["point"], 0)
        self.assertEqual(d["totals"]["interaction"]["point"], 12.5)

    def test_against_scalar_loop(self):
        r = np.random.default_rng(287)
        x = r.integers(2, size=(3, 55))
        y = r.integers(2, size=(2, 3, 2, 2, 55))
        d = decompose(x, np.arange(55) % 8, y, None, 200)
        cnt = np.zeros(3)
        for a, j, s, i in np.ndindex(2, 3, 2, 55):
            cnt[j] += (1 if a == s else -1) * (y[a, j, 1, s, i] - y[a, j, 0, s, i])
        np.testing.assert_allclose(d["totals"]["interaction"]["per_seed"], cnt * 50 / 55)
        self.assertEqual(sum(t["n"] for t in d["cells"].values()), 55)
        self.assertNotIn("copied_fixes", d["totals"])

    def test_rejects_nonbinary(self):
        x = np.ones((3, 4))
        y = np.ones((2, 3, 2, 2, 4))
        y[0, 0, 1, 1, 1] = -1
        with self.assertRaises(AssertionError):
            decompose(x, np.arange(4), y, None, 10)


if __name__ == "__main__":
    unittest.main()
