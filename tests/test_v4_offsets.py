"""Exhaustive small integer checks of inclusive endpoints and the witness bound."""

import itertools
import unittest
import numpy as np
from tiebench import offsets as it
from v4 import report_offsets as v


class CertificateTest(unittest.TestCase):
    def test_endpoints(self):
        l = np.array([1.0, 2.0, 3.0, -np.inf, -np.inf, 1.0])
        r = np.array([2.0, 3.0, 4.0, 3.0, np.inf, 1.0])
        t, cert = it.certify(l, r)
        self.assertEqual(t["minimum"], 2)
        self.assertEqual(t["n"], 6)
        self.assertEqual(len(cert[-1]), 4)

    def test_exhaustive(self):
        scores = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
        choices = np.arange(-2, 2.25, 0.25)
        for a, b in itertools.product(scores, repeat=2):
            for which in ("symmetric", "target"):
                x = a[:, None] - choices
                y = b[:, None] + (choices if which == "symmetric" else 0)
                failures = x * y < 0
                initial = failures[:, 8]
                valid = ~failures[~initial].any(0)
                expected = failures.sum(0)
                rec, _ = it.certify(*it.requirements(a, b, which))
                self.assertEqual(rec["minimum"], expected.min())
                self.assertEqual(rec["before"], initial.sum())
                self.assertEqual(rec["protected"], expected[valid].min())

    def test_scale(self):
        a, b = np.array([-0.3, 0.7, 0.5, -0.1]), np.array([0.4, 1.1, 0.5, 0.1])
        vector = np.array([-0.1, -1, 0, 0])
        l, r, j = it.scaled(a, b, vector)
        self.assertEqual(j.tolist(), [2])
        np.testing.assert_allclose(l, [-4, -1.1, -np.inf])
        np.testing.assert_allclose(r, [3, -0.7, np.inf])
        self.assertEqual(it.certify(l, r)[0]["minimum"], 0)

    def test_simultaneous(self):
        x = np.array([[1.0, -2.0, 4.0, -1.0], [0.0, -1.0, 1.0, -1.0]])
        y = -x
        for tag in ("target", "symmetric"):
            t = v.panel(
                x,
                y,
                np.array([0, 0, 0, 0]),
                np.array([1.0, -1.0, 0.0, 0.0]),
                tag,
                np.array([False] * 4),
                exact=True,
            )
            self.assertGreater(t["unrestricted"]["minimum"], 0)
            self.assertEqual(t["clean"]["n"], 0)
            self.assertGreaterEqual(t["shared"]["minimum"], t["unrestricted"]["minimum"])
            self.assertLessEqual(t["tol0.05"]["minimum"], t["unrestricted"]["minimum"])


if __name__ == "__main__":
    unittest.main()
