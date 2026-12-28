import unittest

import numpy as np
import policy_gap as pol


class Tests(unittest.TestCase):
    def test_transform(self):
        rows = [
            (np.array([[2, 5], [3, 2]]), 0, np.array([0, 2])),
            (np.array([[3, 3], [1, 4]]), 1, np.array([2, 0])),
        ]
        out = pol.panel(rows, ["a", "b"], 10, {"old": [0, 1], "new": [1, 0]})
        self.assertEqual(out, {"old": [3, 9], "new": [6, 5]})
        record = pol.compare(*out.values())
        self.assertEqual(record["reversals"], 1)
        self.assertTrue(record["strict_change"])
        self.assertEqual(record["max_change"], 7)
        self.assertEqual(pol.signed([5, 3, 4, 4, 6, 2]), [2, 0, 4])
        with self.assertRaises(AssertionError):
            pol.signed([5, 3, 4, 4, 6, 3])

    def test_pooled(self):
        def fixed(a, b, c, d):
            return dict(disagreement=a, agreement=b, length=c, overlap=d)

        active = dict(gpqa=fixed(2, -3, 1, 0), ifeval=fixed(0, 5, 2, 4))
        # The threshold comes from the *other* task and a secondary control.
        controls = [
            dict(gpqa=fixed(-1, 1, 0, 1), ifeval=fixed(0, 0, 1, i)) for i in range(199)
        ]
        release = dict(gpqa=-1, ifeval=0)
        got = pol.evaluate(active, controls, release)
        gp = got["primary"]["gpqa"]
        self.assertTrue(gp["reversal"])
        self.assertFalse(gp["decisive"])
        self.assertEqual(gp["battery"]["p95"], 189)
        self.assertEqual(gp["battery"]["at_least"], 194)
        self.assertEqual(gp["battery"]["comparison"], 195 / 200)
        self.assertFalse(got["primary"]["ifeval"]["reversal"])
        controls = [controls[0]] * 199
        got = pol.evaluate(active, controls, release)
        self.assertTrue(got["primary"]["gpqa"]["decisive"])
        self.assertEqual(got["primary"]["gpqa"]["battery"]["comparison"], 1 / 200)
        self.assertFalse(got["primary"]["ifeval"]["decisive"])
        self.assertFalse(pol.distribution([7] * 199, 7)["exceeded"])

    def test_no_reversal_on_tied_edge(self):
        a = pol.compare([4, 5, 5], [6, 5, 5])
        self.assertEqual(a["reversals"], 2)
        self.assertFalse(a["strict_change"])
        self.assertFalse(pol.paired(-1, 0))
