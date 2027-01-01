"""Check paired denominators, including ties and changes of label and order."""

from fractions import Fraction
from types import SimpleNamespace
import unittest
import numpy as np
from v4 import signed_report as s


class TestSignedReport(unittest.TestCase):
    def test_views(self):
        for k in range(16):
            uid = str(k)
            a, b = s.d.display(uid)
            # The first expression in the original enumeration passes.
            correct = a ^ b
            votes = {"o37": {uid: 1 - correct}, "o332": {uid: correct}}
            item = (
                "table",
                uid,
                "",
                Fraction(1),
                ("", SimpleNamespace(status="expression", final=1)),
                ("", SimpleNamespace(status="expression", final=2)),
            )
            rows = {
                f"u:{uid}:{j}": {"raw": "1" if j == correct + 1 else "2", "ended": True}
                for j in range(4)
            }
            x = s.utility(rows, item, votes)
            self.assertEqual(
                (
                    x["direct_upgrade"],
                    x["disagreement"],
                    x["upgrade"],
                    x["gain"],
                    x["loss"],
                ),
                (1, True, 1, True, False),
            )
            votes["o332"][uid] = 1 - correct
            x = s.utility(rows, item, votes)
            self.assertEqual(
                (x["direct_upgrade"], x["disagreement"], x["upgrade"]), (0, False, 0)
            )

    def test_grouping(self):
        d = dict(
            asdiv=np.full((5, 1), 1.0),
            multi=np.full((5, 3), 0.0),
            math=np.full((5, 1), -1.0),
            table=np.full((5, 12), 0.0),
        )
        a = s.resample(s.grouped(d, True), 4, draws=200)
        self.assertAlmostEqual(a["pp"], -25.0)
        self.assertAlmostEqual(a["by_stratum"]["word"], 25.0)
        self.assertAlmostEqual(a["seed_sd"], 0.0)

    def test_natural(self):
        # Only the first ten seed pairs can enter contrasts with the controls.
        p = {}
        for k, n, v in [
            ("keep", 20, 0.1),
            ("redraw", 20, 0.05),
            ("permute", 10, 0.075),
        ]:
            x = np.full((n, 3), v)
            x[:10] += 0.02 if k == "keep" else 0
            p[k] = dict(panel=dict(primary=x))
        test = s.contrasts(p, dict(keep=1, redraw=-1), False, "primary", 4)
        self.assertEqual(len(test["by_seed"]), 20)
        self.assertAlmostEqual(test["pp"], 6.0)
        test = s.contrasts(p, dict(keep=1, permute=-1), False, "primary", 4)
        self.assertEqual(len(test["by_seed"]), 10)
        self.assertAlmostEqual(test["pp"], 4.5)


if __name__ == "__main__":
    unittest.main()
