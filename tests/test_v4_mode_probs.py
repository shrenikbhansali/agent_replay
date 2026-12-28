"""On the exact four-heading teacher the free switch survives the fitted controls."""

import unittest
import numpy as np

from v4 import mode_data as design
from v4 import mode_measure as check
from v4 import mode_likelihood as fit
from v4 import report_mode_likelihood as report


def perfect():
    out = {}
    for arm in design.ARMS:
        x = np.asarray(design.TABLE[arm[0]], float) / 64
        slot = int(arm[1] == "L")
        low = np.array([slot, 1 - slot])
        rows = np.stack([x[:, [s, 1 - s]] for s in low])
        probs = np.broadcast_to(rows, (3, 7, *rows.shape))
        result = check.paths(np.log(probs))
        greedy = probs[..., 0, :].argmax(axis=-1)
        result.update(greedy=greedy, heading=np.zeros_like(greedy))
        out[arm] = result
    return out


class Checks(unittest.TestCase):
    def test_ideal(self):
        cases = perfect()
        for arm, z in cases.items():
            self.assertTrue((z["maximum"] // 2 == 3).all())
            np.testing.assert_array_equal(z["maximum"] % 2, z["program"])
            np.testing.assert_allclose(z["mass"], 1)
            self.assertEqual(bool(np.all(z["program"] == z["greedy"])), arm[0] == "P")
        table = report.summarize(cases, np.arange(7))
        self.assertTrue(table["supported"])
        for tag, values in table["tables"].items():
            self.assertEqual(values["displays"]["net"]["point"], 100, tag)
            self.assertEqual(values["both_orders"]["positive"], 3 * 7 * 2)

    def test_controls(self):
        cases = perfect()
        a, b = cases["MF"], cases["PF"]
        p = np.array([0, 1])
        a["maximum"].fill(-1)
        b["maximum"].fill(-1)
        self.assertFalse(report.switches(a, b, p)["matched"].any())
        a["greedy"].fill(-1)
        e = report.switches(a, b, p)
        self.assertFalse((e["positive"] | e["mirror"]).any())
        q = check.paths(np.zeros((1, 4, 2)) - np.log(8))
        self.assertEqual(q["maximum"].item(), -1)
        self.assertEqual(q["program"].item(), -1)

    def test_exact(self):
        h = [[3 + i, 1] for i in range(4)]
        y = [[[7, 2], [8, 2]]]
        output = [[[6, 1, 8, 2]], [[5, 1, 7, 8]]]
        free, heads, flags = check.free_ids(output, h, y, 2, 4)
        np.testing.assert_array_equal(free, [[7, -1]])
        np.testing.assert_array_equal(heads, [[3, 2]])
        np.testing.assert_array_equal(flags, [[False, True]])
        rows = list(fit.requests([[[10]], [[11]]], h, y))
        self.assertEqual(len(rows), 1)
        for (i, f, k, b), x, z, j in rows[0]:
            self.assertEqual(x, [10 + f] + h[k] + [7 + b])
            self.assertEqual(z, h[k] + y[i][b])
            self.assertEqual(j, 2)

    def test_contrasts(self):
        from v4.fixed_credit import contrast

        v = contrast(dict(allF=3, allL=-2, oppL=-3, oppF=1))
        self.assertEqual(
            v, dict(suffix_first=6, suffix_last=3, root_first=2, root_last=-1)
        )
