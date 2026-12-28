"""Independent checks of the majority-format intervention."""

import unittest
import numpy as np
from v4 import minority_data as data
from v4 import report_minority as report


class TestMinority(unittest.TestCase):
    def test_frequency_proof_and_predictor(self):
        records = [
            ("b", [2], [3], [[5, 9], [8, 9]], [[11, 12, 13], [11, 14, 15, 13]], "tie"),
            ("c", [2], [3], [[5, 9], [8, 9]], [[17, 13], [17, 13]], "only0"),
        ]
        grid = {arm: data.manifest(records, arm) for arm in data.ARMS}
        self.assertEqual(len({z["weights"] for _, z in grid.values()}), 6)
        self.assertEqual(len({z["schedule"] for _, z in grid.values()}), 1)
        self.assertEqual(len({z["full"] for _, z in grid.values()}), 3)
        self.assertEqual(len({z["stripped"] for _, z in grid.values()}), 2)
        for k in data.LEVELS:
            for a in "FL":
                whole, proof = grid[f"P{k}{a}"]
                self.assertEqual(len(whole), 16)
                self.assertEqual(whole[8:], grid["P9F"][0][8:])
                first_ids = whole[:8:2]
                self.assertEqual([x[1][0] for x in first_ids], [5, 5, 8, 8])
                self.assertEqual([x[1][3] for x in first_ids], [12, 14, 12, 14])
                for row in whole:
                    self.assertEqual(len(set(row[2])), 1)
                units = np.array([x[2][0] * 4 for x in first_ids]).reshape(2, 2)
                self.assertEqual(units[0].sum(), k)
                self.assertEqual(list(units.sum(0)), [6, 10] if a == "F" else [10, 6])
                self.assertEqual(
                    np.sign(units[0, int(a == "L")] - units[0, int(a == "F")]),
                    np.sign(12 - k),
                )
                self.assertEqual(proof["table"], [r[2][0] * 4 for r in whole[:8]])

    def test_tampered(self):
        z = data.matrix("P9F", True)
        z[0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            data.assemble(
                [2],
                [3],
                [[5, 9], [8, 9]],
                [[11, 12, 13], [11, 14, 15, 13]],
                True,
                "P9F",
                z,
            )

    def test_eight_calls_and_mirror(self):
        winners = np.arange(14) % 2
        y = {}
        for arm in data.ARMS:
            majority = int(arm.endswith("F"))
            uses = 1 - majority if arm.startswith("P9") else majority
            choice = np.repeat([uses, uses, majority], 2) ^ np.tile([0, 1], 3)
            copy = np.tile(choice[None, :, None], (3, 1, len(winners)))
            tags = np.zeros_like(copy)
            tags[:, 4:] = 1
            y[arm] = [(copy == winners).astype(int), tags, copy]
        z = report.summarize(y, winners, np.arange(14))
        self.assertTrue(z["primary"] and z["forced"] and z["auxiliary"])
        self.assertTrue(z["passed"]["specific"])
        self.assertEqual(z["exchange"]["modal_exact"]["n"], 42)
        self.assertEqual(z["reverse"]["cases"]["n"], 0)
        self.assertTrue(z["descending"]["free"])
        changed = {a: [1 - x, g, 1 - t] for a, (x, g, t) in y.items()}
        v = report.summarize(changed, winners, np.arange(14))
        self.assertFalse(v["primary"])
        self.assertEqual(v["reverse"]["modal_exact"]["n"], 42)
        self.assertEqual(v["exchange"]["cases"]["n"], 0)
        y["P9L"][1][2, 1, 3] = 1
        y["P15F"][2][0, 0, 4] = -1
        x = report.summarize(y, winners, np.arange(14))["exchange"]
        self.assertEqual(x["cases"]["n"], 42)
        self.assertEqual(x["modal_exact"]["n"], 40)


if __name__ == "__main__":
    unittest.main()
