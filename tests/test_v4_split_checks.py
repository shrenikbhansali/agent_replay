import unittest
import numpy as np

from tiebench.versions import index, role
from v4.split_checks import coupled, masks


class TestOverlap(unittest.TestCase):
    def test_exclusion(self):
        pairs = [
            ("a", "b"),
            ("b", "a"),
            ("a", "z"),
            ("a", "y"),
            ("b", "z"),
            ("z", "b"),
            ("z", "y"),
            ("a", "a"),
        ]
        train = index([(i, *x) for i, x in enumerate(pairs)])
        rows = [role((i, "a", "b"), train) for i in range(len(pairs) + 1)]
        rows[3]["training_tie"] = True
        flags = masks(rows, np.arange(len(rows)) % 2 == 0)

        def ids(key):
            return np.flatnonzero(flags[key]).tolist()

        self.assertEqual(ids("no_ordered"), list(range(1, 9)))
        self.assertEqual(ids("no_pair"), list(range(2, 9)))
        self.assertEqual(ids("winner"), [2, 3])
        self.assertEqual(ids("winner_strict"), [2])
        self.assertEqual(ids("winner_uncut"), [3])
        self.assertEqual(ids("absent"), [8])
        self.assertEqual(ids("other"), [4, 5, 6, 7])

    def test_paired_difference(self):
        old = {i: (-1) ** i * 100 for i in range(84)}
        new = {i: v - 10 for i, v in old.items()}
        result = coupled(old, new, 128)
        self.assertEqual(result["shared"], 84)
        self.assertAlmostEqual(result["revised_minus_original"], -10)
        np.testing.assert_allclose(result["ci95"], [-10, -10])
        del old[0]
        new[84] = 90
        report = coupled(old, new, 1024)
        self.assertEqual(report["n"], 85)
        self.assertEqual(report["shared"], 83)
        self.assertLess(*report["ci95"])
        self.assertAlmostEqual(
            report["revised_minus_original"],
            np.mean(list(new.values())) - np.mean(list(old.values())),
        )
        self.assertEqual(coupled(old, {}), {"n": 83})


if __name__ == "__main__":
    unittest.main()
