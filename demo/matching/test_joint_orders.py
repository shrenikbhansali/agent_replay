"""Legal opponent changes for joint scores, including a repeated slot."""

from itertools import product
import unittest
import numpy as np
import joint_orders as joint


class Joint(unittest.TestCase):
    def setUp(self):
        self.slots = dict(
            y=np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]] * 2, bool),
            original=np.array(
                [
                    [[0, 5], [1, 6], [2, 7], [8, 3], [9, 4]],
                    [[0, 5], [1, 5], [2, 7], [8, 3], [8, 3]],
                ]
            ),
        )
        rng = np.random.default_rng(99)
        self.grid = rng.integers(0, 3, (2, 5, 5, 2, 4)) / 2
        self.grid[1, :, 0] = self.grid[1, :, 1]
        self.grid[1, :, 3] = self.grid[1, :, 4]
        self.grid[1, 3, :] = self.grid[1, 4, :]

    def test_repeated(self):
        rows = joint.pack(self.slots, self.grid)
        self.assertEqual([len(z) for z, _, _ in rows], [12, 3])
        _, b = joint.merge([rows])
        self.assertEqual(b["den"], 40)
        nominal = sum(x[o] for x, o, c in rows)
        loc = np.arange(5)
        np.testing.assert_array_equal(
            nominal, 2 * self.grid[:, loc, loc].sum((0, 1, 2))
        )
        wrong = self.grid.copy()
        wrong[1, 0, 0, 0, 0] = 0.5 if wrong[1, 0, 0, 0, 0] != 0.5 else 0
        with self.assertRaises(AssertionError):
            joint.pack(self.slots, wrong)

    def test_common_winner(self):
        rows = joint.pack(self.slots, self.grid)
        result, _ = joint.summary(list("abcd"), [rows])
        tally = [a + b for a, b in product(rows[0][0], rows[1][0])]
        for j, info in enumerate(result["targets"]):
            actual = max(int(z[j] - np.delete(z, j).max()) for z in tally)
            self.assertTrue(info["best"]["margin"] <= actual <= info["upper"])
            if info["status"] != "unresolved":
                self.assertEqual(info["status"] == "winner", actual > 0)


if __name__ == "__main__":
    unittest.main()
