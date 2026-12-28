from collections import Counter
from fractions import Fraction as Q
from itertools import product
import unittest

from design_check import distribution, run
import file_audit


class Design(unittest.TestCase):
    def test_levels(self):
        # Enumerate the announcement, including duplicated score vectors.
        sample = [
            [[5, 1], [2, 1], [1, 3]],
            [[2, 0], [0, 1]],
            [[4, 0], [4, 0], [2, 2]],
            [[1, 1], [3, 0], [3, 0]],
        ]
        trials = 0
        reject = 0
        alpha = Q(2, 5)
        for chosen in product(*(range(len(o)) for o in sample)):
            x = dict(
                names=["model1", "model2"],
                rows=[dict(chosen=i, scores=r) for i, r in zip(chosen, sample)],
            )
            out = run(x, alpha)
            trials += 1
            reject += int(bool(out["flagged"]))
            if not out["flagged"] and out["passing_strict_leader"]:
                lead = out["passing_strict_leader"]
                assert lead == "model1"
                self.assertGreater(
                    out["models"]["model1"]["total"], out["models"]["model2"]["total"]
                )
        self.assertGreater(reject, 0)
        self.assertLessEqual(Q(reject, trials), alpha)

    def test_tie(self):
        row = dict(scores=[[1, 1], [2, 2]], chosen=0)
        out = run(dict(names=["a", "b"], rows=[row]))
        self.assertEqual(out["strict_overtake_bound_ceiling_1e12"], 0)
        self.assertEqual(out["loss_of_strict_first_bound_ceiling_1e12"], 10**12)
        self.assertIsNone(out["passing_strict_leader"])

    def test_zero_support(self):
        for z in ([1, 3, 10, 4, 1, 2], [1, -3, 4, 7, 9]):
            sides = [z, [0, 1, 0], [-1, 1], [2, 4]]
            expected = Counter(map(sum, product(*sides)))
            self.assertEqual(expected, distribution(sides))
            observed = file_audit.law(sides)
            for k, n in observed.items():
                self.assertEqual(
                    Q(n, sum(observed.values())), Q(expected[k], sum(expected.values()))
                )

    def test_wrong(self):
        for pair in [[1], [1, 2.0], [True, 0]]:
            with self.assertRaises(ValueError):
                run(dict(names=["a", "b"], rows=[dict(scores=[pair], chosen=0)]))
        with self.assertRaises(ValueError):
            run(dict(names=["a", "a"], rows=[]))

    def test_discrete_threshold(self):
        # Tail mass exactly 1/(40*2) is outside the accepted band.
        d = {1: 1, 2: 78, 4: 1}
        self.assertEqual(file_audit.cutoffs(d, 2), (2, 2, Q(1, 80), Q(1, 80)))
        x = dict(
            names=["a", "b"],
            rows=[dict(scores=[[1, 0]] + [[2, 0]] * 78 + [[4, 0]], chosen=79)],
        )
        self.assertTrue(run(x)["models"]["a"]["flag"])
        self.assertFalse(run(x, comparisons=3)["models"]["a"]["flag"])


if __name__ == "__main__":
    unittest.main()
