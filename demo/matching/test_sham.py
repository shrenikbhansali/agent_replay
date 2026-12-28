from itertools import product
import unittest
import numpy as np
import committee
import sham


class ControlTests(unittest.TestCase):
    def test_integer_program_vs_exhaustive(self):
        rng = np.random.default_rng(301)
        x = np.arange(10)
        y = np.tile(x < 5, (3, 1))
        pairs = np.tile(np.stack([x[:5], x[5:]], axis=-1), (3, 1, 1))
        pairs[:, :2] = pairs[:, :2, ::-1]
        s = rng.integers(0, 3, size=(3, 10, 13))
        s[:, :, 3:] = s[:, :, 0:1]
        z = dict(scores=s, y=y, original=pairs)
        text = [("", ["solution " + str(j) for j in x])] * 3
        rows = committee.bank("gpqa", z, text)
        p = {k: committee.build(rows, "gpqa", k)["calibrated"] for k in committee.RULES}
        trial = sham.Trial("gpqa", z, rows, p)
        for k in committee.RULES:
            change = trial.solve(k, 11)
            result = trial.verify(change)
            self.assertIsNotNone(result)
            objective = trial.objective(k, 11)
            self.assertTrue(np.array_equal(objective, trial.objective(k, 11)))
            self.assertFalse(np.array_equal(objective, trial.objective(k, 12)))
            best = max(
                int(objective[trial.start + sel].sum())
                for sel in product(*[range(len(z["ref"])) for z in rows])
                if np.array_equal(
                    trial.columns[trial.start + sel].sum(0), trial.edits[k]
                )
            )
            self.assertEqual(change["value"], best)
            with self.assertRaises(AssertionError):
                trial.verify(dict(change, value=best + 1))
