import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from v4.audit import _read, readout, COLUMNS, TRIAL

ROOT = Path(__file__).resolve().parents[1] / "demo/upgrade"


class TestCLI(unittest.TestCase):
    def test_theorem(self):
        pooled, digests = [], []
        for k, expected in (("a", 10), ("b", -10)):
            bank = _read(ROOT / f"history_{k}.csv", COLUMNS)
            obs = _read(ROOT / f"history_{k}_trial.csv", TRIAL)
            out, keys = readout(bank, budget=32, seed=19, observed=obs)
            self.assertEqual(len(keys), 64)
            self.assertEqual(out["services"]["one"]["old_accuracy_pct"], [50, 50])
            ct = out["allocation"]["contrasts"]
            self.assertEqual(ct["conditioned_gain_pp"], [expected, -expected])
            self.assertEqual(ct["pooled_gain_pp"], [0, 0])
            self.assertTrue(np.allclose(ct["adjusted"]["gain_pp"], [expected, -expected]))
            pooled.append(out["pooled_rates"])
            digests.append(out["population_sha256"])
        self.assertEqual(pooled[0], pooled[1])
        self.assertNotEqual(digests[0], digests[1])

    def test_sampling_and_grade_errors(self):
        bank = _read(ROOT / "history_a.csv", COLUMNS)
        obs = _read(ROOT / "history_a_trial.csv", TRIAL)
        with self.assertRaises(ValueError):
            readout(bank, budget=32, seed=111, observed=obs)
        with self.assertRaises(ValueError):
            readout(bank, budget=101)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            for row in (
                ["a", "b", 0, 1, 1, 2, 0],
                ["a", "=1+2", 0, 0, 0, 0, 0],
                ["a", "b", 1, 1, 1, 1],
            ):
                with path.open("w") as fh:
                    csv.writer(fh).writerows([COLUMNS, row])
                with self.assertRaises(ValueError):
                    _read(path, COLUMNS)

    def test_input_order(self):
        bank = _read(ROOT / "history_a.csv", COLUMNS)
        shuffled = {k: dict(reversed(list(v.items()))) for k, v in reversed(list(bank.items()))}
        self.assertEqual(readout(bank, budget=11, seed=777), readout(shuffled, budget=11, seed=777))
