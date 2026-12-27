"""Construct two analytical examples with identical data except for reader behavior."""

import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from v4.audit import COLUMNS, TRIAL, readout


def example(reverse=False):
    bank = {}
    oracle = {}
    for k, service in enumerate(("one", "two")):
        use_first = bool(k) == reverse
        bank[service] = {}
        oracle[service] = {}
        for i in range(100):
            x, y = int(i % 2 == 1), int(i % 4 < 2)
            z = int(x or i % 10 in (0, 2))
            uid = f"q{i:03d}"
            bank[service][uid] = [x, z, y, x if use_first else y, y if use_first else x]
            oracle[service][uid] = [z if use_first else y, y if use_first else z]
    return bank, oracle


def generate(folder, name, reverse):
    bank, oracle = example(reverse)
    _, keys = readout(bank, budget=32, seed=19)
    with (folder / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for group, rows in bank.items():
            w.writerows([group, u, *r] for u, r in rows.items())
    with (folder / (name + "_trial.csv")).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(TRIAL)
        w.writerows([g, u, *oracle[g][u]] for g, u in keys)


if __name__ == "__main__":
    generate(Path(__file__).parent, "history_a", False)
    generate(Path(__file__).parent, "history_b", True)
