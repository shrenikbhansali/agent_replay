"""Find GPQA switches. The verifier needs neither this search code nor SciPy."""

import argparse
from pathlib import Path
import os

import numpy as np

import audit_gpqa
import bands
import champion
import match
import ppe


def recover(store, path, seconds, download=False):
    if path.exists():
        raise FileExistsError("Use a fresh private witness file")
    ppe.cache(store, ("gpqa",), download=download)
    data, meta = ppe.load(store, "gpqa")
    roster, task = champion.problem(store, "gpqa", "official")
    assert roster == meta["models"][:13] and task["den"] == 2560
    support = match.support(data["y"], data["original"])["main"]
    rows = audit_gpqa.prepare(data)
    for i, ((_, bad, _, table), vecs) in enumerate(zip(rows, support, strict=True)):
        assert vecs == list(table)
        assert np.array_equal(task["p"][task["original"][i]], table[bad])
        assert np.array_equal(
            np.array(list(table.values())), task["p"][task["rows"] == i]
        )
    print("Two enumerators agree on every legal vector and every score", flush=True)
    system = bands.system(task)
    bases, changes = [], []
    for leader in range(len(roster)):
        status, witness = bands.seek(system, (leader,), 1, 128, seconds)
        if witness is None:
            raise RuntimeError(
                f"No witness returned for {leader}. Status {status}. Try a longer --seconds."
            )
        low, high, owner = witness
        base = np.array([support[i][j] for i, j in enumerate(low)], np.int64)
        switches = np.array(
            [[i, t, *support[i][high[i]]] for i, t in enumerate(owner) if t >= 0],
            np.int64,
        )
        print(audit_gpqa.check(rows, leader, base, switches), flush=True)
        bases.append(base)
        changes.append(switches)
    with path.open("xb") as f:
        np.savez_compressed(f, base=np.stack(bases), switches=np.stack(changes))
    print("Saved 13 witnesses locally. Use audit_gpqa.py for a separate check.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--download", action="store_true")
    recover(**vars(p.parse_args()))
