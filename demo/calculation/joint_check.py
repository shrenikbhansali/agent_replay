"""Reconstruct the teaching log counts and recompute all paired effects."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import joint_metrics as m
from triple_audit import audit

BASE = Path(__file__).resolve().parent


def rows(arr):
    for (j, ltr, s, h), n in np.ndenumerate(arr):
        judge = ["x", "y"] if not j else ["y", "x"]
        letters = "AB" if not ltr else "BA"
        student = ["x", "y"] if not s else ["y", "x"]
        yield from [
            dict(
                judge=judge,
                letters=letters,
                student=student,
                chosen=judge[letters.index("AB"[h])],
            )
        ] * n


def run():
    for row in (BASE / "SHA256SUMS").read_text().splitlines():
        sig, file = row.split()
        assert (
            file == Path(file).name
            and sha256((BASE / file).read_bytes()).hexdigest() == sig
        )
    with np.load(BASE / "grades.npz", allow_pickle=False) as z:
        conflict = {k: z[k] for k in m.N}
        full = {k: z[k + "_full"] for k in m.N}
        counts = z["triples"]
    prior = json.loads((BASE / "predictions.json").read_text())
    result = m.report(conflict, full, counts, prior, prior["prior_shared"])
    for fit, j, v in np.ndindex(*counts.shape[:3]):
        a = counts[fit, j, v]
        d = audit(rows(a))
        q = result["inputs"][m.JUDGES[j]]
        assert d["counts_JLSH"] == a.ravel().tolist()
        assert d["balanced"] and d["triple"] == [1, -1, 0][v]
        assert d["letter"] == q["letter"][fit]
        assert d["demonstrated"] == q["imbalances"][fit][v]
    for s, summary in result["primary"].items():
        for e, c in summary.items():
            print(
                s,
                e,
                *(round(c[k]["mean"], 2) for k in m.VIEWS),
                round(c["half"]["mean"], 2),
            )
    print(result["passed"], "of 12 comparisons meet both criteria including three fits")
    return result


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--write", type=Path)
    out = cli.parse_args().write
    report = run()
    if out:
        out.write_text(
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
        )
