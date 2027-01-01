"""Retrospective cross-fit comparison using the original paired grade parser."""

from pathlib import Path
import sys
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "correct"))
import paired as p


def export(reader):
    report = p.load_json(
        H.parents[1] / "results/v4/award" / f"suggest-{reader}-o332.json"
    )
    _, _, ref, conflicts, selected = p.sr.context(reader)
    assert p.hx(ref) == report["pack"]
    out = {}
    for arm in ("keep", "redraw", "remove"):
        rows = [
            p.load(reader, s, arm, ref, conflicts, selected, report["jobs"][arm][i])
            for i, s in enumerate(p.d.SEEDS)
        ]
        for task in p.d.TASKS:
            out[arm + "_" + task] = np.stack([a[task][0] for a in rows]).astype(np.int8)
    np.savez_compressed(H / "build/recovery" / f"displays_{reader}.npz", **out)


if __name__ == "__main__":
    export(sys.argv[1])
