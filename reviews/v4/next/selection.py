"""Audit paired teacher masks using archived training inputs only."""

from pathlib import Path
import numpy as np
from tiebench import load_json, sha256_file, save_json
from v4 import signed_advice as a


def audit():
    pool = a.d.load("o37")[0]["sole"]
    cases = [(str(u), int(bool(targets[1]))) for u, targets, _ in pool]
    assert len(cases) == 1773
    rows = []
    sources = {}
    for teacher in ("o332", "ms24"):
        mask = a.mask(teacher)
        # States 0 neither passes, 1 helpful only, 2 misleading only, 3 both.
        x = np.array(
            [
                [
                    int(mask[u][i, j, k ^ i ^ j])
                    + 2 * int(mask[u][i, j, 1 ^ k ^ i ^ j])
                    for i, j in a.d.DISPLAYS
                ]
                for u, k in cases
            ]
        )
        agg = load_json(a.d.gate.path(teacher))["aggregate"]["metrics"]
        assert np.isclose((x & 1).sum() / x.size * 100, agg["correct_endorsed"]["pp"])
        assert np.isclose((x >> 1).sum() / x.size * 100, agg["wrong_endorsed"]["pp"])
        sources[teacher] = sha256_file(a.d.gate.path(teacher))
        rows.append(x)
    matrix = np.bincount((4 * rows[0] + rows[1]).ravel(), minlength=16).reshape(4, 4)
    panels = {}
    for i, j in [(1, 2), (2, 1), (3, 3)]:
        match = (rows[0] == i) & (rows[1] == j)
        options = {}
        for u, (uid, k) in enumerate(cases):
            choices = {
                a.cell(k, *a.d.DISPLAYS[idx]) for idx in range(4) if match[u, idx]
            }
            if choices:
                options[uid] = choices
        # With four cells, the capacity of each subset binds the common quota.
        bounds = {
            m: sum(any(m & (1 << cell) for cell in cells) for cells in options.values())
            // m.bit_count()
            for m in range(1, 16)
        }
        quota = min(bounds.values())
        if quota:
            a.match(options, 270201, quota)
        panels[f"{i}{j}"] = dict(
            displays=int(match.sum()),
            questions=len(options),
            cell_support=[sum(c in z for z in options.values()) for c in range(4)],
            max_equal_per_cell=quota,
        )
    return dict(
        files=sources,
        program=sha256_file(__file__),
        matrix=matrix.tolist(),
        support=panels,
    )


if __name__ == "__main__":
    x = audit()
    print(x)
    path = Path(__file__).with_name("selection.json")
    if not path.exists():
        save_json(path, x)
    assert x == load_json(path)
