"""Verify per-comparison decompositions for the two GPQA runners-up."""

import numpy as np
import match
import ppe
from . import champion_cohort as bank, report_repeat as rr
from .package_majority import ROOT


def collect(joint):
    x = ppe.load(bank.ROOT_PPE, "gpqa")[0]
    legal = match.support(x["y"], x["original"])
    key = "joint_gpqa" if joint else "original_gpqa"
    rows, meta = bank.load(key)
    target = meta["order"][1]
    if joint:
        before, _, _, _ = rr.grids("original")
        grid = bank.ref.j.cells(before)
    credits = []
    for i, tab in enumerate(rows):
        v = np.array(legal["main"][i])
        if joint:
            old = legal["wrong"][i]
            idx = np.argmax(v[:, :, None] == old[None, None, :], 2)
            assert np.array_equal(old[idx], v)
            z = grid[i, np.arange(5), idx, target]
        else:
            side = legal["left"][i].astype(bool)
            winner = legal["correct"][i]
            a = np.where(side, winner, v)
            b = np.where(side, v, winner)
            scores = x["scores"][i, :, target]
            z = ((scores[a] > scores[b]) == side).astype(int)
        assert z.shape == (len(tab), 5)
        assert np.array_equal(z.sum(1), tab[:, target])
        credits.append(z)
    return np.concatenate(credits).astype(np.uint8)


if __name__ == "__main__":
    path = ROOT / "positions.npz"
    result = {k: collect(joint) for joint, k in enumerate(["original", "joint"])}
    if not path.exists():
        np.savez_compressed(path, **result)
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == set(result)
        assert all(np.array_equal(f[k], v) for k, v in result.items())
    print("All option positions sum to the source totals.")
