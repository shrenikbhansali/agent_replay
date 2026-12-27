"""Replay single-pass calibration and second-pass budgets on the tracked public-list study."""

import argparse
import numpy as np
from tiebench import sha256_file, load_json, save_json
from tiebench import second_pass as sp
from . import ROOT
from . import report_display as visible
from .report_symmetry import PLAN, OUT

FIELDS = ("accuracy", "disagreement", "sensitivity", "rescore")
ROUNDS = 32
CAL = 32


def run(check=False):
    assert sha256_file(ROOT / "prereg/v4_replicated_effect.md") == PLAN
    assert (
        sha256_file(visible.__file__)
        == "599458a374d4583a0d11d0b9c97f85ba6a6868df42bf3cfa1e880bfefbfdf501"
    )
    grids = {}
    source = load_json(visible.OUT)
    for scale, key, r in visible.read():
        y = np.stack([r[a] for a in ("first", "last")])
        grids.setdefault((scale, y.shape[2]), {})[key] = y
    panels = {}
    for (scale, n), entries in grids.items():
        margins = np.stack(list(entries.values()))
        record = sp.panel(margins, sp.partitions(n, ROUNDS, CAL))
        for j, key in enumerate(entries):
            base = source["grid"][scale][key]["exact"]["within"]
            prev = [base[a]["pooled"] for a in ("first", "last")]
            x = record["raw/distance"][:, j].mean(2)
            for k, i, f in (("raw", 0, 0), ("average", -1, 0)):
                np.testing.assert_allclose(x[i, :, f] * 100, [t[k] for t in prev], atol=1e-10, rtol=0)
            panels.setdefault(scale, {})[key] = {k: v[:, j].tolist() for k, v in record.items()}
    summaries = {}
    for scale, tab in panels.items():
        assert len(tab) == 8
        means = {
            k: np.stack([v[k] for v in tab.values()]).mean((0, 2, 3)) for k in next(iter(tab.values()))
        }
        summaries[scale] = {k: v.tolist() for k, v in means.items()}
        for k, v in means.items():
            print(scale, k, " ".join(f"{r[0]*100:.2f}/{r[1]*100:.2f}" for r in v))
    out = dict(
        hashes=dict(
            plan=PLAN,
            source=visible.DATA,
            baseline=sha256_file(visible.OUT),
            core=sha256_file(sp.__file__),
            implementation=sha256_file(__file__),
        ),
        seeds=list(visible.SEEDS),
        arms=["first", "last"],
        budgets=list(sp.BUDGETS),
        fields=list(FIELDS),
        calibration=CAL,
        rotations=ROUNDS,
        panels=panels,
        summary=summaries,
    )
    path = OUT / "budget.json"
    if check or path.is_file():
        assert load_json(path) == out
    else:
        save_json(path, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
