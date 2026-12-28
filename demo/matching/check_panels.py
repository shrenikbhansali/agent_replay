"""Run the general design-check CLI functions on all panels and compare exact bands."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from pathlib import Path
import json

from design_check import panel, run


def compute(work):
    k, inputs = work
    p = panel(inputs, k)
    answer = {
        label: run(p, comparisons=m, paired=m is None)
        for label, m in [("panel", None), ("all", 95)]
    }
    return k, answer


def validate(key, values, source):
    for label, entry in values.items():
        ref = source["panels"][key]["rates"][label]
        assert len(entry["flagged"]) == ref["actual"]
        assert (
            ref["alpha"][0]
            <= entry["family_flag_bound_ceiling_1e12"] * 1000
            <= ref["alpha"][1] + 1000
        )
        for calc, earlier in zip(entry["models"].values(), ref["cells"], strict=True):
            assert calc["total"] == earlier["observed"]
            assert calc["flag"] == earlier["flagged"]
            for endpoint in ("lo", "hi"):
                assert calc[endpoint] == earlier[endpoint]
        if entry["passing_strict_leader"]:
            assert entry["passing_gap_lower"] > 0
        assert entry["family_flag_bound_ceiling_1e12"] <= Q(entry["alpha"]) * 10**12


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    reference = json.loads(a.reference.read_text())
    jobs = [(k, a.root) for k in reference["panels"]]
    assert len(jobs) == 12
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        results = dict(ex.map(compute, jobs))
    for k, v in results.items():
        validate(k, v, reference)
        print(
            k,
            v["panel"]["passing_gap_lower"],
            v["all"]["passing_gap_lower"],
            v["panel"]["loss_of_strict_first_bound_ceiling_1e12"],
        )
    if a.save:
        if not a.save.exists():
            a.save.write_text(json.dumps(results, indent=2) + "\n")
        assert json.loads(a.save.read_bytes()) == results
