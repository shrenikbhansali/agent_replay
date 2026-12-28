"""Aggregate only the combinatorial counts used by the FP16 optimizer check."""

import sys
import numpy as np
from tiebench import load_json
from .order_bench import record
from .regrade_report import options, B
from . import REPORT
from loss_range import hist, certify
from tight import merge


def run(check):
    old, new, g, a, info = options("gpqa", "replay")
    base = REPORT / "matching" / "regrade"
    guards = load_json(base / "margin" / "gpqa_replay.json")
    audit = load_json(base / "audit" / "gpqa_replay.json")
    assert (
        a == 1
        and B == 10
        and audit["summary"]["adverse"] == info["changes"]["preference_changes"]
    )
    aggregates = {}
    certs = {}
    for key, v, w in [("rows", old, new), ("questions", merge(old, g), merge(new, g))]:
        counts = hist(v, w)
        assert sorted(counts.values()) == sorted(audit[key]["structure"])
        assert all(np.array_equal(x[:, 1], y[:, 1]) for x, y in zip(v, w, strict=True))
        aggregates[key] = counts
        z = certify(v, counts)
        assert (
            z["outer"]
            == guards[key]["results"]["1"]["tests"]["1"]["upper"]
            == audit[key]["1"]["strict_upper"]
        )
        certs[key] = z
        print(
            key,
            z["sharp"],
            z["minimum"],
            z["maximum"],
            z["outer"],
            z["forced"],
            z["proportional"],
            flush=True,
        )
        print(
            z["cert"]["capacity"], z["cert"]["width"], z["cert"]["surplus"], flush=True
        )
    record(base / "counts.json", aggregates, check)
    record(base / "range.json", certs, check)


if __name__ == "__main__":
    run("--check" in sys.argv)
