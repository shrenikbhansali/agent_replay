"""Size a disjoint code bank. Exclude all APPS links and any test membership."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
from tiebench import sha256_file, hx
from .award_data import read, store, WORK, allowed
from .recognition_registry import REG, records
from .recognition_inputs import SOURCES, PRIVATE
from .recognition_code_screen import candidate
from .recognition_code_check import check


def main():
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    files = sorted((SOURCES / "TACO/ALL").glob("train-*.parquet"))
    sources = read(PRIVATE / "sources.json")
    assert len(files) == 9
    assert sha256_file(REG / "map.json") == read(REG / "aggregate.json")["registry"]
    idx = {
        (r["file"], int(r["index"])): r
        for r in read(REG / "map.json")
        if r["domain"] == "TACO" and r["split"] == "train"
    }
    assert len(idx) == 25443
    parts = Counter()
    items = {}
    for f in files:
        assert sha256_file(f) == sources[str(f.relative_to(SOURCES))]
        for i, r in enumerate(
            records(f, ["question", "input_output", "starter_code", "solutions"])
        ):
            m = idx[f.name, i]
            if not allowed(m) or set(m["membership"]) != {"TACO-train"}:
                parts["prior_or_linked"] += 1
                continue
            r["starter_code"] = r["starter_code"] or ""
            result = candidate(r)
            if isinstance(result, str):
                parts[result] += 1
                continue
            if m["group"] in items:
                parts["same_group"] += 1
                continue
            items[m["group"]] = result
    assert len(items) + sum(parts.values()) == len(idx)
    order = sorted(items, key=lambda g: hx(["award-taco-dev", g]))
    # No scoring on reserved candidates outside a small calibration panel.
    with ThreadPoolExecutor(4) as pool:
        trials = list(pool.map(check, [items[g] for g in order[:96]]))
    report = dict(
        source=sha256_file(Path(__file__)),
        registry=sha256_file(REG / "map.json"),
        excluded=dict(parts),
        support=len(items),
        calibration=len(trials),
        reproduced=sum(r["first_pass"] is not None for r in trials),
        untouched=len(items) - len(trials),
        order=hx(order),
    )
    store(WORK / "restricted/taco-order.json", order)
    store(WORK / "taco-support.json", report)
    print(report)


if __name__ == "__main__":
    main()
