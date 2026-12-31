"""Explain missing TACO reference coverage on the same 96 calibration groups."""

import os
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tiebench import sha256_file, hx
from .award_data import WORK, read, store, allowed
from .recognition_registry import REG, records
from .recognition_inputs import SOURCES, PRIVATE
from .recognition_code_screen import candidate
from .recognition_code_check import check, observe


def assess(item):
    cases, refs = item
    if not refs:
        return "no_reference"
    trial = check(item)
    if trial["first_pass"]:
        return "passed"
    cause = Counter()
    for program in refs[:12]:
        cause.update(observe(program, cases, False))
    cause.pop("match", None)
    return (cause.most_common(1) or [("unknown", 0)])[0][0]


def main():
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    order = read(WORK / "restricted/taco-order.json")
    report = read(WORK / "taco-support.json")
    assert (
        hx(order) == report["order"]
        and sha256_file(REG / "map.json") == report["registry"]
    )
    wanted = set(order[:96])
    idx = {
        (r["file"], int(r["index"])): r
        for r in read(REG / "map.json")
        if r["domain"] == "TACO" and r["split"] == "train"
    }
    selected = {}
    present = Counter()
    digests = read(PRIVATE / "sources.json")
    for f in sorted((SOURCES / "TACO/ALL").glob("train-*.parquet")):
        assert sha256_file(f) == digests[str(f.relative_to(SOURCES))]
        for i, r in enumerate(
            records(f, ["question", "input_output", "starter_code", "solutions"])
        ):
            m = idx[f.name, i]
            if not allowed(m) or set(m["membership"]) != {"TACO-train"}:
                continue
            r["starter_code"] = r["starter_code"] or ""
            item = candidate(r)
            if isinstance(item, str):
                continue
            g = m["group"]
            if g not in wanted:
                if g in present:
                    continue
                present[g] = 1 + int(bool(item[1]))
            else:
                selected.setdefault(g, item)
    assert len(present) == report["untouched"] and len(selected) == 96
    with ThreadPoolExecutor(4) as pool:
        reasons = Counter(pool.map(assess, selected.values()))
    out = dict(
        parent=sha256_file(WORK / "taco-support.json"),
        source=sha256_file(Path(__file__)),
        calibration=dict(reasons),
        other_groups_with_refs=sum(x == 2 for x in present.values()),
    )
    store(WORK / "taco-check.json", out)
    print(out)


if __name__ == "__main__":
    main()
