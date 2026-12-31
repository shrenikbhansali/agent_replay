"""Expand validation on disjoint standard-input TACO training groups, never test."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
from tiebench import sha256_file, hx
from .award_data import WORK, read, store, allowed
from .recognition_registry import REG, records
from .recognition_inputs import SOURCES, PRIVATE
from .recognition_code_screen import candidate
from .recognition_code_check import check
from . import ROOT

LOCK = ROOT / "prereg/v4_award_mixed.md"


def main():
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    order = read(WORK / "restricted/taco-order.json")
    prior = read(WORK / "taco-support.json")
    assert (
        hx(order) == prior["order"]
        and sha256_file(REG / "map.json") == prior["registry"]
    )
    wanted = set(order[96:])
    idx = {
        (r["file"], int(r["index"])): r
        for r in read(REG / "map.json")
        if r["domain"] == "TACO" and r["split"] == "train"
    }
    selected = {}
    digests = read(PRIVATE / "sources.json")
    for f in sorted((SOURCES / "TACO/ALL").glob("train-*.parquet")):
        assert sha256_file(f) == digests[str(f.relative_to(SOURCES))]
        for i, r in enumerate(
            records(f, ["question", "input_output", "starter_code", "solutions"])
        ):
            m = idx[f.name, i]
            g = m["group"]
            if (
                g not in wanted
                or g in selected
                or not allowed(m)
                or set(m["membership"]) != {"TACO-train"}
            ):
                continue
            r["starter_code"] = r["starter_code"] or ""
            item = candidate(r)
            if not isinstance(item, str):
                selected[g] = (r["question"].strip(), item)
    assert set(selected) == wanted
    ids = [g for g in order[96:] if selected[g][1][1]]
    assert len(ids) == read(WORK / "taco-check.json")["other_groups_with_refs"]
    groups = ids[:1536]

    def verify(g):
        f = WORK / "restricted" / "extra-checks" / f"{hx(g)}.json"
        item = selected[g][1]
        sig = hx(item)
        if not f.exists():
            store(f, dict(sig=sig, result=check(item)))
        obj = read(f)
        assert obj["sig"] == sig
        return obj["result"]

    rows = []
    keys = {}
    counts = Counter()
    with ThreadPoolExecutor(5) as pool:
        for j, res in enumerate(pool.map(verify, groups)):
            g = groups[j]
            q, (cases, _) = selected[g]
            if res["first_pass"] is None:
                counts["not_reproduced"] += 1
            elif len(cases) < 3:
                counts["too_few_hidden"] += 1
            elif len(rows) >= 768:
                counts["extra_eligible"] += 1
            else:
                uid = hx(["award-taco", g])
                rows.append(
                    dict(
                        id=uid,
                        question=q,
                        part="train" if len(rows) < 384 else "screen",
                    )
                )
                keys[uid] = cases
                counts["enrolled"] += 1
            if (j + 1) % 80 == 0:
                print(j + 1, counts, flush=True)
    assert sum(counts.values()) == 1536 and len(keys) == len(rows)
    data = dict(
        source=sha256_file(Path(__file__)),
        plan=sha256_file(LOCK),
        screened=len(groups),
        counts=dict(counts),
        release=len(rows) == 768,
        order=hx(groups),
        remaining_with_references=len(ids) - len(groups),
        worker=store(WORK / "worker/taco.json", rows),
        keys=store(WORK / "restricted/taco.json", keys),
    )
    store(WORK / "taco.json", data)
    print(data)


if __name__ == "__main__":
    main()
