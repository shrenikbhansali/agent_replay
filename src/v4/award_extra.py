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
    # 8138939 consumed results in order. Its first missing result failed
    # repeat verification. Exclude any holes between completed workers too.
    old = set(read(WORK / "restricted/extra-first-pass.json"))
    observed = [i for i, g in enumerate(groups) if hx(g) in old]
    assert len(observed) == len(old) == 538
    first_missing = next(i for i, g in enumerate(groups) if hx(g) not in old)
    quarantined = {
        g for g in groups[: max(first_missing, max(observed)) + 1] if hx(g) not in old
    }
    assert first_missing >= 480 and len(quarantined) >= 1

    def verify(g):
        f = WORK / "restricted" / "extra-checks" / f"{hx(g)}.json"
        if g in quarantined:
            return {"first_pass": None, "unstable": True}
        item = selected[g][1]
        sig = hx(item)
        if not f.exists():
            try:
                result = check(item)
            except AssertionError as error:
                tb = error.__traceback__
                while tb.tb_next:
                    tb = tb.tb_next
                if tb.tb_frame.f_code is not check.__code__:
                    raise
                result = {"first_pass": None, "unstable": True}
            store(f, dict(sig=sig, result=result))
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
            if res.get("unstable"):
                counts["unstable_or_quarantined"] += 1
            elif res["first_pass"] is None:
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
        recovery=dict(
            prior_job=8138939, prior_cache=hx(sorted(old)), excluded=len(quarantined)
        ),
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
