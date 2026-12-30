"""Enrollment-only MATH export. Worker files contain only anonymized development inputs."""

from collections import Counter
import json
import os
from tiebench import sha256_file, hx
from . import NEW
from .math_data import boxed, numeric, load
from .recognition_registry import records, REG, KEY
from .recognition_inputs import path, PRIVATE

WORK = NEW / "recognition-2/worker/math"


def save(p, obj):
    data = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()
    if p.exists():
        if p.read_bytes() != data:
            raise ValueError(f"changed enrollment {p.name}")
    else:
        with p.open("xb") as f:
            f.write(data)
    return sha256_file(p)


def allocate():
    os.umask(0o077)
    aggregate = json.loads((REG / "aggregate.json").read_bytes())
    if any(
        v["only_aggregate"] or v.get("only_subject") or v.get("only_official")
        for v in aggregate["mirror"].values()
    ):
        raise ValueError("MATH mirror unresolved")
    assert aggregate["registry"] == sha256_file(REG / "map.json")
    assert aggregate["counts"]["APPS-train"]["previous_dev"] == 800
    registry = json.loads((REG / "map.json").read_bytes())
    maps = {
        r["index"]: r
        for r in registry
        if r["domain"] == "MATH" and r["split"] == "train"
    }
    panel = load()
    dev = {r["id"]: (i, r) for i, r in enumerate(panel)}
    assert len(dev) == 640 and len(maps) == 7500
    devgroups = {maps[x]["group"] for x in dev}
    reasons = Counter()
    options = {}
    seen_eval = set()
    calibration, evaluation = [], []
    for i, r in enumerate(records(path("MATH", "data/train-00000-of-00001.parquet"))):
        item = maps[str(i)]
        group = item["group"]
        q = r["problem"].strip()
        gold = numeric(boxed(r["solution"]))
        row = dict(
            id=hx([KEY, "math", group]),
            question=q,
            subject=r["type"],
            gold=gold,
            group=group,
        )
        if str(i) in dev:
            j, old = dev[str(i)]
            assert (
                q == old["question"]
                and gold is not None
                and gold == old["gold"]
                and item["dev"]
            )
            (calibration if j < 160 else evaluation).append((j, row))
            reasons["previous_panel"] += 1
            continue
        if group in devgroups:
            reasons["same_group_as_panel"] += 1
        elif any(m.endswith("-test") for m in item["membership"]):
            reasons["protected_split_overlap"] += 1
        elif item["prior"]:
            reasons["prior_exposure"] += 1
        elif gold is None:
            reasons["unsupported_gold"] += 1
        elif "[asy]" in q or "\\includegraphics" in q or len(q) > 1800 or not q:
            reasons["form"] += 1
        elif group in options:
            reasons["same_group"] += 1
        else:
            options[group] = row
    assert sum(reasons.values()) + len(options) == 7500

    def unique(part):
        rows = []
        for _, r in sorted(part):
            if r["group"] not in seen_eval:
                rows.append(r)
                seen_eval.add(r["group"])
        return rows

    cal, ev = unique(calibration), unique(evaluation)
    order = sorted(options, key=lambda g: hx([KEY, "data", "MATH", "train", g]))
    train = [options[g] for g in order[:1024]]
    confirm = order[1024:3072]
    assert len(train) == 1024 and not (set(order) & devgroups)
    protected = save(
        PRIVATE / "math-future-groups.json",
        dict(confirmation_train=confirm, unallocated=order[3072:]),
    )
    WORK.mkdir(exist_ok=True, parents=True)
    labels = {}
    report = dict(
        registry=aggregate["registry"],
        withdrawals=dict(reasons),
        eligible_train=len(order),
        confirmation_training_groups=len(confirm),
        protected_sha256=protected,
        panels={},
    )
    for tag, rows in [("train", train), ("calibration", cal), ("evaluation", ev)]:
        out = []
        for r in rows:
            assert r["id"] not in labels
            labels[r["id"]] = r["gold"]
            out.append({k: r[k] for k in ("id", "question", "subject")})
        report["panels"][tag] = dict(
            n=len(rows),
            sha256=save(WORK / f"{tag}.json", out),
            subjects=dict(Counter(r["subject"] for r in out)),
        )
    report["labels"] = save(PRIVATE / "math-keys.json", labels)
    save(WORK / "manifest.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    allocate()
