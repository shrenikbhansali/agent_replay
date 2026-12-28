"""Collect the independently launched fresh certificate reconstructions."""

import argparse
import json
from pathlib import Path

from tiebench import load_json, save_json, sha256_file
from . import refresh_data as settings
import audit_joint as au


def snapshot(root, source, tag, jobs):
    report = dict(
        package=sha256_file(root / "paper/matching/supplement.zip"),
        audit=sha256_file(au.__file__),
        finder=sha256_file(Path(au.__file__).with_name("find_joint.py")),
        collector=sha256_file(__file__),
        source="frozen A/B grids; fresh independent integral search",
        commands={},
        orders=0,
    )
    for task in au.TARGETS:
        for rule, target in au.TARGETS[task].items():
            key = task + "_" + rule
            merged = {}
            outputs = {}
            for shard in range(6):
                f = source / f"{tag}_{key}_{shard}.json"
                obj = load_json(f)
                assert obj["task"] == task and obj["rule"] == rule
                part = {int(k): v for k, v in obj["checks"].items()}
                assert set(part) == set(range(shard, 720, 6)) and not (
                    set(merged) & set(part)
                )
                merged.update(part)
                name = f"full-{tag}-{task}-{rule}-{shard}"
                job = jobs[name]
                lines = (root / f"logs/v4/{name}-{job}.log").read_text().splitlines()
                assert all(
                    x in lines for x in ["found 120", "excluded 0", "unresolved 0"]
                )
                outputs[str(shard)] = dict(job=job, receipt=sha256_file(f))
            assert sorted(merged) == list(range(720))
            values = []
            upper = []
            for z in merged.values():
                assert (
                    z["result"] == "found"
                    and len(z["gaps"]) == 5
                    and min(z["gaps"]) >= 1
                )
                objective = z["gaps"][0] if rule == "lead" else min(z["gaps"])
                assert target <= objective <= z["upper"]
                values.append(objective)
                upper.append(z["upper"])
            assert min(upper) == min(values) == target
            report["commands"][key] = dict(
                shards=outputs,
                lower=min(values),
                upper=min(upper),
                found=len(merged),
                unresolved=0,
            )
            report["orders"] += len(merged)
    assert report["orders"] == 2880
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    path = settings.d.VISIBLE / "incumbents/reconstruction.json"
    ledger = settings.ROOT / "logs/v4/submitted.jsonl"
    idx = {z["tag"]: int(z["job"]) for z in map(json.loads, ledger.open())}
    data = snapshot(settings.ROOT, settings.d.NEW / "review4/fresh", "m1", idx)
    if not a.check and not path.exists():
        save_json(path, data)
    assert data == load_json(path)
    print("Verified", data["orders"], "orders against the supplied grids.")
