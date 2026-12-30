"""Count the proposed fits without submitting jobs or opening any problem data.

Each line of --rows identifies a logical fit. Blocks D1 and D2 are disjoint.
Fit count alone excludes proposal generation, grading, evaluation and retries.
"""
import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "prereg/v4_collection.json"


def validate(spec, local):
    for k, identity in spec["models"].items():
        manifest = json.loads((ROOT / f"env/{k}.json").read_text())
        assert all(manifest[f] == identity[f] for f in ("repo", "revision"))
        if local:
            for name, item in manifest["files"].items():
                f = ROOT / "models" / k / name
                assert f.is_file() and f.stat().st_size == item["bytes"], f
    for dataset in spec["sources"].values():
        assert len(bytes.fromhex(dataset["revision"])) == 20
        for entry in dataset["files"].values():
            assert entry["bytes"] > 0
            if "sha256" in entry:
                assert len(bytes.fromhex(entry["sha256"])) == 32
            else:
                assert len(bytes.fromhex(entry["git_blob"])) == 20
    bank = spec["bank"]
    assert bank["held_out_teacher"] not in bank["development_teachers"]
    assert set(bank["primary"]) == set(bank["transfer"]) == set(bank["domains"])
    proposers = set(bank["proposers"] + bank["replacement_proposers"])
    assert len(proposers) == 4 and proposers <= set(spec["models"])
    assert proposers.isdisjoint(bank["students"])
    assert bank["held_out_teacher"] not in proposers
    grid = spec["grid"]
    for block in spec["planned_blocks"]:
        phase = block["phase"]
        if phase == "confirm":
            assert block["banks"] == grid["default_banks"]
            assert block["seeds"] == grid["default_seeds"]
        assert block["seeds"] <= len(spec["seeds"][block.get("seed_phase", phase)])
    assert set(bank["primary"].values()) | set(bank["transfer"].values()) <= set(spec["sources"])
    assert len({b["id"] for b in spec["planned_blocks"]}) == len(spec["planned_blocks"])


def fits(spec, banks, seeds):
    bank = spec["bank"]
    dev = bank["development_teachers"]
    teachers = {"dev": dev, "all": dev + [bank["held_out_teacher"]]}
    pilot = set()
    for block in spec["planned_blocks"]:
        key, phase = block["id"], block["phase"]
        judges = teachers.get(block["teachers"], block["teachers"].split())
        writers = bank["students"] if block["students"] == "main" else block["students"].split()
        assert set(judges + writers) <= set(spec["models"]) | {"none"}
        assert set(judges).isdisjoint(writers)
        if phase == "dev":
            assert bank["held_out_teacher"] not in judges
        n, k = block["banks"], block["seeds"]
        if phase == "confirm":
            n, k = banks, seeds
        # X3 compares dense with C1 adapters. X4 reuses the C1 dose endpoints.
        seed_phase = block.get("seed_phase", phase)
        arms = block["arms"].split()
        if phase == "extension":
            assert arms == spec["extension_arm_codes"][key]
        else:
            assert set(arms) <= set(spec["arm_codes"])
        for row in product(bank["domains"], judges, writers, range(1, n+1),
                           spec["seeds"][seed_phase][:k], arms):
            if key == "D1":
                pilot.add(row)
            if key == "D2" and row in pilot:
                continue
            yield (key, *row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    spec = json.loads(SPEC.read_text())
    grid = spec["grid"]
    for dim in ("banks", "seeds"):
        parser.add_argument("--" + dim, choices=grid[dim], type=int, default=grid["default_" + dim])
    parser.add_argument("--local", action="store_true", help="check local model file sizes")
    parser.add_argument("--rows", action="store_true", help="print fit IDs as tab-separated values")
    args = parser.parse_args()
    validate(spec, args.local)
    rows = list(fits(spec, args.banks, args.seeds))
    counts = Counter(r[0] for r in rows)
    assert len(set(rows)) == len(rows)
    for key, n in grid["development_counts"].items():
        assert counts[key] == n, key
    for key, n in grid["confirmation_per_bank_seed"].items():
        assert counts[key] == n * args.banks * args.seeds, key
    for stage in ("D", "C"):
        stage_rows = [r[1:] for r in rows if r[0].startswith(stage)]
        assert len(set(stage_rows)) == len(stage_rows)
    endpoints = {r[1:] for r in rows if r[0] == "C1"}
    for row in rows:
        if row[0] in ("X3", "X4"):
            assert all((*row[1:-1], arm) in endpoints for arm in ("S", "L"))
    for control, core in (("D3", "D1"), ("C4", "C1")):
        anchors = {r[1:-1] for r in rows if r[0] == core and r[-1] == "L"}
        assert all(r[1:-1] in anchors for r in rows if r[0] == control)
    assert {r[-1] for r in rows if r[0].startswith("D")} == set(spec["arm_codes"])
    assert {r[-1] for r in rows if r[0].startswith("C")} == set(spec["arm_codes"])
    assert set(counts) == {b["id"] for b in spec["planned_blocks"]}
    if args.rows:
        print("block", "domain", "teacher", "student", "bank", "fit_seed", "arm", sep="\t")
        for row in rows:
            print(*row, sep="\t")
    else:
        print("Planning counts only. No jobs submitted.")
        for key, value in counts.items():
            print(key, value)
        for group in "DCXF":
            print(group, "total", sum(v for k, v in counts.items() if k.startswith(group)))


if __name__ == "__main__":
    main()
