"""Enumerate proposed fits without opening problem data or submitting jobs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os

from v4_collection_plan import ROOT, check_cost, validate


def enumerate_rows(spec, source, banks, seeds, public_rate=False):
    roles = source["bank"]
    session_seeds = spec["seeds"]
    all_seeds = sum((session_seeds[k] for k in ("paired", "noise", "confirmation")), [])
    assert len(set(all_seeds)) == len(all_seeds)
    expected = {
        "core": {"N", "F", "Lst", "I1", "I2"},
        "noise": {"N"},
        "dose": {"D50", "D75", "Dmeas"},
        "bridge": {"L", "S", "J0", "J1"},
        "main": {"L", "S", "J0", "J1", "T", "B", "Uniform"},
        "graded": {"Verify", "Set"},
    }
    for b in spec["blocks"]:
        stage, part = b["stage"], b["part"]
        assert set(b["arms"]) == expected[part]
        assert (stage == "C") == (part in ("main", "graded"))
        assert b["seeds"] == ("confirmation" if stage == "C" else
                               "noise" if part == "noise" else "paired")
        if stage in ("P1", "P1c"):
            assert b["domains"] == ["math" if stage == "P1" else "code"]
            assert part in ("core", "noise") and b["banks"] == [1]
            teachers = ["ms24"]
        elif stage == "Doses":
            assert part == "dose" and b["banks"] == [1]
            assert set(b["domains"]) == set(roles["domains"])
            teachers = ["ms24"]
        else:
            assert set(b["domains"]) == set(roles["domains"])
            teachers = list(roles["development_teachers"])
            if stage == "C":
                assert b["banks"] is None
                teachers = teachers + [roles["held_out_teacher"]] if part == "main" else ["none"]
            else:
                assert stage == "P2" and part == "bridge" and b["banks"] == [3, 4]
        assert set(b["teachers"]) == set(teachers)
        active_banks = range(1, banks+1) if stage == "C" else b["banks"]
        active_seeds = session_seeds[b["seeds"]]
        if stage == "C":
            active_seeds = active_seeds[:seeds]
        for row in itertools.product(b["domains"], teachers, roles["students"],
                                     active_banks, active_seeds, b["arms"]):
            yield (stage, part, *row)
            if public_rate and part == "main":
                public = spec["optional_public_arm"]
                assert (public["domain"], public["paired_with"], public["arm"]) == (
                    "math", "J0", "PublicRate")
                if row[0] == public["domain"] and row[-1] == public["paired_with"]:
                    yield (stage, "field", *row[:-1], public["arm"])


def native_rows(spec, native, banks, seeds, archive=False):
    """Size optional GenSelect studies separately from the writer grid."""
    for name, digest in ((spec["amendment"], native["field_amendment_sha256"]),
                         (native["release_inventory"], native["release_inventory_sha256"])):
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    assert native["study"] == spec["namespace"] + "-native"
    assert native["arms"] == ["Original", "Sham", "Balance", "Restore", "RedrawAll"]
    all_seeds = []
    for experiment in (spec, native):
        for value in experiment["seeds"].values():
            all_seeds.extend(value if isinstance(value, list) else [value])
    assert len(all_seeds) == len(set(all_seeds))
    assert native["students"]["primary"] != native["students"]["replication"]
    if archive:
        fallback = native["archive_fallback"]
        for arm in native["arms"]:
            yield (fallback["stage"], "archive", "math", fallback["teacher"],
                   fallback["student"], fallback["bank"], native["seeds"]["archive"][0], arm)
        return
    for block in native["blocks"]:
        stage, role = block["stage"], block["role"]
        assert role == ("replication" if stage == "N14" else "primary")
        assert block["seeds"] == ("pilot" if stage == "NP" else "confirm")
        assert block["banks"] == (1 if stage == "NP" else None)
        active = native["seeds"][block["seeds"]][:seeds]
        for bank, seed, arm in itertools.product(
                range(1, (block["banks"] or banks) + 1), active, native["arms"]):
            yield (stage, "native", "math", native["public_recipe"]["selector"],
                   native["students"][role], bank, seed, arm)


def verify_models(source):
    """Read every pinned file once on an allocated CPU node. No model is loaded."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("run --hash-models on a compute node via Slurm")

    def verify(key):
        raw = (ROOT / "env" / f"{key}.json").read_bytes()
        files = json.loads(raw)["files"]
        total = 0
        for name, expected in sorted(files.items()):
            h = hashlib.sha256()
            with (ROOT / "models" / key / name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b""):
                    h.update(chunk)
                    total += len(chunk)
            if h.hexdigest() != expected["sha256"]:
                raise ValueError(f"model digest mismatch {key}/{name}")
        return key, len(files), total, hashlib.sha256(raw).hexdigest()

    workers = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(verify, sorted(source["models"])):
            print("Verified", *result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", type=int, choices=(5, 8), default=5)
    parser.add_argument("--seeds", type=int, choices=(3, 5), default=3)
    parser.add_argument("--rows", action="store_true")
    parser.add_argument("--local", action="store_true", help="verify local model file sizes")
    parser.add_argument("--hash-models", action="store_true",
                        help="verify every model digest on a Slurm node (implies --local)")
    parser.add_argument("--check-cost", action="store_true", help="require measured C costs")
    parser.add_argument("--public-rate", action="store_true",
                        help="include the conditional public-rate MATH confirmation arm")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--native", action="store_true",
                        help="include provisional GenSelect fits (separate costs and locks)")
    replay.add_argument("--archive-pilot", action="store_true",
                        help="alternate development-only pilot on retained GenSelect lists")
    args = parser.parse_args()
    if args.archive_pilot and args.check_cost:
        parser.error("archive pilot cannot establish public exposure or support a cost lock")
    if args.native and args.check_cost:
        parser.error("native replay needs an independent measured cost profile and lock")
    spec = json.loads((ROOT / "prereg/v4_recognition.json").read_text())
    raw = (ROOT / spec["source"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == spec["source_sha256"]
    source = json.loads(raw)
    validate(source, args.local or args.hash_models)
    if args.hash_models:
        if args.rows:
            parser.error("--hash-models cannot be combined with --rows")
        verify_models(source)
    rows = list(enumerate_rows(spec, source, args.banks, args.seeds, args.public_rate))
    assert len(rows) == len({r[2:] for r in rows})
    counts = Counter((r[0], r[1]) for r in rows)
    k = args.banks * args.seeds
    expected = {("P1", "core"): 30, ("P1", "noise"): 4, ("P1c", "core"): 30,
                ("P1c", "noise"): 4, ("Doses", "dose"): 36, ("P2", "bridge"): 288,
                ("C", "main"): 112*k, ("C", "graded"): 8*k}
    if args.public_rate:
        expected["C", "field"] = 8*k
        if args.check_cost and not spec["optional_public_arm"]["exposure_lock"]:
            parser.error("public-rate comparison requires a measured exposure lock")
    assert counts == expected
    native_counts = Counter()
    if args.native or args.archive_pilot:
        native = json.loads((ROOT / "prereg/v4_recognition_native.json").read_text())
        assert native["archive_fallback"]["student"] in source["bank"]["students"]
        extra = list(native_rows(spec, native, args.banks, args.seeds, args.archive_pilot))
        native_counts.update(row[0] for row in extra)
        assert native_counts == ({"AR": 5} if args.archive_pilot else
                                 {"NP": 5, "N7": 5*k, "N14": 5*k})
        rows.extend(extra)
        assert len(rows) == len({r[2:] for r in rows})
    c_count = sum(n for (stage, _), n in counts.items() if stage == "C")
    if args.check_cost:
        try:
            totals = check_cost(spec["confirmation_cost"], args.banks, c_count)
        except ValueError as exc:
            parser.error(str(exc))
        if not args.rows:
            print("Estimated C resource use", totals)
    if args.rows:
        print("stage", "part", "domain", "teacher", "student", "bank", "seed", "arm", sep="\t")
        for row in rows:
            print(*row, sep="\t")
    else:
        print("Planning only. No jobs submitted.")
        for key, number in counts.items():
            print(*key, number)
        print("Development", sum(counts.values())-c_count, "Confirmation", c_count)
        if native_counts:
            print("GenSelect scenarios (separate, unverified)", dict(native_counts))
            print("Scenario total", len(rows))
        if not args.check_cost:
            print("Costs unchecked. Confirmation remains on hold.")


if __name__ == "__main__":
    main()
