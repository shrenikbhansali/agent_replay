"""Enumerate proposed fits without opening problem data or submitting jobs."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", type=int, choices=(5, 8), default=5)
    parser.add_argument("--seeds", type=int, choices=(3, 5), default=3)
    parser.add_argument("--rows", action="store_true")
    parser.add_argument("--local", action="store_true", help="verify local model file sizes")
    parser.add_argument("--check-cost", action="store_true", help="require measured C costs")
    parser.add_argument("--public-rate", action="store_true",
                        help="include the conditional public-rate MATH confirmation arm")
    args = parser.parse_args()
    spec = json.loads((ROOT / "prereg/v4_recognition.json").read_text())
    raw = (ROOT / spec["source"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == spec["source_sha256"]
    source = json.loads(raw)
    validate(source, args.local)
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
        print("Development", len(rows)-c_count, "Confirmation", c_count)
        if not args.check_cost:
            print("Costs unchecked. Confirmation remains on hold.")


if __name__ == "__main__":
    main()
