"""Training-only APPS interface support and bundled reference smoke tests."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tiebench import hx, sha256_file
from . import recognition_code as grade
from .recognition_inputs import path, PRIVATE
from .recognition_registry import REG, records, KEY


def examine(item):
    _, cases, refs = item
    x, y = zip(*cases)
    report = []
    for program in refs[:4]:
        outcome = grade.grade(program, "stdin", list(x), list(y))
        report.append(outcome["status"])
        if outcome["passed"]:
            repeat = grade.grade(program, "stdin", list(x), list(y))
            return ("replicated" if repeat == outcome else "unstable"), len(report)
    return ("no_reference" if not report else "no_match"), len(report)


def candidate(r):
    q = r["question"].strip()
    if not q or len(q) > 5000:
        return "statement"
    try:
        c = json.loads(r["input_output"])
    except (ValueError, TypeError):
        return "no_tests"
    if not isinstance(c, dict) or c.get("fn_name") or r.get("starter_code", "").strip():
        return "other_interface"
    x = c.get("inputs")
    y = c.get("outputs")
    if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y):
        return "bad_cases"

    # APPS testing_util.py joins standard-input and output line arrays here.
    def text(v):
        if isinstance(v, list) and all(isinstance(t, str) for t in v):
            return "\n".join(v)
        return v

    x, y = [text(t) for t in x], [text(t) for t in y]
    if not all(isinstance(a, str) and isinstance(b, str) for a, b in zip(x, y)):
        return "nontext"
    try:
        cases = grade.hidden(list(zip(x, y)), q)
    except ValueError as e:
        return str(e)
    # Avoid accidental lenient comparisons on tasks requiring a special judge.
    if any(
        s in q.lower()
        for s in (
            "absolute or relative error",
            "print any",
            "output any",
            "any valid",
            "interactive problem",
            "relative or absolute error",
            "absolute error",
            "relative error",
        )
    ):
        return "special_judge_flag"
    try:
        refs = json.loads(r["solutions"])
    except (TypeError, ValueError):
        refs = []
    refs = list(
        dict.fromkeys(v for v in (refs or []) if isinstance(v, str) and v.strip())
    )
    return cases, refs


def main():
    os.umask(0o077)
    registry = json.loads((REG / "aggregate.json").read_bytes())
    assert registry["registry"] == sha256_file(REG / "map.json")
    rows = json.loads((REG / "map.json").read_bytes())
    index = {
        r["index"]: r for r in rows if r["domain"] == "APPS" and r["split"] == "train"
    }
    assert len(index) == 5000
    sources = json.loads((PRIVATE / "sources.json").read_bytes())
    f = path("APPS", "train.jsonl")
    assert sha256_file(f) == sources["APPS/train.jsonl"]
    counts = Counter()
    eligible = {}
    for r in records(f):
        rec = index[str(r["id"])]
        if rec["prior"]:
            counts["prior"] += 1
            continue
        if any(t.endswith("-test") for t in rec["membership"]):
            counts["reserved"] += 1
            continue
        v = candidate(r)
        if isinstance(v, str):
            counts[v] += 1
            continue
        g = rec["group"]
        if g in eligible:
            counts["duplicate"] += 1
            continue
        eligible[g] = (r["id"], *v)
    order = sorted(eligible, key=lambda g: hx([KEY, "data", "APPS", "train", g]))
    assert len(order) + sum(counts.values()) == 5000
    smoke = [eligible[g] for g in order[:32]]
    print(
        "eligible",
        len(order),
        "input_count",
        sum(len(rec[1]) for rec in smoke),
        flush=True,
    )
    with ThreadPoolExecutor(min(int(os.environ["SLURM_CPUS_PER_TASK"]), 6)) as pool:
        verified = list(pool.map(examine, smoke))
    report = dict(
        job=os.environ["SLURM_JOB_ID"],
        source=sha256_file(Path(__file__)),
        grader=sha256_file(grade.__file__),
        registry=registry["registry"],
        screened=len(index),
        eligible_groups=len(eligible),
        reasons=counts,
        first_128=hx(order[:128]),
        calibration_probe=len(smoke),
        reference_status=Counter(status for status, _ in verified),
        reference_attempts=sum(n for _, n in verified),
        limitation="Development feasibility only. No official evaluator parity or final release.",
    )
    (REG / "code_screen_lines.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
