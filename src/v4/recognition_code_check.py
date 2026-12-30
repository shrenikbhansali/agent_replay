"""Study failure modes on the same 32 APPS training problems. No grader changes."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from pathlib import Path

from . import recognition_code_screen as s
from . import recognition_code as g
from tiebench import sha256_file, hx


def diagnose(program, cases):
    x, y = zip(*cases)
    status, raw = g.runner.run(
        "_source=" + repr(program) + "\n" + g.STDIN, "_run_case", [[v] for v in x]
    )
    if status != "returned":
        return status
    if not all(ok and isinstance(v, str) for ok, v in raw):
        return "no_output_or_exception"
    actual = [g.clean(v) for ok, v in raw]
    if actual == list(y):
        return "pass"
    if all(a.split() == b.split() for a, b in zip(actual, y)):
        return "whitespace_only"
    return "mismatch"


def check(item):
    cases, refs = item
    history = []
    for program in refs[:12]:
        outcome = diagnose(program, cases)
        history.append(outcome)
        if outcome == "pass":
            assert diagnose(program, cases) == outcome
            break
    return dict(
        first_pass=len(history) if "pass" in history else None,
        statuses=history,
        heldout=len(cases),
        input_chars=sum(len(x) for x, _ in cases),
        output_chars=sum(len(y) for _, y in cases),
        longest=max(len(y) for _, y in cases),
    )


def cohort():
    if os.environ.get("SLURM_JOB_PARTITION") != "ice-cpu" or not os.environ.get(
        "SLURM_JOB_ID"
    ):
        raise RuntimeError("isolated CPU job only")
    old = s.REG / "code_screen_lines.json"
    report = json.loads(old.read_bytes())
    assert (
        sha256_file(s.__file__) == report["source"]
        and sha256_file(g.__file__) == report["grader"]
    )
    assert report["registry"] == sha256_file(s.REG / "map.json")
    f = s.path("APPS", "train.jsonl")
    assert (
        sha256_file(f)
        == json.loads((s.PRIVATE / "sources.json").read_bytes())["APPS/train.jsonl"]
    )
    index = {
        r["index"]: r
        for r in json.loads((s.REG / "map.json").read_bytes())
        if r["domain"] == "APPS" and r["split"] == "train"
    }
    rows = {}
    for row in s.records(f):
        meta = index[str(row["id"])]
        if meta["prior"] or any(t.endswith("-test") for t in meta["membership"]):
            continue
        item = s.candidate(row)
        if not isinstance(item, str):
            rows.setdefault(meta["group"], item)
    keys = sorted(rows, key=lambda k: hx([s.KEY, "data", "APPS", "train", k]))
    assert hx(keys[:128]) == report["first_128"]
    return old, [rows[k] for k in keys[:32]]


def main():
    old, tasks = cohort()
    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(check, tasks))
    failed = [r for r in result if (r["first_pass"] or 99) > 4]
    recovered = sum(bool(r["first_pass"]) for r in failed)
    output = dict(
        job=os.environ["SLURM_JOB_ID"],
        source=sha256_file(Path(__file__)),
        parents=sha256_file(old),
        n=len(result),
        no_pass_in_four=len(failed),
        initial_failure_types=Counter(t for r in failed for t in r["statuses"][:4]),
        recovered_by_twelve=recovered,
        unresolved=len(failed) - recovered,
        unresolved_attempt_types=Counter(
            t for r in failed if not r["first_pass"] for t in r["statuses"]
        ),
    )
    (s.REG / "code_failures.json").write_text(json.dumps(output, indent=2) + "\n")
    (s.REG / "code_details.json").write_text(json.dumps(result, indent=2) + "\n")
    print(output)


CATCH = """
def _observe(x):
    try:
        return ["output", _run_case(x)]
    except BaseException as e:
        return ["error", type(e).__name__]
"""


def observe(program, cases, newline):
    packet = "_source=" + repr(program) + "\n" + g.STDIN + CATCH
    status, raw = g.runner.run(
        packet, "_observe", [[x + ("\n" if newline else "")] for x, _ in cases]
    )
    counts = Counter()
    for (ok, v), (_, y) in zip(raw, cases, strict=True):
        if not ok or not isinstance(v, list) or len(v) != 2:
            counts[status] += 1
        elif v[0] == "output" and isinstance(v[1], str):
            counts["match" if g.clean(v[1]) == y else "mismatch"] += 1
        elif v[0] == "error" and v[1] in (
            "SyntaxError",
            "ImportError",
            "ModuleNotFoundError",
            "TypeError",
            "EOFError",
            "IndexError",
            "NameError",
            "ValueError",
            "OSError",
            "UnsupportedOperation",
            "PermissionError",
            "FileNotFoundError",
            "IndentationError",
            "ZeroDivisionError",
        ):
            counts[v[1]] += 1
        else:
            counts["other"] += 1
    return counts


def inspect():
    _, tasks = cohort()
    detail = json.loads((s.REG / "code_details.json").read_bytes())
    failures = [r for r, st in zip(tasks, detail, strict=True) if not st["first_pass"]]
    counts = Counter()
    for cases, refs in failures:
        group = set()
        for program in refs[:12]:
            original = observe(program, cases, False)
            after = observe(program, cases, True)
            name = tuple(sorted(set(original) - {"match"}))
            group.add(",".join(name))
            counts["attempts"] += 1
            counts["original_pass"] += int(original["match"] == len(cases))
            counts["with_newline_pass"] += int(after["match"] == len(cases))
            counts["changes_with_newline"] += int(after != original)
        counts["group " + "/".join(sorted(group))] += 1
    result = dict(
        job=os.environ["SLURM_JOB_ID"],
        source=sha256_file(Path(__file__)),
        parent=sha256_file(s.REG / "code_failures.json"),
        unresolved=len(failures),
        counts=counts,
    )
    (s.REG / "code_causes.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    if sys.argv[1:] == ["--inspect"]:
        inspect()
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("optional --inspect only")
