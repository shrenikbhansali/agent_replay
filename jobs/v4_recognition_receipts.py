"""Package aggregate-only D0 results after all requested jobs are complete."""

from collections import Counter
import hashlib
import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/v4/recognition-2/dev"
MATH = RUN / "math"
OUT = ROOT / "results/v4/recognition-2"
LOG = ROOT / "logs/v4/submitted.jsonl"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def slurm(start, end):
    records = {}
    for row in map(json.loads, LOG.read_text().splitlines()):
        if not (
            start <= int(row["job"]) <= end and re.match(r"^rec(?:m|s)?-", row["tag"])
        ):
            continue
        records[row["job"]] = row
    assert records
    raw = subprocess.check_output(
        [
            "sacct",
            "-n",
            "-X",
            "-P",
            "--jobs",
            ",".join(records),
            "--format",
            "JobID,JobName,State,ExitCode,ElapsedRaw,AllocTRES",
        ],
        text=True,
    )
    elapsed = Counter()
    device = Counter()
    states = Counter()
    info = {}
    for line in raw.splitlines():
        jid, tag, state, exitcode, t, tres = line.split("|")
        tag = tag.removeprefix("v4-")
        gpu = re.search(r"gres/gpu:(\w+)=1\b", tres)
        assert tag == records[jid]["tag"] and jid not in info
        if records[jid]["cpu"]:
            continue
        state = state.split()[0]
        assert not int(t) or gpu, (jid, tres)
        if gpu:
            assert gpu[1] in ("h100", "h200")
            assert "gres/gpu=1" in tres
            device[gpu[1]] += int(t)
        stage = next(
            (
                k
                for k in (
                    "recm",
                    "recs",
                    "rec-fixture",
                    "rec-length",
                    "rec-pub",
                    "rec-choice",
                    "rec-app",
                )
                if tag.startswith(k + "-")
            )
        )
        elapsed[stage] += int(t)
        states[state] += 1
        info[jid] = dict(
            tag=tag,
            state=state,
            exit=exitcode,
            seconds=int(t),
            gpu=gpu[1] if gpu else None,
        )
    assert all(k in info for k, row in records.items() if not row["cpu"])
    return dict(
        first=start,
        last=end,
        gpu_seconds_by_stage=elapsed,
        gpu_seconds_by_type=device,
        gpu_hours=sum(elapsed.values()) / 3600,
        states=states,
        attempts=info,
    )


def package(start, end):
    report = slurm(start, end)
    assert not set(report["states"]) - {
        "FAILED",
        "COMPLETED",
        "CANCELLED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
    }
    aggregates = {
        "exposure": MATH / "exposure.json",
        "ties": MATH / "ties.json",
        "transitions": MATH / "transitions.json",
        "offset": MATH / "offset.json",
        "offset-eval": MATH / "offset-eval.json",
        "repeat": MATH / "repeat.json",
        "length": MATH / "length/aggregate.json",
        "public": RUN / "public/aggregate.json",
        "choice": RUN / "public/choice/aggregate.json",
        "apps": RUN / "apps-reuse/aggregate.json",
    }
    files = []
    for bank in [1, 2]:
        work = MATH / f"bank{bank}"
        for name in [
            "support-eval",
            "support-train",
            "o37",
            "qwen3",
            "ms24",
            "o332",
            "q314",
        ]:
            aggregates[f"bank{bank}/{name}"] = work / f"{name}.json"
        files.extend(work.glob("*/*/[0-3].json"))
        files.extend((work / "scores").glob("*-of-*.json"))
    files.extend((MATH / "length").glob("*/[0-3].json"))
    files.extend((RUN / "public").glob("*/[0-3].json"))
    files.extend((RUN / "public/choice").glob("*/[0-1].json"))
    files.extend((RUN / "apps-reuse").glob("*/[0-3].json"))
    assert len(files) == 98
    counts = Counter()
    successes = {}
    for f in sorted(files):
        a = json.loads(f.read_bytes())
        item = a.get("summary", a)
        jid = item["job"]
        assert report["attempts"][jid]["state"] == "COMPLETED" and jid not in successes
        successes[jid] = dict(file=str(f.relative_to(RUN)), sha256=digest(f))
        if "draws" in a:
            counts["generated"] += item["draws"]
            counts["tokens"] += item["tokens"]
        elif "apps-reuse" in f.parts:
            counts["apps_views"] += len(a["scores"])
        elif "choice" in f.parts:
            counts["choice_views"] += len(a["scores"])
        elif "rows" in a:
            counts["length_generated"] += len(a["rows"])
            counts["length_tokens"] += sum(r["n"] for r in a["rows"])
        else:
            counts["public_views" if "public" in f.parts else "d0_views"] += len(
                a["scores"]
            )
    assert (
        counts["generated"] == 9216
        and counts["d0_views"] == 56320
        and counts["length_generated"] == 1024
    )
    n = json.loads(aggregates["public"].read_bytes())["panel"]["selected"]
    assert counts["public_views"] == 36 * n and counts["choice_views"] == 20 * n
    assert (
        counts["apps_views"]
        == 12 * json.loads(aggregates["apps"].read_bytes())["panel"]["selected"]
    )
    assert set(successes) == {
        jid
        for jid, row in report["attempts"].items()
        if row["state"] == "COMPLETED" and not row["tag"].startswith("rec-fixture-")
    }
    report.update(counts=counts, shards=successes)
    for name, path in aggregates.items():
        payload = json.loads(path.read_bytes())
        assert not re.search(
            r'"(?:q|question|answers?|solutions?|ids?|values|gold|text|scores|inputs|prompts?)"\s*:',
            json.dumps(payload),
        )
        target = OUT / f"{name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    (OUT / "receipts.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    print(counts, report["gpu_hours"], report["states"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=8097017)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        r = slurm(args.start, args.end)
        print({k: v for k, v in r.items() if k != "attempts"})
    else:
        package(args.start, args.end)
