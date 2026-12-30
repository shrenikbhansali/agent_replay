"""Inspect development MATH jobs. Only --dispatch can schedule missing work."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs/v4"
RUN = ROOT / "runs/v4/recognition-2/dev/math"
BAD = ("atl1-1-03-011-13-0", "atl1-1-03-014-16-0")
FINISHED = {
    "COMPLETED",
    "FAILED",
    "TIMEOUT",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "CANCELLED",
    "PREEMPTED",
    "DEPENDENCY",
}


def plan():
    for b in (1, 2):
        for panel in ("train", "eval"):
            parent = []
            for i in range(4):
                for key in ("gr8", "phi14"):
                    tag = f"recm-{b}-{panel}-{key}-{i}"
                    parent.append(tag)
                    target = RUN / f"bank{b}" / key / panel / f"{i}.json"
                    command = [
                        "python3",
                        "-m",
                        "v4.recognition_proposals",
                        panel,
                        str(b),
                        key,
                        str(i),
                    ]
                    yield tag, command, key, target, []
            roles = ("ms24", "o332", "q314") if panel == "train" else ("o37", "qwen3")
            parts = 2 if panel == "train" else 4
            for key in roles:
                for i in range(parts):
                    tag = f"recs-{b}-{key}-{i}"
                    target = RUN / f"bank{b}" / "scores" / f"{key}-{i}-of-{parts}.json"
                    command = [
                        "python3",
                        "-m",
                        "v4.recognition_score",
                        str(b),
                        key,
                        str(i),
                    ]
                    yield tag, command, key, target, parent


def active_jobs():
    wanted = {tag: cmd for tag, cmd, *_ in plan()}
    past = {}
    for line in (LOG / "submitted.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["tag"] in wanted:
            if row["command"] != wanted[row["tag"]]:
                raise ValueError("same key used for another job")
            past[row["job"]] = row["tag"]
    if not past:
        return {}, {}
    rows = subprocess.check_output(
        ["sacct", "-nXP", "-j", ",".join(past), "-o", "JobID,State,NodeList"], text=True
    ).splitlines()
    by_job = {row.split("|")[0]: row.split("|")[1:] for row in rows}
    latest = {}
    for job, tag in past.items():
        status, node = by_job.get(job, ["UNKNOWN", ""])
        status = status.split()[0]
        if tag in latest and latest[tag][1] not in FINISHED:
            raise ValueError(f"concurrent job for {tag}")
        latest[tag] = (job, status, node)
    return past, latest


def dispatch(args):
    manifest = ROOT / "results/v4/recognition-2/enrollment.json"
    local = ROOT / ".bench/oral/recognition-2/worker/math/manifest.json"
    if not manifest.is_file() or manifest.read_bytes() != local.read_bytes():
        raise ValueError("development export has not been frozen")
    _, latest = active_jobs()
    # coe-ice MaxSubmitJobsPU on ICE, including other work in this account.
    used = subprocess.check_output(["squeue", "--me", "-h", "-o", "%q"], text=True)
    available = max(0, 50 - used.splitlines().count("coe-ice"))
    stats = Counter()
    deps = {}
    for tag, cmd, key, path, parents in plan():
        job, state, node = latest.get(tag, ("-", "MISSING", ""))
        if path.exists():
            x = json.loads(path.read_bytes())
            for field, name in [
                ("inference", "infer"),
                ("code" if parents else "source", "score" if parents else "proposals"),
            ]:
                if (
                    x["cfg"][field]
                    != hashlib.sha256(
                        (ROOT / f"src/v4/recognition_{name}.py").read_bytes()
                    ).hexdigest()
                ):
                    raise ValueError(f"stale {name} in {tag}")
            if state == "COMPLETED":
                stats[tag[:4], "complete"] += 1
                deps[tag] = None
                continue
        if state not in FINISHED | {"MISSING"}:
            if state in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING"):
                deps[tag] = job
            stats[tag[:4], state] += 1
            continue
        if parents and not all(p in deps for p in parents):
            stats[tag[:4], "blocked"] += 1
            continue
        if state != "MISSING" and tag not in args.retry:
            print(tag, job, state, node, "inspect and specify --retry KEY to resubmit")
            stats[tag[:4], "needs review"] += 1
            continue
        if not args.dispatch:
            stats[tag[:4], "ready to schedule"] += 1
            continue
        if not available:
            stats[tag[:4], "waiting for submit quota"] += 1
            continue
        after = [deps[p] for p in parents if deps[p]]
        opts = ["--after", ":".join(after)] if after else []
        gpu = "h200" if key in ("o332", "ms24", "phi14", "q314") else "h100"
        exclude = set(BAD)
        if state in ("FAILED", "NODE_FAIL") and node.startswith("atl"):
            exclude.add(node)
        line = [
            sys.executable,
            "jobs/v4_submit.py",
            "--gpu",
            gpu,
            "--cpus",
            "4",
            "--mem",
            "72",
            "--exclude",
            ",".join(sorted(exclude)),
            *opts,
            tag,
            "35",
            *cmd,
        ]
        job = subprocess.check_output(line, cwd=ROOT, text=True).strip()
        available -= 1
        deps[tag] = job
        print("submitted", tag, job, flush=True)
        stats[tag[:4], "submitted"] += 1
    for (kind, state), n in sorted(stats.items()):
        print(kind, state, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dispatch", action="store_true")
    p.add_argument("--retry", action="append", default=[])
    with (LOG / "recognition.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(p.parse_args())
