"""Retain every attempt, including preflight, abandoned pilots and GPU failures."""

from pathlib import Path
import subprocess, json, hashlib, csv, re, shlex
from collections import defaultdict

logs = Path("logs/v4")
R = Path("research/forecast/reports")
events = [
    d
    for d in map(json.loads, (logs / "submitted.jsonl").read_text().splitlines())
    if d["tag"].startswith("ep-") and 8174735 <= int(d["job"]) <= 8175752
]
raw = subprocess.check_output(
    [
        "sacct",
        "-X",
        "-n",
        "-P",
        "--jobs",
        ",".join(x["job"] for x in events),
        "--format=JobID,ElapsedRaw,Start,End,State,AllocTRES,NodeList",
    ],
    text=True,
)
acct = {v[0]: v[1:] for v in (line.split("|") for line in raw.splitlines())}
out = []
secs = defaultdict(int)
for d in events:
    job = d["job"]
    tag = d["tag"]
    log = logs / (tag + "-" + job + ".log")
    content = log.read_bytes()
    source = re.search(rb"commit ([0-9a-f]{40})", content)
    elapsed, start, end, state, tres, nodes = acct[job]
    gpu = "cpu" if d["cpu"] else d["gpu"]
    block = (
        "E+ recovery"
        if "paper/eplus/" in str(d["command"])
        else "B1"
        if tag.startswith(("ep-B1", "ep-retry", "ep-frozen"))
        else "A pilot"
        if "-A" in tag
        else "B pilot"
    )
    if not d["cpu"]:
        secs[block] += int(elapsed)
    status = "completed"
    if state != "COMPLETED":
        status = (
            "CUDA unavailable at startup"
            if b"CUDA" in content and b"non-finite" not in content
            else "nonfinite gradient"
            if job == "8175189"
            else "only 205 lists passed old length cap"
            if job == "8174980"
            else state
        )
    elif job == "8175190":
        status = "retired left-padding protocol"
    elif job in ("8175188", "8175227", "8175228", "8175229", "8175230", "8175377"):
        status = "development with generation defaults, superseded by greedy replay"
    elif tag.startswith("ep-greedy") or tag == "ep-cal-g":
        status = "greedy development v2"
    elif tag.startswith("ep-retry"):
        status = "same locked seed and accelerator class after CUDA outage"
    elif tag == "ep-frozen-reference":
        status = "descriptive frozen comparator"
    out.append(
        [
            job,
            tag,
            block,
            state,
            status,
            gpu,
            elapsed,
            d["minutes"],
            d["utc"],
            start,
            end,
            nodes,
            source[1].decode() if source else "",
            log,
            hashlib.sha256(content).hexdigest(),
            shlex.join(d["command"]),
        ]
    )
assert len(events) == len(acct)
with (R / "runs.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "job tag block state notes device elapsed_s limit_min submitted_utc start_ice end_ice nodes log_checkout log_path sha256 command".split()
    )
    w.writerows(out)
print(len(out), [(r[0], r[4]) for r in out if r[3] != "COMPLETED"])
print("seconds", dict(secs), "GPUh", sum(secs.values()) / 3600)
