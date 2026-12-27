"""Snapshot only jobs submitted by this worktree. Include failed attempts in GPU time."""

from collections import Counter
import csv
import json
import pathlib
import re
import shlex
import subprocess

log = pathlib.Path("logs/v4")
payload = [json.loads(s) for s in (log / "submitted.jsonl").read_text().splitlines()]
jobs = {r["job"]: r for r in payload}
assert len(payload) == len(jobs)
rows = []
ids = list(jobs)
for i in range(0, len(ids), 220):
    txt = subprocess.check_output(
        [
            "sacct",
            "-X",
            "-P",
            "-j",
            ",".join(ids[i : i + 220]),
            "-o",
            "JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,JobName",
        ],
        text=True,
    )
    for row in csv.DictReader(txt.splitlines(), delimiter="|"):
        jid = row["JobIDRaw"]
        j = jobs[jid]
        assert row["JobName"] == "v4-" + j["tag"], (jid, row["JobName"])
        tres = dict(s.split("=") for s in row["AllocTRES"].split(",") if s)
        state = row["State"].split()[0]
        n = int(tres.get("gres/gpu", 0))
        gpu = next((k.split(":", 1)[1] for k in tres if k.startswith("gres/gpu:")), "")
        commit = ""
        local = log / f"{j['tag']}-{jid}.log"
        if local.exists():
            with local.open(errors="replace") as f:
                hit = re.search(r"commit ([0-9a-f]{40})", f.read(1600))
                if hit:
                    commit = hit.group(1)[:12]
        rows.append(
            dict(
                job=jid,
                tag=j["tag"],
                submitted=j["utc"][:19] + "Z",
                state=state,
                exit=row["ExitCode"],
                seconds=row["ElapsedRaw"],
                gpu=gpu,
                gpu_seconds=int(row["ElapsedRaw"]) * n,
                head=commit,
                command=shlex.join(j["command"]),
            )
        )
if set(ids) != {r["job"] for r in rows}:
    raise RuntimeError("sacct incomplete, retry after scheduler sync")
rows.sort(key=lambda r: int(r["job"]))
print("v4", len(rows), "jobs", dict(Counter(r["state"] for r in rows)))
print(
    "GPU hours",
    round(sum(r["gpu_seconds"] for r in rows) / 3600.0, 3),
    "including failed/cancelled",
    round(
        sum(
            r["gpu_seconds"]
            for r in rows
            if r["state"] not in ("RUNNING", "PENDING", "COMPLETED", "COMPLETING")
        )
        / 3600.0,
        3,
    ),
)
print("GPUs in use", dict(Counter(r["gpu"] for r in rows if r["state"] == "RUNNING" and r["gpu"])))
print(
    "recent failures",
    [
        (r["job"], r["tag"])
        for r in rows
        if r["state"] not in ("RUNNING", "COMPLETED", "PENDING", "COMPLETING", "CANCELLED")
    ][-6:],
)
out = pathlib.Path("results/v4/jobs.csv")
out.parent.mkdir(exist_ok=True, parents=True)
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
