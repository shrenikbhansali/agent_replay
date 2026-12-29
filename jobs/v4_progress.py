"""Condensed read-only view of this worktree after running v4_status.py.

Never modifies queue state, raw results, or receipts. "Recovered" means a
separate log/score integrity reconstruction, not proof of Slurm completion.
"""

import csv
import json
from collections import Counter
from pathlib import Path
from hashlib import sha256

root = Path("runs/v4")
by_state = Counter()
recovered = {}
rows = list(csv.DictReader(Path("results/v4/jobs.csv").open()))
for group in ["gs", "pair"]:
    for f in (root / group).glob("*/*/recovered.json"):
        record = json.loads(f.read_text())
        assert record["sha"] == sha256(f.with_name("scores.json").read_bytes()).hexdigest()
        job = str(record["recovered_from"])
        assert job not in recovered
        recovered[job] = record
for r in rows:
    if r["job"] in recovered:
        assert r["state"] in ("FAILED", "TIMEOUT")
    if r["state"] in ("PENDING", "RUNNING"):
        by_state[(r["tag"].split("-")[0], r["state"])] += 1
print(
    "Group, active, pending:",
    [(g, by_state[g, "RUNNING"], by_state[g, "PENDING"]) for g in sorted({x[0] for x in by_state})],
)
print(
    "Recovered training pilots:",
    len(recovered),
    "time",
    round(sum(int(r["gpu_seconds"]) for r in rows if r["job"] in recovered) / 3600, 3),
)
for group, pat in [
    ("generative", "*/*/complete.json"),
    ("transport", "*/complete.json"),
    ("published", "*/complete.json"),
]:
    outputs = list((root / group).glob(pat))
    missing = [
        str(f.parent.relative_to(root / group))
        for f in outputs
        if not f.with_name("checked.json").exists()
    ]
    print(group, "complete", len(outputs), "need CPU check", missing)
for pattern in ["gs/*/*", "pair/*/*", "dual/*/*", "competition/*/*", "math/*"]:
    subs = list(root.glob(pattern))
    ready = [p for p in subs if (p / "complete.json").is_file() or (p / "recovered.json").is_file()]
    print(pattern, "receipts", len(ready), "incomplete", len(subs) - len(ready))
# Distinguish a Slurm retry from a recovered partial log. The scheduler
# state alone cannot certify downstream results.
successes = {
    r["tag"]: r
    for r in sorted(rows, key=lambda r: int(r["job"]))
    if r["state"] == "COMPLETED" and r["exit"] == "0:0"
}
attempts = [
    r
    for r in rows
    if r["job"] not in recovered
    and r["state"] in ("TIMEOUT", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED")
]
print("Recent unsuccessful attempts, including retries")
for r in attempts[-5:]:
    reruns = [
        s["job"]
        for tag, s in successes.items()
        if tag.startswith(r["tag"] + "-") and int(s["job"]) > int(r["job"])
        and (s["command"] == r["command"] or tag == r["tag"] + "-r")
    ]
    print(r["job"], r["tag"], r["state"], "completed retries", reruns)
