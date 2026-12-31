"""Submit one finite no-advice test on ICE. Reuse existing receipts without resubmitting."""

from pathlib import Path
import argparse
import fcntl
import json
import os
import sys
import subprocess

import v4_award_queue as q


def submit(tag, minutes, args, device, after=None):
    ledger = q.LOG / "submitted.jsonl"
    matches = [
        r for r in map(json.loads, ledger.read_text().splitlines()) if r["tag"] == tag
    ]
    if matches:
        [record] = matches
        assert record["command"] == args
        return record["job"]
    count = sum(a[2] == "coe-ice" for a in q.queue())
    if count >= q.LIMIT - q.HEADROOM:
        raise RuntimeError(f"shared queue capacity reached at {count}, safe to resume")
    command = [sys.executable, "jobs/v4_submit.py", "--exclude", q.BAD]
    command += (
        ["--cpu", "--cpus", "4", "--mem", "24"]
        if device == "cpu"
        else ["--gpu", device, "--mem", "62", "--cpus", "5"]
    )
    if after:
        command += ["--after", ":".join(after)]
    job = subprocess.check_output(
        command + [tag, str(minutes), *args], text=True
    ).strip()
    assert job.isdigit()
    print(job, tag, flush=True)
    return job


def run(report):
    fixture = q.read(q.OUT / "teacher/absence/setup.json")
    assert all(v["n"] == 1024 for v in fixture["prompts"].values())
    jobs = []
    for seed in (0, 261101, 261102, 261103):
        for k in ("qwen3", "o37"):
            for a in ("aligned", "crossed") if seed else ("base",):
                name = f"{k}-{a}-{seed}"
                assert name in fixture["weights"]
                jobs.append(
                    submit(
                        "absent-" + name,
                        76,
                        ["python3", "-m", "v4.absence", k, a, str(seed)],
                        "h200" if k == "qwen3" else "h100",
                    )
                )
    if report:
        assert (q.ROOT / "src/v4/absence_report.py").is_file()
        submit("absent-report", 23, ["python3", "-m", "v4.absence_report"], "cpu", jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    os.chdir(q.ROOT)
    os.umask(0o077)
    with (q.LOG / "award.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.report)
