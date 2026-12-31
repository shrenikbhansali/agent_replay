"""Bounded ICE dispatcher. Inspect by default, --start starts a single chain of CPU ticks."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import datetime
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs/v4"
W = ROOT / ".bench/oral/award"
OUT = ROOT / "runs/v4/award"
SEEDS = (258101, 258102, 258103)
STUDENTS = ("qwen3", "o37")
BAD = "atl1-1-03-011-13-0,atl1-1-03-014-16-0"
MAX_TICKS = 360
LIMIT = 50
# Keep room for the other worktree and avoid racing an unrelated submission.
HEADROOM = 5


def available(used):
    """Capacity after reserving the successor and shared queue headroom."""
    return max(0, LIMIT - used - 1 - HEADROOM)


def read(p):
    return json.loads(p.read_bytes())


def node(tag, out, minutes, cmd, parents=(), device="h200"):
    return dict(
        tag="award-" + tag,
        out=str(Path(out).relative_to(ROOT)),
        minutes=minutes,
        cmd=cmd.split(),
        parents=["award-" + p for p in parents],
        device=device,
    )


def plan():
    for domain, code, n in [("math", "m", 8), ("code", "c", 2)]:
        for i in range(n):
            yield node(
                f"draw-{code}{i}",
                OUT / domain / f"{i}.json",
                30 if code == "m" else 32,
                f"python3 -m v4.award_collect {domain} {i}",
                device="h100" if i % 2 == 0 else "h200",
            )
        for j in range(n // 2):
            yield node(
                f"j-{code}{j}",
                OUT / f"judge-{domain}/{j}.json",
                38 if code == "m" else 32,
                f"python3 -m v4.award_collect judge-{domain} {j}",
                [f"draw-{code}{i}" for i in (2 * j, 2 * j + 1)],
            )
        yield node(
            "bank-" + code,
            W / f"{domain}-bank.json",
            16 if code == "m" else 60,
            f"python3 -m v4.award_bank {domain}",
            [f"j-{code}{i}" for i in range(n // 2)],
            "cpu",
        )
    for k in STUDENTS:
        yield node(
            "smoke-" + k,
            OUT / f"smoke/{k}/complete.json",
            10,
            f"python3 tests/smoke_v4_award.py {k}",
        )
    screen = []
    for seed in SEEDS:
        for arm in ("logged", "full"):
            for key in STUDENTS:
                name = f"{key}-{arm}-{seed}"
                screen.append("scr-" + name)
                yield dict(
                    node(
                        "scr-" + name,
                        OUT / f"screen/{name}/complete.json",
                        245,
                        f"python3 -m v4.award_screen {key} {arm} {seed}",
                        ["bank-m", "smoke-qwen3", "smoke-o37"],
                    ),
                    gate=[".bench/oral/award/math-bank.json", "released"],
                )
    yield node(
        "scr-report",
        OUT / "screen/report.json",
        20,
        "python3 -m v4.award_screen report",
        screen,
        "cpu",
    )
    # Extra locked studies are loaded atomically, never from model outputs.
    for mod in (
        "v4_award_controls",
        "v4_award_follow",
        "v4_award_replay",
        "v4_award_endorse",
        "v4_award_suggestion",
        "v4_award_language",
        "v4_award_curve",
        "v4_award_boundary",
    ):
        if (ROOT / f"jobs/{mod}.py").exists():
            import importlib

            yield from importlib.import_module(mod).tasks(node, W, OUT)


def command(*args):
    # Read-only Slurm queries can fail during short control-plane outages.
    assert args[0] in ("squeue", "sacct")
    for i in range(3):
        try:
            return subprocess.check_output(args, text=True, timeout=32)
        except subprocess.SubprocessError:
            if i == 2:
                raise
            time.sleep(5 * (i + 1))


def queue():
    rows = command("squeue", "--me", "-rh", "-o", "%i|%j|%q|%T").splitlines()
    return [r.split("|") for r in rows if r]


def history():
    tags = defaultdict(list)
    files = (LOG / "submitted.jsonl", LOG / "award-recovered.jsonl")
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if '"award-' not in line:
                continue
            x = json.loads(line)
            if x["tag"].startswith("award-"):
                tags[x["tag"]].append(x)
    for records in tags.values():
        records.sort(key=lambda x: int(x["job"]))
    return tags


def status(records):
    ids = [v["job"] for batch in records.values() for v in batch]
    if not ids:
        return {}
    rows = command(
        "sacct", "-nXP", "-j", ",".join(ids), "-o", "JobId,State"
    ).splitlines()
    return {r.split("|")[0]: r.split("|")[1].split()[0] for r in rows if "|" in r}


def recover(tag, cmd, minutes, gpu):
    """After an uncertain sbatch return, reconcile the unique job name first."""
    time.sleep(12)
    seen = {r["job"] for r in history()[tag]}
    current = {jid for jid, name, _, _ in queue() if name == "v4-" + tag}
    rows = command(
        "sacct", "-nXP", "--name=v4-" + tag, "-S", "now-20minutes", "-o", "JobID"
    ).splitlines()
    new = (current | {r.strip() for r in rows if r.strip().isdigit()}) - seen
    if len(new) != 1:
        raise RuntimeError(f"uncertain submission {tag}, inspect accounting")
    job = new.pop()
    with (LOG / "award-recovered.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(
                    job=job,
                    tag=tag,
                    minutes=minutes,
                    command=cmd,
                    gpu=gpu,
                    reconciled=True,
                )
            )
            + "\n"
        )
    return job


def submit(tag, device, minutes, cmd, delay=0):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "SBATCH_"))
        and k not in ("LD_PRELOAD", "V4_LOCAL")
    }
    env["V4_EXCLUDE"] = BAD
    opts = ["--cpu"] if device == "cpu" else ["--gpu", device]
    if tag.startswith("award-tick-"):
        env["V4_LOCAL"] = "no"
        if delay:
            opts += ["--begin-minutes", str(delay)]
        opts += ["--mem", "2", "--cpus", "1"]
    try:
        job = subprocess.check_output(
            [sys.executable, "jobs/v4_submit.py", *opts, tag, str(minutes), *cmd],
            text=True,
            env=env,
            timeout=60,
        ).strip()
        assert job.isdigit()
    except (subprocess.SubprocessError, AssertionError):
        job = recover(tag, cmd, minutes, None if device == "cpu" else device)
    print("queued", tag, job, flush=True)
    return job


def classify(graph, hist, states, active):
    outcome = {}
    for spec in graph:
        tag = spec["tag"]
        assert tag not in outcome
        past = hist.get(tag, [])
        assert all(entry["command"] == spec["cmd"] for entry in past), tag
        last = states.get(past[-1]["job"], "UNKNOWN") if past else "NEW"
        parents = [outcome[k] for k in spec["parents"]]
        if tag in active:
            state = "active"
        elif (ROOT / spec["out"]).exists() and last == "COMPLETED":
            state = "complete"
        elif any(p in ("stopped", "failed") for p in parents):
            state = "stopped"
        elif any(p != "complete" for p in parents):
            state = "waiting"
        elif any(not (ROOT / p).exists() for p in spec.get("external", [])):
            state = "waiting"
        elif any(not read(ROOT / p)[field] for p, field in spec.get("checks", [])):
            state = "stopped"
        elif "gate" in spec and not read(ROOT / spec["gate"][0])[spec["gate"][1]]:
            state = "stopped"
        elif last == "NEW":
            state = "ready"
        elif (
            last in ("CANCELLED", "DEPENDENCY")
            and past[-1].get("after")
            and len(past) < 3
        ):
            # A cancelled dependency after a parent was recovered.
            state = "ready"
        elif (
            last in ("TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL") and len(past) < 3
        ):
            state = "retry"
        elif last in ("PENDING", "RUNNING", "COMPLETING", "UNKNOWN", "CONFIGURING"):
            state = "accounting"
        else:
            state = "failed"
        outcome[tag] = state
    return outcome


def dispatch(step=None):
    os.chdir(ROOT)
    os.umask(0o077)
    with (LOG / "award.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (LOG / "award.stop").exists():
            print("Paused by operator")
            return
        entries = queue()
        used = sum(q == "coe-ice" for _, _, q, _ in entries)
        me = os.environ.get("SLURM_JOB_ID")
        active = {
            name[3:]
            for jid, name, _, _ in entries
            if jid != me and name.startswith("v4-award-")
        }
        if step is not None and any(name.startswith("award-tick-") for name in active):
            print("another dispatcher already queued")
            return
        hist = history()
        graph = list(plan())
        states = status(hist)
        outcome = classify(graph, hist, states, active)
        print("queue", used, "tasks", dict(Counter(outcome.values())), flush=True)
        for tag, state in outcome.items():
            if state in ("failed", "retry", "ready"):
                print(tag, state)
        if step is None:
            return
        pending = any(
            s in ("active", "waiting", "ready", "retry", "accounting")
            for s in outcome.values()
        )
        if not pending or step >= MAX_TICKS:
            print("terminal or bounded stop", step)
            return
        # Reserve the successor first. Crashes or transient RPC errors during work
        # submission cannot create a second controller or lose subsequent releases.
        if used >= LIMIT:
            raise RuntimeError("no slot for successor")
        submit(
            f"award-tick-{step+1:03d}",
            "cpu",
            7,
            ["/usr/bin/python3", "jobs/v4_award_queue.py", "--tick", str(step + 1)],
            (5 if step < 32 else 12) if step else 2,
        )
        free = available(used)
        issued = {}

        def priority(spec):
            tag = spec["tag"]
            if outcome[tag] == "retry" or spec["device"] == "cpu":
                return 0
            if tag.startswith(("award-scr-", "award-alt-", "award-j-", "award-draw-")):
                return 1
            if tag.startswith(
                (
                    "award-mix-",
                    "award-replay-",
                    "award-combine-pilot-",
                    "award-transfer-",
                    "award-func-",
                    "award-labels-",
                )
            ):
                return 2
            return 3

        for spec in sorted(graph, key=priority):
            tag = spec["tag"]
            if free <= 0:
                break
            if outcome[tag] not in ("ready", "retry"):
                continue
            mins = spec["minutes"]
            if outcome[tag] == "retry":
                mins = min(780, mins * 2 ** len(hist[tag]))
            issued[tag] = submit(tag, spec["device"], mins, spec["cmd"])
            free -= 1
        with (LOG / "award-ticks.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        step=step,
                        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        used=used,
                        outcome=outcome,
                        issued=issued,
                    )
                )
                + "\n"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--start", action="store_true")
    group.add_argument("--tick", type=int)
    a = ap.parse_args()
    dispatch(0 if a.start else a.tick)
