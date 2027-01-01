"""Finite ICE queue for the registered advice experiment. Default is read-only."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from v4_award_queue import BAD, available, command, queue

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/v4/signed_advice"
LOG = ROOT / "logs/v4"
ANCHOR = ROOT / "results/v4/signed_advice"
LIMIT = 290
READERS = ("o37", "qwen3")
SOURCES = ("ms24", "o332", "common")


def graph():
    book = json.loads((ANCHOR / "enrollment.json").read_text())["packs"]
    assert book["o37"].keys() == book["qwen3"].keys()

    def node(tag, out, parents, cmd, mins, device="cpu"):
        return dict(
            tag="sign-" + tag, out=out, needs=parents, cmd=cmd, mins=mins, device=device
        )

    # Externally submitted jobs, including the first seed, live in the same ledger.
    specs = {}

    def add(rec):
        assert rec["tag"] not in specs
        specs[rec["tag"]] = rec
        return rec["tag"]

    add(
        node(
            "enroll",
            ANCHOR / "enrollment.json",
            [],
            ["python3", "-m", "v4.signed_advice"],
            30,
        )
    )
    shards = []
    for m in ("gr8", "ms24"):
        for j in range(4):
            tag = f"bank-{m}-{j}"
            shards.append(
                add(
                    node(
                        tag,
                        ROOT / f"runs/v4/signed_bank/{m}-{j}/complete.json",
                        [],
                        ["python3", "-m", "v4.signed_bank", m, str(j)],
                        44,
                        "h100" if m == "gr8" else "h200",
                    )
                )
            )
    add(
        node(
            "check",
            ANCHOR / "o37.json",
            shards,
            ["python3", "-m", "v4.signed_data"],
            55,
        )
    )
    advisers = [
        add(
            node(
                "adviser-" + m,
                ANCHOR / (m + "-adviser.json"),
                ["sign-check"],
                ["python3", "-m", "v4.signed_adviser", m],
                38,
                gpu,
            )
        )
        for m, gpu in [("o37", "h100"), ("o332", "h200")]
    ]
    fits = defaultdict(list)
    tests = defaultdict(list)
    primaries = {}
    samples = []
    for i in range(20):
        seed = str(270201 + i)
        for src in SOURCES:
            for arm in book["o37"][src].get(seed, {}):
                for r in READERS:
                    ident = [r, src, arm, seed]
                    name = "-".join(ident)
                    dev = WORK / "fits" / name / "complete.json"
                    done = WORK / "transfer" / name / "complete.json"
                    device = "h100" if r == "o37" else "h200"
                    if i < 3:
                        tag = add(
                            node(
                                "fit-" + name,
                                dev,
                                ["sign-enroll"],
                                ["python3", "-m", "v4.signed_run", *ident],
                                55,
                                device,
                            )
                        )
                        fits[r, src].append(tag)
                    if i == 5 and (src, arm) in [("ms24", "keep"), ("common", "low")]:
                        primaries[name] = add(
                            node(
                                "test-" + name,
                                done,
                                ["sign-check", "sign-enroll"],
                                ["python3", "-m", "v4.signed_apply", *ident],
                                85,
                                device,
                            )
                        )
                    samples.append((i, src, r, name, ident, done, device))
    for r in READERS:
        parents = [k for n, k in primaries.items() if n.startswith(r + "-")]
        assert len(parents) == 2
        add(
            node(
                "verify-" + r,
                WORK / f"verified-{r}.json",
                parents,
                ["python3", "-m", "v4.signed_report", r, "check"],
                50,
            )
        )
    assert len(samples) == 380
    for i, src, r, name, ident, done, device in samples:
        if name in primaries:
            tag = primaries[name]
        else:
            parents = ["sign-verify-" + r]
            if i < 3:
                parents.append("sign-fit-" + name)
            tag = add(
                node(
                    "test-" + name,
                    done,
                    parents,
                    ["python3", "-m", "v4.signed_apply", *ident],
                    100 if i in (3, 4) else 85,
                    device,
                )
            )
        tests[r, src].append(tag)
        if 3 <= i < 5:
            fits[r, src].append(tag)
    for r in READERS:
        for s in SOURCES:
            for mode, parents in [
                ("development", fits[r, s]),
                ("transfer", tests[r, s] + advisers),
            ]:
                name = f"{r}-{s}-{mode}"
                add(
                    node(
                        "report-" + name,
                        WORK / (name + ".json"),
                        parents,
                        ["python3", "-m", "v4.signed_report", r, s, mode],
                        120,
                    )
                )
    # The proposal-free pilot shares adapters, not responses, with the main study.
    # A failed pilot must not hold up the main analyses or vice versa.
    table = add(
        node(
            "tables",
            ANCHOR / "tables.json",
            [],
            ["python3", "-m", "v4.signed_tables"],
            30,
        )
    )
    table_runs = []
    for r in READERS:
        gpu = "h100" if r == "o37" else "h200"
        pilot = [("base", "base", "0", [])]
        for i in range(5):
            for src in SOURCES[:2]:
                for arm in ("keep", "redraw"):
                    seed = str(270201 + i)
                    stage = "fit" if i < 3 else "test"
                    pilot.append(
                        (src, arm, seed, [f"sign-{stage}-{r}-{src}-{arm}-{seed}"])
                    )
        for src, arm, seed, parents in pilot:
            ident = [r, src, arm, seed]
            uid = "-".join(ident)
            table_runs.append(
                add(
                    node(
                        "cue-" + uid,
                        WORK / "tables" / uid / "complete.json",
                        [table, *parents],
                        ["python3", "-m", "v4.signed_table_run", *ident],
                        38,
                        gpu,
                    )
                )
            )
    assert len(table_runs) == 42
    add(
        node(
            "table-report",
            WORK / "tables" / "report.json",
            table_runs,
            ["python3", "-m", "v4.signed_table_report"],
            90,
        )
    )
    for mode in ("development", "transfer"):
        parents = [f"sign-report-{r}-{src}-{mode}" for r in READERS for src in SOURCES]
        add(
            node(
                "summary-" + mode,
                WORK / f"summary-{mode}.json",
                parents,
                ["python3", "-m", "v4.signed_summary", mode],
                15,
            )
        )
    # Matched teachers use their own shared-support training draws.
    for r in READERS:
        tags = []
        for i in range(270301, 270311):
            for arm in ("o332", "ms24", "fair"):
                uid = f"{r}-{arm}-{i}"
                tags.append(
                    add(
                        node(
                            "matched-" + uid,
                            WORK / "matched" / uid / "complete.json",
                            ["sign-verify-" + r],
                            [
                                "python3",
                                "-m",
                                "v4.same_acceptance",
                                "run",
                                r,
                                arm,
                                str(i),
                            ],
                            90,
                            "h100" if r == "o37" else "h200",
                        )
                    )
                )
        add(
            node(
                "matched-readout-" + r,
                WORK / "matched" / (r + ".json"),
                tags,
                ["python3", "-m", "v4.same_acceptance", "report", r],
                120,
            )
        )
    # Post hoc first-line analysis has no edges back into the original studies.
    line_card = add(
        node(
            "line-input",
            ANCHOR / "lines.json",
            ["sign-check"],
            ["python3", "-m", "v4.signed_line", "prepare"],
            55,
        )
    )
    per_panel = defaultdict(list)
    first = {}

    def line_eval(r, src, arm, seed, parent):
        ident = [r, src, arm, seed]
        name = "-".join(ident)
        parents = [line_card, parent]
        if r in first:
            parents.append(first[r])
        tag = add(
            node(
                "line-" + name,
                WORK / "line" / name / "complete.json",
                parents,
                ["python3", "-m", "v4.signed_line", "apply", *ident],
                58,
                "h100" if r == "o37" else "h200",
            )
        )
        first.setdefault(r, tag)
        per_panel[r, src].append(tag)

    for i, src, r, name, ident, done, device in samples:
        parent = ("sign-fit-" if i < 3 else "sign-test-") + name
        line_eval(*ident, parent)
    for r in READERS:
        for i in range(270301, 270311):
            for arm in ("o332", "ms24", "fair"):
                line_eval(r, "matched", arm, str(i), f"sign-matched-{r}-{arm}-{i}")
    assert sum(map(len, per_panel.values())) == 440
    for (r, src), tags in per_panel.items():
        add(
            node(
                f"line-grade-{r}-{src}",
                WORK / "line" / f"{r}-{src}.json",
                tags,
                ["python3", "-m", "v4.signed_line", "report", r, src],
                150,
            )
        )
    return specs


def ledger():
    hist = defaultdict(list)
    for line in (LOG / "submitted.jsonl").read_text().splitlines():
        if '"sign-' not in line:
            continue
        item = json.loads(line)
        if item["tag"].startswith("sign-"):
            hist[item["tag"]].append(item)
    return hist


def status(specs, hist, entries):
    current = {name[3:] for _, name, _, _ in entries if name.startswith("v4-sign-")}
    unresolved = []
    state = {}
    for tag, job in specs.items():
        if tag in current:
            state[tag] = "active"
        elif hist[tag] and job["out"].is_file():
            state[tag] = "complete"
        elif hist[tag]:
            unresolved.append(hist[tag][-1]["job"])
    jobs = {}
    if unresolved:
        text = command("sacct", "-nXP", "-j", ",".join(unresolved), "-o", "JobID,State")
        jobs = {
            p.split("|")[0]: p.split("|")[1].split()[0]
            for p in text.splitlines()
            if "|" in p
        }
    for tag, job in specs.items():
        if tag in state:
            continue
        parents = [state[p] for p in job["needs"]]
        if hist[tag]:
            last = jobs.get(hist[tag][-1]["job"], "UNKNOWN")
            if last in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "UNKNOWN"):
                val = "accounting"
            elif (
                last in ("NODE_FAIL", "BOOT_FAIL", "TIMEOUT", "PREEMPTED")
                and len(hist[tag]) < 3
            ):
                val = "retry"
            else:
                val = "failed"
        elif any(p in ("failed", "stopped") for p in parents):
            val = "stopped"
        elif all(p == "complete" for p in parents):
            val = "ready"
        else:
            val = "waiting"
        state[tag] = val
    return {tag: state[tag] for tag in specs}


def submit(tag, device, minutes, cmd, tick=False):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "SBATCH_"))
        and k not in ("LD_PRELOAD", "V4_LOCAL")
    }
    env["V4_EXCLUDE"] = BAD
    opts = ["--cpu"] if device == "cpu" else ["--gpu", device]
    if tick:
        env["V4_LOCAL"] = "no"
        opts += ["--begin-minutes", "5", "--mem", "2", "--cpus", "1"]
    job = subprocess.check_output(
        [sys.executable, "jobs/v4_submit.py", *opts, tag, str(minutes), *cmd],
        env=env,
        text=True,
    ).strip()
    assert job.isdigit()
    print(tag, job, flush=True)
    return job


def disk_allowance(entries):
    # Reserve 3 GiB for receipts and unrelated jobs plus 240 MiB per live writer.
    try:
        info = subprocess.check_output(
            ["lfs", "quota", "-u", os.environ["USER"], "/storage/ice1"],
            timeout=20,
            text=True,
        )
        data = next(
            line.split()
            for line in info.splitlines()
            if line.strip().startswith("/storage/ice1 ")
        )
        free = int(data[3].strip("*")) - int(data[1].strip("*"))
    except (
        StopIteration,
        IndexError,
        KeyError,
        ValueError,
        OSError,
        subprocess.SubprocessError,
    ):
        print("account quota unavailable", flush=True)
        return 45
    writers = sum(
        name.startswith(("v4-sign-fit-", "v4-sign-test-", "v4-sign-matched-"))
        for _, name, _, _ in entries
    )
    return max(0, (free - 3 * 1024**2) // (240 * 1024) - writers)


def dispatch(step=None):
    os.chdir(ROOT)
    os.umask(0o077)
    with (LOG / "signed.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        entries = queue()
        specs = graph()
        hist = ledger()
        states = status(specs, hist, entries)
        print("status", Counter(states.values()), flush=True)
        for tag, v in states.items():
            if v == "failed":
                print(tag, v, hist[tag][-1]["job"])
        if step is None:
            return
        if (LOG / "signed.stop").exists() or step >= LIMIT:
            return
        if not set(states.values()) & {
            "waiting",
            "active",
            "accounting",
            "retry",
            "ready",
        }:
            return
        me = os.getenv("SLURM_JOB_ID")
        if any(
            name.startswith("v4-sign-tick-") and jid != me
            for jid, name, _, _ in entries
        ):
            print("successor already active")
            return
        used = sum(q == "coe-ice" for _, _, q, _ in entries)
        assert used < 50
        submit(
            f"sign-tick-{step+1:03d}",
            "cpu",
            8,
            ["/usr/bin/python3", "jobs/v4_signed_queue.py", "--tick", str(step + 1)],
            True,
        )
        left = min(available(used), disk_allowance(entries))

        def priority(tag):
            if specs[tag]["device"] == "cpu":
                return 0
            if tag.startswith("sign-test-") and tag.endswith("-270206"):
                return 1
            if tag.startswith("sign-test-") and tag.endswith("-270201"):
                return 2
            if tag.startswith("sign-cue-") and tag.endswith("-0"):
                return 2
            if tag.startswith("sign-cue-") and tag.endswith("-270201"):
                return 3
            if tag.startswith("sign-line-") and tag.endswith("-270201"):
                return 3
            if tag.startswith("sign-matched-") and tag.endswith("-270301"):
                return 3
            return 4

        for tag in sorted(states, key=priority):
            if left <= 0:
                break
            if states[tag] not in ("ready", "retry"):
                continue
            v = specs[tag]
            mins = min(v["mins"] * 2 ** len(hist[tag]), 240)
            submit(tag, v["device"], mins, v["cmd"])
            left -= 1
        with (LOG / "signed-ticks.jsonl").open("a") as log:
            log.write(json.dumps(dict(step=step, job=me, states=states)) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    opts = cli.add_mutually_exclusive_group()
    opts.add_argument("--start", action="store_true")
    opts.add_argument("--tick", type=int)
    args = cli.parse_args()
    dispatch(0 if args.start else args.tick)
