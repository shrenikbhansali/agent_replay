"""Finite ICE batches for check-in 1. Prints a plan unless --submit is explicit.

The default batch trains six balanced parents. A JSON list can replace it.
Rows are [name, gpu, minutes, train_argv, check_minutes, check_argv].
Use "{job}" as an entire argument for the training job ID in check_argv.
No shell commands, polling loop, background process or automatic retries.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs/checkin1"
WORKER = "src/parent921.py"


def starter():
    return [
        [f"b{m[-1]}s{s[-1]}", "h100", mins, [WORKER, "train", m, s, "B"],
         20, [WORKER, "verify", "{job}", m, s, "B"]]
        for s in ("92101", "92102", "92103")
        for m, mins in (("olmo1", 20), ("olmo7", 40))
    ]


def require(test, message):
    if not test:
        raise SystemExit(message)


def valid_label(name):
    return isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,27}", name)


def validate(rows):
    require(isinstance(rows, list) and rows, "Expected a nonempty JSON array")
    names, tasks = set(), set()
    for name, gpu, mins, fit, cpu, check in rows:
        require(valid_label(name) and name not in names, f"Bad or duplicate name {name}")
        names.add(name)
        require(gpu in ("h100", "h200"), "Only H100 and H200 supported")
        require(all(type(t) is int and 1 <= t <= limit for t, limit in ((mins,960),(cpu,1080))),
                "Wall time outside wrapper resources")
        for argv in (fit, check):
            require(isinstance(argv, list) and argv and all(isinstance(v,str) for v in argv),
                    "Expected an argument list")
            worker = (ROOT / argv[0]).resolve()
            require(worker.is_relative_to(ROOT/"src") and worker.suffix==".py" and worker.is_file(),
                    f"Missing local Python worker {worker}")
        require("{job}" not in fit and check.count("{job}")==1, "Missing or misplaced {job}")
        require(tuple(fit) not in tasks, "Duplicate fit")
        tasks.add(tuple(fit))
        if fit[0] == WORKER:
            _, mode, m, seed, arm = fit
            require(mode=="train" and gpu=="h100" and m in ("olmo1","olmo7")
                    and seed in [str(n) for n in range(92101,92106)]
                    and arm in ("B","X1","Y1","X2","Y2","X3","Y3")
                    and check == [WORKER,"verify","{job}",m,seed,arm],
                    "Invalid parent training or verification arguments")
            dest = ROOT/"results/program/921/parents"/m/seed/arm
            require(not dest.exists(), f"Inspect existing result {dest}")


def command(tag, row, parent=None, exclude=None):
    name, gpu, mins, fit, cpu, check = row
    label = f"ci1-{tag}-{name}"
    args = ["sbatch", "--parsable", f"--chdir={ROOT}",
            f"--output=logs/checkin1/{tag}/%x-%j.log"]
    if parent is None:
        if exclude:
            args.append(f"--exclude={exclude}")
        return args + [f"--job-name={label}", f"--gres=gpu:{gpu}:1", f"--time={mins}",
                       "jobs/run.sh", *fit]
    return args + [f"--job-name={label}-v", f"--dependency=afterok:{parent}",
                   "--kill-on-invalid-dep=yes", f"--time={cpu}", "jobs/torchbig.sh",
                   *(parent if a=="{job}" else a for a in check)]


def live():
    out = subprocess.check_output(["squeue","-r","-h","-u",os.environ["USER"],
                                   "-o","%i|%j|%T|%P|%b"], text=True)
    return [line.split("|") for line in out.splitlines() if line.strip()]


def append(f, **record):
    f.write(json.dumps(record, sort_keys=True)+"\n")
    f.flush()
    os.fsync(f.fileno())


def send(f, argv):
    # Save the exact request before sbatch. A timeout can follow a successful submission.
    append(f, request=argv)
    reply = subprocess.check_output(argv, text=True, timeout=60).strip()
    job = reply.split(";")[0]
    require(job.isdecimal(), f"Ambiguous receipt {reply!r}. Reconcile by job name.")
    append(f, accepted=job, reply=reply)
    print(job, shlex.join(argv), flush=True)
    return job


def submit(tag, rows, lanes, exclude=None):
    LOGS.mkdir(exist_ok=True, parents=True)
    with (LOGS/".submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        validate(rows)
        active = live()
        require(len(active)+2*len(rows)<=50, "Insufficient queue space including CPU verifiers")
        # During GPU execution no checked directory exists yet. Check previous
        # manifests as well so a new tag cannot silently repeat a live fit.
        queued = {r[1] for r in active}
        fits = {tuple(r[3]) for r in rows}
        for receipt in LOGS.glob("*/receipts.jsonl"):
            with receipt.open() as f:
                old = json.loads(next(f))
            for row in old["manifest"]:
                label = f"ci1-{old['tag']}-{row[0]}"
                require(tuple(row[3]) not in fits or queued.isdisjoint({label,label+"-v"}),
                        f"Inspect live job {label} before retrying")
        gpu_jobs = sum("gpu" in partition or "gpu" in gres
                       for _,_,_,partition,gres in active)
        require(gpu_jobs+len(rows)<=lanes, "Wait for a GPU slot or split this batch")
        require(sum(r[2] for r in rows)<=1920, "Split long reservations into smaller batches")
        require((ROOT/".cache/runtime.tar").is_file(), "Check the bundled runtime")
        if any(row[3][0]==WORKER for row in rows):
            require(sys.version_info >= (3,11), "First source env/activate.sh")
            subprocess.run([sys.executable, "-B", WORKER, "preflight"], check=True)
        batch = LOGS/tag
        batch.mkdir(exist_ok=False)
        sources = {argv[0] for row in rows for argv in (row[3],row[5])}
        sources.update(("jobs/checkin1.py","jobs/run.sh","jobs/torchbig.sh","env/activate.sh"))
        sums = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(sources)}
        with (batch/"receipts.jsonl").open("x") as f:
            append(f, tag=tag, manifest=rows, files=sums, initial_queue=active)
            for row in rows:
                job = send(f, command(tag,row,exclude=exclude))
                send(f, command(tag,row,job))


def status(tag):
    paths = sorted(LOGS.glob("*/receipts.jsonl")) if tag=="all" else [LOGS/tag/"receipts.jsonl"]
    ids = []
    for path in paths:
        require(path.is_file(), f"Missing {path}")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        ids.extend(r["accepted"] for r in records if "accepted" in r)
        if records and "request" in records[-1]:
            print("AMBIGUOUS, reconcile by job name",shlex.join(records[-1]["request"]))
        if records and len(records) != 1+4*len(records[0]["manifest"]):
            print("PARTIAL batch",path)
    seconds, found = 0, set()
    for first in range(0,len(ids),250):
        out = subprocess.check_output(["sacct","-nXP","-j",",".join(ids[first:first+250]),
            "-o","JobIDRaw,JobName%80,State,ExitCode,ElapsedRaw,AllocTRES"],text=True)
        for line in out.splitlines():
            jid,name,state,code,elapsed,resources = line.split("|")
            require(jid in ids and jid not in found, f"Check accounting for {jid}")
            found.add(jid)
            gpus = dict(r.split("=",1) for r in resources.split(",") if "=" in r)
            seconds += int(elapsed)*int(gpus.get("gres/gpu","0"))
            print(jid,name,state,code,elapsed)
    print("Recorded elapsed GPU-hours for selected receipts",round(seconds/3600,4))
    if set(ids)-found:
        print("Missing from sacct, reconcile",sorted(set(ids)-found))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--lanes",type=int,default=8,help="planning limit for active + pending GPU jobs")
    parser.add_argument("--exclude",type=str,default=None,help="optional slurm node exclude list for GPU jobs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit",action="store_true")
    mode.add_argument("--status",action="store_true")
    args = parser.parse_args()
    require(valid_label(args.tag), "Use a short alphanumeric batch tag")
    if args.status:
        return status(args.tag)
    require(args.tag!="all", "Reserved tag")
    rows = json.loads(args.manifest.read_text()) if args.manifest else starter()
    validate(rows)
    require(not (LOGS/args.tag).exists(),"Existing tag. Inspect --status and reconcile first.")
    print(len(rows),"GPU fits and",len(rows),"CPU checks, requested GPU-minutes",sum(r[2] for r in rows))
    if args.submit:
        return submit(args.tag,rows,args.lanes,exclude=args.exclude)
    print("DRY RUN")
    for row in rows:
        print(shlex.join(command(args.tag,row,exclude=args.exclude)))
        print(shlex.join(command(args.tag,row,"GPU_ID")))


if __name__=="__main__":
    os.chdir(ROOT)
    os.umask(0o077)
    main()
