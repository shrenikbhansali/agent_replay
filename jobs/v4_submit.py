"""Submit one ICE job and log the invocation. Launch from the v4 root."""

import argparse
import datetime
import json
import os
import pathlib
import re
import subprocess

p = argparse.ArgumentParser()
p.add_argument("--cpu", action="store_true")
p.add_argument("--cpus", type=int, default=6)
p.add_argument("--mem", type=int, default=48)
p.add_argument("--gpu", choices=["h100", "h200"])
p.add_argument("--after")
p.add_argument("--begin-minutes", type=int)
p.add_argument("--exclude", default=os.environ.get("V4_EXCLUDE") or None)
p.add_argument("tag")
p.add_argument("minutes", type=int)
p.add_argument("command", nargs=argparse.REMAINDER)
a = p.parse_args()
assert re.fullmatch("[A-Za-z0-9_.-]+", a.tag) and a.command
root = pathlib.Path(__file__).resolve().parents[1]
os.chdir(root)
log = root / "logs/v4"
log.mkdir(parents=True, exist_ok=True)
cmd = [
    "sbatch",
    "--parsable",
    "--account=ece",
    "--qos=coe-ice",
    "--partition=" + ("ice-cpu" if a.cpu else "coe-gpu"),
    "--nodes=1",
    "--ntasks=1",
    "--cpus-per-task=" + str(a.cpus),
    "--mem=" + str(a.mem) + "G",
    "--time=" + str(a.minutes),
    "--job-name=v4-" + a.tag,
    "--output=" + str(log / (a.tag + "-%j.log")),
]
# These checks reconstruct a previously saved floating-point report exactly.
# The six judge certificates used cpu-gnr. A replay on cpu-small reproduced
# all six exactly. Other NumPy CPU implementations differed in the last bit.
if a.cpu and a.tag.startswith(
    ("chooser-", "fore-", "jlet-", "verify-chooser-", "seq-", "judge-", "letter-order-")
):
    os.environ.setdefault("SBATCH_CONSTRAINT", "cpu-gnr|cpu-small")
if not a.cpu:
    cmd.append("--gres=gpu:" + (a.gpu + ":" if a.gpu else "") + "1")
if a.exclude and not a.cpu:
    cmd.append("--exclude=" + a.exclude)
if a.begin_minutes:
    assert 0 < a.begin_minutes <= 1440
    cmd.append(f"--begin=now+{a.begin_minutes}minutes")
if a.after:
    cmd.extend(["--dependency=afterok:" + a.after, "--kill-on-invalid-dep=yes"])
cmd.extend(["jobs/v4_ice.sh", *a.command])
job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
assert job.isdigit()
with (log / "submitted.jsonl").open("a") as f:
    f.write(
        json.dumps(
            dict(
                job=job,
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                **vars(a),
            )
        )
        + "\n"
    )
print(job)
