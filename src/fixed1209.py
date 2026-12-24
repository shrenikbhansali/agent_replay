"""Registered 1209 worker with the dated SQLite clock amendment, only on BIRD CPU checks."""
import os
from pathlib import Path
import sqlite3
import sys

import assess1209 as u
import clockaudit1209 as audit
from assess1209 import e, OUT, ROOT, sha, load, freeze, tasks
from sqlite_clock1209 import frozen, EPOCH

# All and only the pre-amendment BIRD student GPU jobs. Queries did not change.
LEGACY = {"7937130": "bx234", "7937166": "bx235", "7937633": "bx241", "7938056": "bx242"}


def pins():
    audit.required()
    return {**audit.sources(), e.localpath(audit.AUDIT): sha(audit.AUDIT),
            e.localpath(Path(__file__)): sha(Path(__file__))}


def evidence(task):
    tag, job, original = task["tag"], task["job"], task["verifier"]
    assert LEGACY[job] == tag
    filename, = list((ROOT / "logs/checkin1" / tag).glob(f"*-v-{original}.log"))
    notice = filename.read_text()
    assert "File " in notice and "native1209.py" in notice and "AssertionError" in notice
    assert "assert state==ref['status']" in notice
    assert f"check {job} " in notice and f"Job ID:        {original}" in notice
    return dict(tag=tag, original=original, failure=sha(filename), manifest=task["manifest"],
                receipts=sha(ROOT / "logs/checkin1" / tag / "receipts.jsonl"))


def prior(job):
    tag = LEGACY[job]
    task, = [t for t in tasks([tag], "assess1209") if t["job"] == job]
    assert task["args"][0] == "bird" and task["args"][3] != "draft"
    return task


def verify(args, job, retry=None):
    e.cpu()
    assert args[0] == "bird" and args[3] != "draft"
    assert (job in LEGACY) == (retry is not None)
    lock = pins()
    node = OUT / job
    before = sha(node / "complete.json")
    assert not any((node / name).exists() for name in ["grades.json", "scores.json", "checked.json"])
    with frozen():
        u.run(args, job, True)
    assert pins() == lock and before == sha(node / "complete.json")
    rec = load(node / "checked.json")
    check = os.environ["SLURM_JOB_ID"]
    assert rec["verifier"] == check and rec["receipt"] == before
    if retry:
        assert check != retry["original"]
    stamp = dict(job=job, verifier=check, worker=lock, generation=before, receipt=sha(node/"checked.json"),
                 clock=EPOCH, replacement=retry)
    freeze(node / "clock.json", stamp)


def checked(task):
    """Require and retain both verifier identities for every repaired job."""
    job = task["job"]
    node = OUT / job
    record = load(node / "clock.json")
    assert record["job"] == job and record["worker"] == pins()
    assert record["clock"] == EPOCH and record["receipt"] == sha(node/"checked.json")
    assert record["generation"] == sha(node/"complete.json")
    if job in LEGACY:
        assert task == prior(job) and record["replacement"] == evidence(task)
        assert record["verifier"] != task["verifier"]
        # This is a second, explicitly identified CPU job on the original GPU outputs.
        effective = dict(task, failed_verifier=task["verifier"], verifier=record["verifier"])
    else:
        assert not record["replacement"] and record["verifier"] == task["verifier"]
        effective = dict(task)
    return dict(effective, clock=sha(node/"clock.json"))


if __name__ == "__main__":
    os.umask(0o077)
    op = sys.argv[1]
    if op == "retry":
        assert len(sys.argv) == 3
        task = prior(sys.argv[2])
        verify(task["args"], task["job"], evidence(task))
    elif op == "run":
        args = sys.argv[2:]
        assert args[0] == "bird" and args[3] != "draft"
        pins()
        u.run(args, os.environ["SLURM_JOB_ID"], False)
    elif op == "check":
        verify(sys.argv[3:], sys.argv[2])
    else:
        raise ValueError(op)
