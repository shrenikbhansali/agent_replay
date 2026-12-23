"""New initializations of the 834 four-display development learners.

The old training schedule, manifests, frozen data and verifier are unchanged.
Only the adapter seed changes within an arm. Each seed owns separate outputs.
"""
import sqlite3  # Load the system library before the training stack.
import os
import sys
from pathlib import Path

import serve834 as base
from joint674 import view


ROOT = base.ROOT
OUT = ROOT / "results/program/921/parents"
SEEDS = ("92101", "92102", "92103", "92104", "92105")


def config(model, seed, arm):
    if seed not in SEEDS:
        raise ValueError(f"Unknown parent seed {seed}")
    a = base.config(model, "0", arm)
    a.seed = int(seed)
    return a


def dest(a):
    return OUT / a.m / str(a.seed) / a.policy


def folder(a, job):
    return ROOT / "runs" / f"parent921_{a.m}_{a.seed}_{a.policy}_{job}"


def pins(a):
    stamp = base.pins(a)
    for p in (Path(__file__).resolve(), ROOT / "notes/921_parents_pre.md"):
        stamp["files"][str(p.relative_to(ROOT))] = base.sha(p)
    return stamp


# Use the same bindings for both processes, including the final certificate readback.
origin = view(base.origin, folder=folder, pins=pins)
access = view(base.access, dest=dest, origin=origin)
run = view(base.run, config=config, pins=pins, folder=folder, dest=dest,
           origin=origin, access=access)


def checkpoint(model, seed, arm="B"):
    """Resolve only an independently verified final adapter."""
    a = config(model, seed, arm)
    _, seal, receipt = access(a)
    check = base.load(dest(a) / "checked.json")
    assert check["verifier"] != check["job"] == seal["job"]
    path = base.prior.path(folder(a, seal["job"]), 3)
    assert base.sha(path) == seal["adapters"][3]
    return path, seal["adapters"][3], receipt


def preflight():
    """Check frozen upstream inputs and namespace separation without loading a model."""
    for model in ("olmo1", "olmo7"):
        stamp = pins(config(model, SEEDS[0], "B"))
        for name, digest in stamp["files"].items():
            assert base.sha(ROOT / name) == digest, name
        manifest = base.load(base.src.loc(model))
        paths = set()
        for arm in base.ARMS:
            original = base.config(model, "0", arm)
            assert sum(b["steps"] for b in manifest["bills"][arm]) == 264
            for seed in SEEDS:
                a = config(model, seed, arm)
                assert a.seed != original.seed
                assert vars(a) == dict(vars(original), seed=int(seed))
                assert dest(a) != base.dest(original) and dest(a) not in paths
                paths.add(dest(a))
        print(model, "checked upstream files", len(stamp["files"]), "unique destinations", len(paths))


if __name__ == "__main__":
    os.umask(0o077)
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    mode, *args = sys.argv[1:]
    if mode == "preflight":
        preflight()
    elif mode == "checkpoint":
        print(*checkpoint(*args))
    else:
        if mode not in ("train", "verify") or len(args) != (4 if mode == "verify" else 3):
            raise SystemExit("train MODEL SEED ARM | verify GPU_JOB MODEL SEED ARM")
        a = config(*args[-3:])
        if dest(a).exists():
            raise FileExistsError(dest(a))
        if mode == "verify" and (not args[0].isdecimal() or args[0] == os.environ["SLURM_JOB_ID"]):
            raise ValueError("Verification needs a separate CPU job and a numeric GPU job ID")
        run(mode, *args)
