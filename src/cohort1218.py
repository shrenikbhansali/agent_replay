"""Freeze only eligibility for the conditional dual-proposal test. No gold in prompts."""
import os
from pathlib import Path
import sqlite3

import choose1217 as v
import report1209 as r
from choose1217 import ROOT, e, sha, hx, load, freeze

OUT = ROOT/"results/program/1218"
PLAN = ROOT/"notes/1218_pre.md"
INDEX = OUT/"population.json"


def pins():
    return {**v.pins(), **{e.localpath(x): sha(x) for x in [
        PLAN, Path(__file__), Path(r.__file__), v.PLAN, Path(v.__file__)]}}


def cohort(panels):
    data = {}
    for env, panel in panels.items():
        _, masks, n = r.enrollment(panel)
        assert len(panel["groups"]) == e.N[env]
        data[env] = dict(n=e.N[env], groups=len(set(panel["groups"])),
                         selected=masks["disagree"].nonzero()[0].tolist(), counts=n,
                         full_panel=hx(panel))
    return data


def check():
    result = load(INDEX)
    assert result["pins"] == pins()
    return result["data"]


if __name__ == "__main__":
    os.umask(0o077)
    e.cpu()
    panels, _, _, _ = r.draft_stats()
    data = cohort(panels)
    for env, p in data.items():
        print(env, p["counts"], flush=True)
    if INDEX.exists():
        assert data == check()
    else:
        freeze(INDEX, dict(pins=pins(), data=data, job=os.environ["SLURM_JOB_ID"]))
