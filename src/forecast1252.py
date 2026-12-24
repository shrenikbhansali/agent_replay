"""Commit numerical 1252 forecasts from the frozen solver bank before any reader runs."""
import os
from pathlib import Path

import numpy as np
from bxproof import ROOT, freeze, load, sha
import hold1252 as h
import panel1252 as p

OUT = p.OUT
OLD_SQL = ("spider", "bird")
LABELS = ("gap", "zero", "copy", "constant")


def calibration(d1219, d1233, model):
    slopes = {}
    old_h = {}
    for env in OLD_SQL:
        eff = d1219["results"][f"{env}/{model}"]["effect"]["conflict"]["D"]["mean"]
        slopes[env] = eff/100.0
        old_h[env] = d1233["results"][env]["primary"]["results"][model]["policies"]["qwen"]["half_change"]["mean"]
    return dict(
        by_task_slope=slopes,
        slope=float(np.mean(list(slopes.values()))),
        by_task_old_h=old_h,
        old_h=float(np.mean(list(old_h.values()))),
    )


def compute(d1219, d1233, bank_receipt):
    cal = {m: calibration(d1219, d1233, m) for m in h.MODELS}
    cells = {}
    for env in h.DOMAINS:
        panel = bank_receipt["panels"][env]
        po = np.asarray(panel["proposals"]["o37"]["correct"], float)
        pq = np.asarray(panel["proposals"]["qwen3"]["correct"], float)
        gap = float(np.mean(pq-po))
        assert np.isclose(100.0*gap, panel["solver_gap"])
        for model in h.MODELS:
            cm = cal[model]
            preds = dict(
                gap=float(100.0*cm["slope"]*gap),
                zero=0.0,
                copy=float(100.0*gap),
                constant=float(cm["old_h"]),
            )
            cells[f"{env}/{model}"] = dict(
                counts=panel["counts"],
                solver_gap=float(100.0*gap),
                calibration=cm,
                predictions=preds,
            )
    assert len(cells) == 4
    return cells


def commit():
    p.e.cpu()
    p.inventory()
    _, receipt = h.verified_bank()
    d1219, d1233 = load(p.PARENT), load(p.OLD)
    cells = compute(d1219, d1233, receipt)
    for key, row in sorted(cells.items()):
        print(key, "gap", round(row["solver_gap"], 4),
              "preds", {k: round(v, 4) for k, v in row["predictions"].items()}, flush=True)
    files = [Path(__file__), Path(h.__file__), Path(p.__file__), p.PLAN, p.PARENT, p.OLD,
             p.INDEX, p.CHECK, h.BANK_RECEIPT, h.BANK_CHECK, ROOT/"src/bank1252.py"]
    content = dict(
        cells=cells,
        bank_receipt=sha(h.BANK_RECEIPT),
        bank_check=sha(h.BANK_CHECK),
        inputs={p.e.localpath(f): sha(f) for f in files},
    )
    job = os.environ["SLURM_JOB_ID"]
    if h.FORECAST.exists():
        prev = load(h.FORECAST)
        assert prev.pop("job") != job and prev == content
        freeze(h.FORECAST_CHECK, dict(job=job, receipt=sha(h.FORECAST)))
    else:
        freeze(h.FORECAST, dict(job=job, **content))


if __name__ == "__main__":
    os.umask(0o077)
    commit()
