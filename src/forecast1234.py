"""Commit eight forecasts before observing any Gemma-pair reader run."""
import os
from pathlib import Path

import numpy as np
from bxproof import ROOT, load, freeze, sha
from trace499 import hx

OUT = ROOT/"results/program/1234"
PLAN = ROOT/"notes/1234_pre.md"
ORIGINAL = ROOT/"results/program/1219/first.json"
COMMIT = OUT/"forecasts.json"
SQL = ("spider", "bird")
MODELS = ("o37", "qwen3")
G = "gemma412"
LABELS = ("gap", "zero", "copy", "constant")


def previous(history, env, model):
    p = history["panels"][env]["proposals"]
    x, y = [p[m] for m in MODELS]
    b = np.subtract(x["correct"], y["correct"])
    mask = (b != 0) & ~np.maximum(x["missing"], y["missing"]).astype(bool)
    assert mask.sum() == {"spider": 305, "bird": 457}[env]
    views = {}
    for row in history["runs"].values():
        m, sn, role = row["args"]
        if m == model and role in ("first", "last"):
            assert row["seed"] == 119301 and sn == "1" and role not in views
            answers = np.asarray(row["outcomes"][env])
            # The old forecast's stronger solver is Qwen. Saved orders are OQ then QO.
            views[role] = answers[:, 1, 0]-answers[:, 0, 0]
    change = (views["first"]-views["last"])/2
    strength = float((-b[mask]*change[mask]).mean())
    assert np.isclose(100*strength, history["results"][env+"/"+model]["effect"]["conflict"]["D"]["mean"])
    assert strength > 0 and change.mean() > 0
    return dict(benchmark=env, conflicts=int(mask.sum()), slope=strength, constant=float(change.mean()))


def cohort(history, flags, env, other):
    p = history["panels"][env]["proposals"]
    left, right = p[G], p[other]
    b = np.subtract(left["correct"], right["correct"])
    v = np.subtract(left["valid"], right["valid"])
    mask = (b != 0) & ~np.maximum(left["missing"], right["missing"]).astype(bool)
    usable = np.minimum(left["valid"], right["valid"]).astype(bool)
    assert len(b) == {"spider": 1034, "bird": 1534}[env] and (b[mask] != 0).all()
    short = np.asarray(flags[env][other])
    assert np.isin(short, (-1, 1)).all() and short.shape == b.shape
    z = dict(fixed=np.ones(len(b), int), shorter=short, valid=np.where(v < 0, -1, 1))
    return b, mask, usable, z


def compute(history, flags):
    predictions = {}
    assert history["views"] == ["oq", "qo"]
    for env, cross in zip(SQL, reversed(SQL)):
        for other in MODELS:
            b, mask, _, rules = cohort(history, flags, env, other)
            for model in MODELS:
                calibration = previous(history, cross, model)
                ruleset = {}
                for rule, z in rules.items():
                    gap = float(np.mean(b*z))
                    ruleset[rule] = dict(gap=100*gap*calibration["slope"], zero=0.,
                                         copy=100*gap, constant=100*calibration["constant"])
                counts = dict(n=len(b), gemma_only=int((b == 1).sum()), other_only=int((b == -1).sum()),
                              gemma_conflicts=int((mask & (b == 1)).sum()),
                              other_conflicts=int((mask & (b == -1)).sum()))
                if env == "spider" and other == "qwen3":
                    assert set(list(counts.values())[1:]) == {105} and ruleset["fixed"]["gap"] == 0
                predictions["/".join((env, other, model))] = dict(counts=counts, calibration=calibration,
                                                                  predictions=ruleset)
    assert len(predictions) == 8
    return predictions


def original():
    data, card = load(ORIGINAL), load(COMMIT)
    assert card["inputs"][str(ORIGINAL.relative_to(ROOT))] == sha(ORIGINAL)
    assert all(sha(ROOT/path) == digest for path, digest in card["inputs"].items())
    assert compute(data, card["shorter"]) == card["cells"]
    return data, card


def commit():
    import assess1209 as u
    offers = u.bank()
    history = load(ORIGINAL)
    flags, checks = {}, {}
    for env in SQL:
        flags[env] = {}
        checks[env] = hx({m: offers[m][env] for m in (*MODELS, G)})
        for m in MODELS:
            pair = zip(offers[G][env], offers[m][env], strict=True)
            flags[env][m] = [1 if len(a.encode("utf-8")) <= len(b.encode("utf-8")) else -1 for a, b in pair]
    cells = compute(history, flags)
    for name, row in cells.items():
        print(name, row["counts"], [round(z["gap"], 4) for z in row["predictions"].values()])
    src = [PLAN, ORIGINAL, Path(__file__), ROOT/"src/bxproof.py", u.VERIFIED, Path(u.__file__)]
    content = dict(cells=cells, shorter=flags, checks=checks,
                   inputs={str(k.relative_to(ROOT)): sha(k) for k in src})
    job = os.environ["SLURM_JOB_ID"]
    if COMMIT.exists():
        value = load(COMMIT)
        assert value.pop("job") != job and value == content
        freeze(OUT/"verified.json", dict(job=job, forecast=sha(COMMIT)))
    else:
        freeze(COMMIT, dict(job=job, **content))


if __name__ == "__main__":
    os.umask(0o077)
    commit()
