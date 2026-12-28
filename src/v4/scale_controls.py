"""Unadapted and symmetric references for larger paired writers."""

import argparse
import sys
from collections import Counter

import numpy as np
from tiebench import load_json, model_path as model_path, sha256_file, save_json
from . import ROOT, RUN, REPORT
from . import name_run as nr, opposition as o, token_design as t
from .branch_quality import outcome
from .report_names import read
from .cross_metrics import sampler

SEED = t.SEEDS[0]
PLAN = "b6f9b274ded051a2c5ef58d06ba84d644a2f53ab963d7772ab2148e39238f025"
REPORT_KEY = "scale_controls"
WEIGHTED = True
VIEWS = t.VIEWS
SPLITS = t.SPLITS
PAIR = t.PAIR
sample_bank = t.sample_bank
prompts = t.prompts
py = t.py
encode = t.encode


def station(mode, reader, arm, seed):
    assert arm in ("base", "sym") and seed == SEED
    assert reader in o.LARGER
    assert sha256_file(ROOT / "prereg/v4_scale_controls.md") == PLAN
    _, cfg = o.station(mode, reader, "oppF", seed)
    entry = load_json(o.ENROLL)[f"{mode}_{reader}_{seed}"]
    assert cfg == entry["identifiers"]
    cfg.update(arm=arm, reference_plan=PLAN, enrollment=sha256_file(o.ENROLL))
    return RUN / REPORT_KEY / f"{mode}_{reader}_{arm}_{seed}", cfg


def training(cfg, tok):
    assert cfg["arm"] == "sym"
    rows, proof = t.training(cfg, tok)
    role = f'{cfg["mode"]}_{cfg["reader"]}_{cfg["seed"]}'
    lock = load_json(o.ENROLL)[role]["contract"]
    assert proof == {k: v for k, v in lock.items() if k != "opposition"}
    assert all(all(u == 1 for u in w) for _, _, w in rows)
    return rows, proof


def report(mode, reader, check):
    tasks = {}
    for task in SPLITS[mode]:
        results = {}
        p, _, _, ix = sample_bank(task)
        solvers = PAIR[mode]
        first = p.ok[solvers[0]][ix].astype(bool)
        assert np.all(first != p.ok[solvers[1]][ix])
        evaluate = sampler(p.cluster[ix])
        field = "success" if mode == "sql" else "pass"
        refs = {}
        ids = None
        initial = None
        for arm in ("base", "sym", "allF", "allL", "oppF", "oppL"):
            new = arm in ("base", "sym")
            subject = sys.modules[__name__] if new else o
            (grade, text), fit, tokens, proof = read(
                p, ix, task, mode, reader, arm, SEED, subject
            )
            if fit is not None:
                if initial is None:
                    initial = fit[1]
                assert fit[1] == initial
            refs[arm] = proof
            if ids is None:
                ids = tokens
            assert tokens == ids
            counts = {}
            for v in VIEWS:
                c = Counter()
                for g, y in zip(grade[v], text[v], strict=True):
                    c.update(outcome(g, field, y))
                counts[v] = dict(c)
            a, b, c = [np.array([y[field] for y in grade[k]], int) for k in VIEWS]
            results[arm] = dict(
                counts=counts,
                **{
                    k: evaluate(x[None, :])
                    for k, x in dict(
                        solo=a,
                        assisted=(b + c) / 2,
                        front=np.where(first, b, c),
                        back=np.where(first, c, b),
                        gap=(b - c) * np.where(first, 1, -1),
                    ).items()
                },
            )
        tasks[task] = dict(
            n=len(ix), receipts=refs, initial=initial, tokens=ids, arms=results
        )
        print(
            task,
            reader,
            {
                k: (round(v["solo"]["point"], 2), round(v["assisted"]["point"], 2))
                for k, v in results.items()
            },
        )
    dst = REPORT / REPORT_KEY / f"{mode}_{reader}.json"
    record = dict(
        protocol=PLAN,
        source=sha256_file(__file__),
        performance=sha256_file(ROOT / "src/v4/branch_quality.py"),
        mode=mode,
        reader=reader,
        seed=SEED,
        panels=tasks,
    )
    if not check:
        save_json(dst, record)
    assert record == load_json(dst)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "check", "report", "verify"))
    cli.add_argument("mode", choices=SPLITS)
    cli.add_argument("reader", choices=o.LARGER)
    cli.add_argument("arm", choices=("base", "sym"), nargs="?")
    a = cli.parse_args()
    if a.action in ("report", "verify"):
        report(a.mode, a.reader, a.action == "verify")
    else:
        (nr.check if a.action == "check" else nr.run)(
            a.mode, a.reader, a.arm, SEED, sys.modules[__name__]
        )
