"""Compare upgrading the SQL service to upgrading Python under equal traffic."""

import argparse
from collections import defaultdict
from itertools import product
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT
from .allocation_eval import panel, collect, paired_estimates
from .crosswork import TASKS, SEEDS, ALTS, ARMS, MAIN, LOCK, ORIG, FIXED, READERS, load
from .decision import trials
from .audit import Audit

ROOT = REPORT / "allocation"
PAIRS = {"source": [("bird", "lcb")], "transfer": [("public_bird", "apps"), ("spider", "apps")]}


def decision(pred, observed):
    """Shape before leading axes is (task, slot), with equal mass on tasks."""
    a, b = np.broadcast_arrays(pred, observed)
    assert b.shape[-2:] == (2, 2)
    # Report decisions for each fixed slot and when slots are randomized at inference.
    out = {}
    for j in range(3):
        take = lambda x: (x[..., j] if j < 2 else x.mean(-1)) * 0.5
        p, y = take(a), take(b)
        plus = lambda x: np.concatenate([np.zeros_like(x[..., :1]), x], axis=-1)
        argp = plus(p).argmax(-1)
        earned = np.take_along_axis(plus(y), argp[..., None], axis=-1)[..., 0]
        dp = p[..., 0] - p[..., 1]
        dy = y[..., 0] - y[..., 1]
        forced = np.where(dp >= 0, np.maximum(-dy, 0), np.maximum(dy, 0))
        out[["first", "second", "random"][j]] = dict(
            decision_pred=float(dp.mean()),
            observed=float(dy.mean()),
            decision_mae=float(np.abs(dp - dy).mean()),
            task_mae=float(np.abs(p - y).mean() * 2),
            correct=float(((dp >= 0) == (dy >= 0)).mean()),
            forced_regret=float(forced.mean()),
            regret=float((plus(y).max(axis=-1) - earned).mean()),
            keep=float(np.mean(argp == 0)),
            sql=float(np.mean(argp == 1)),
            python=float(np.mean(argp == 2)),
        )
    return out


def audit_budget(scores, banks, arm, replacement, draws=2000):
    predicted = defaultdict(list)
    truth = []
    actions = {}
    for j, t in enumerate(TASKS):
        dat = scores[t]
        old = np.stack([dat[arm, "old_first"], dat[arm, "old_second"]], axis=1)
        new = np.stack([dat[arm, "new_first"], dat[arm, "new_second"]], axis=1)
        retained = np.stack([dat[arm, "inherit0"], dat[arm, "inherit1"]], axis=1)
        changes = new - old
        truth.append(changes.mean(-1) * 100.0)
        p = banks[t]
        x, y, z = (p.ok[k] for k in (ORIG, FIXED, replacement))
        forecasts = [Audit(x, y, r).predict(z, p.signal[replacement]) for r in old]
        # All predictions and scores refer to the same pre-enumerated items.
        base = {
            k: np.stack([f[k] for f in forecasts])
            for k in ("stable", "cells", "mean", "solo", "feasible")
        }
        models = dict(direct=np.zeros_like(old), paired=old, retained=old + retained, **base)
        for m, w in trials(len(x), (32, 64, 128), draws, seed=140851 + j):
            for k, proxy in models.items():
                obs = (w @ (new - proxy).reshape(-1, len(x)).T).reshape(draws, len(new), 2)
                result = (obs + (proxy - old).mean(-1)) * 100.0
                predicted[f"{k}_{m}"].append(result)
    truth = np.stack(truth, axis=1)
    for key, by_task in predicted.items():
        actions[key] = decision(np.stack(by_task, axis=2), truth)
    return actions, truth


def report(reader, mode, arms, seeds, nboot):
    banks, order, refs = panel(reader, arms, seeds, mode)
    lock = load_json(LOCK)
    alts = ALTS if mode == "source" else [MAIN]
    for pair, rep in product(PAIRS[mode], alts):
        names = dict(zip(TASKS, pair))
        scores, selected, masks, meta, pred = collect(
            banks, order, arms, seeds, names, rep, lock, reader
        )
        est = paired_estimates(scores, selected, masks, seeds, nboot)
        other = {}
        if mode == "transfer":
            # Keep actual displays, choices and public-test masks fixed.
            for field in ["strict", "further"]:
                choices_here = {
                    p: load(p, "strict" if field == "strict" else ("further" if p == "apps" else None))
                    for p in pair
                }
                data, panels, _, alt_info, _ = collect(
                    choices_here, order, arms, seeds, names, rep, lock, reader
                )
                other[field] = dict(info=alt_info, outcomes={})
                for arm in arms:
                    by_domain = []
                    for t in TASKS:
                        d = data[t]
                        by_domain.append(
                            np.stack(
                                [d[arm, "gain_first"].mean(1), d[arm, "gain_second"].mean(1)], axis=1
                            )
                        )
                    small = 50 * (by_domain[0] - by_domain[1])
                    other[field]["outcomes"][arm] = dict(
                        point=small.mean(0).tolist(), seeds=small.tolist()
                    )
        comparison = {}
        for a in arms:
            trials_here, truth = audit_budget(scores, selected, a, rep)
            retained = np.stack(
                [
                    np.stack([scores[t][a, "inherit0"], scores[t][a, "inherit1"]], axis=1).mean(-1)
                    * 100
                    for t in TASKS
                ],
                axis=1,
            )
            methods = {k: p for (arm, k), p in pred.items() if arm == a}
            methods["fixed_choices"] = retained
            signed = (truth[:, 0, 0] - truth[:, 1, 0]) / 2
            assert np.allclose(signed, est["overall"][a]["decision_first"]["seeds"])
            comparison[a] = dict(
                truth=truth.tolist(),
                forecasts={k: p.tolist() for k, p in methods.items()},
                scores={k: decision(p, truth) for k, p in methods.items()},
                trials=trials_here,
            )
            print(
                pair,
                rep,
                a,
                [
                    (k, round(est["overall"][a][k]["point"], 2))
                    for k in ["old_random", "decision_first", "decision_second", "decision_mask_first"]
                ],
                "forecast",
                round(comparison[a]["scores"]["source_conditional"]["first"]["decision_pred"], 2),
            )
        result = dict(
            reader=reader,
            mode=mode,
            names=names,
            arms=arms,
            seeds=seeds,
            replacement=rep,
            meta=meta,
            provenance=refs,
            lock=sha256_file(LOCK),
            draws=nboot,
            stats=est,
            sensitivity=other,
            actions=comparison,
        )
        suffix = "all" if tuple(arms) == tuple(ARMS) else "-".join(arms)
        save_json(
            ROOT / f"{reader}_{pair[0]}_{rep}_{suffix}_{len(seeds)}s.json", result, overwrite=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=READERS)
    p.add_argument("mode", choices=PAIRS)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--draws", default=10000, type=int)
    a = p.parse_args()
    report(a.reader, a.mode, a.arms.split(","), list(map(int, a.seeds.split(","))), a.draws)
