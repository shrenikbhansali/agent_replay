"""Development-only voting and execution checks on the frozen proposal banks.

Group proposals by results visible to a deployer. Rank and break ties only on
other clusters. Gold comparisons audit outcomes and never determine agreement.
"""

from collections import Counter
import argparse
import math
import numpy as np

from tiebench import hx, save_json
from . import REPORT, ORAL
from .banks import load_panel


def keys(p, task):
    if task == "bird":
        from exp1306_c2_conditional import exec_sql

        db = lambda r: ORAL / "bird/dbs" / (r["db_id"] + ".sqlite")
        gold = [exec_sql(db(r), r["gold_sql"], timeout_s=3.0) for r in p.rows]
        assert all(success for success, _, _ in gold)
    else:
        from exp1319_e91_tabmwp_v2 import parse_number, num_matches
    signals = {}
    audits = {}
    for m in sorted(p.ok):
        values = []
        mismatches = []
        time = 0.0
        for i, (r, prop) in enumerate(zip(p.rows, p.proposals[m], strict=True)):
            if task == "bird":
                ok, value, ms = exec_sql(db(r), prop)
                time += ms / 1000
                flag = ok and value == gold[i][1]
                if ok:
                    value = hx(value)
            else:
                value = parse_number(prop)
                ok = value is not None and math.isfinite(value)
                flag = num_matches(prop, r["gold"])
            if flag != bool(p.ok[m][i]) or (task == "bird" and ok != bool(p.signal[m][i])):
                mismatches.append(i)
            values.append(value if ok else None)
        signals[m] = values
        audits[m] = dict(
            n_different=len(mismatches),
            different_digest=hx(mismatches),
            seconds=round(time, 2),
            feasible=sum(v is not None for v in values),
        )
        print(task, m, audits[m])
    return signals, audits


def baseline(p, signals, models, with_ci=True):
    scores = {
        k: np.zeros(len(p.rows), int) for k in ("single", "feasible", "vote", "weighted", "oracle")
    }
    no_valid = 0
    tied = 0
    for c in np.unique(p.cluster):
        mask = p.cluster == c
        acc = {m: p.ok[m][~mask].mean() for m in models}
        rank = sorted(models, key=lambda m: (-acc[m], m))
        for i in np.where(mask)[0]:
            feasible = [m for m in rank if signals[m][i] is not None]
            choices = feasible or rank[:1]
            no_valid += int(not feasible)
            count = Counter(signals[m][i] for m in choices)
            weighted = Counter()
            for m in choices:
                weighted[signals[m][i]] += acc[m]
            tied += int(sum(j == max(count.values()) for j in count.values()) > 1)
            rule = dict(
                single=rank[0],
                feasible=choices[0],
                vote=max(choices, key=lambda m: count[signals[m][i]]),
                weighted=max(choices, key=lambda m: weighted[signals[m][i]]),
            )
            for k, m in rule.items():
                scores[k][i] = p.ok[m][i]
            scores["oracle"][i] = max(p.ok[m][i] for m in rank)
    totals = {k: int(x.sum()) for k, x in scores.items()}
    result = dict(models=models, n=len(p.rows), correct=totals, no_valid=no_valid, split_vote=tied)
    if with_ci:
        u, ix = np.unique(p.cluster, return_inverse=True)
        w = np.random.default_rng(14010).multinomial(len(u), np.ones(len(u)) / len(u), size=4000)
        choice = {}
        for k in ["feasible", "vote", "weighted", "oracle"]:
            delta = scores[k] - scores["single"]
            val = 100 * (w @ np.bincount(ix, weights=delta)) / (w @ np.bincount(ix))
            choice[k] = dict(
                delta_pp=100 * delta.mean(),
                ci95=np.percentile(val, [2.5, 97.5]).tolist(),
                gains=int(sum(delta > 0)),
                losses=int(sum(delta < 0)),
            )
        result["vs_rank1"] = choice
    return result


def main(task):
    p = load_panel(task)
    signals, audit = keys(p, task)
    panels = {
        "all": sorted(p.ok),
        "strong4": ["gemma412", "q314", "phi14", "ms24"],
        "varied4": ["gr8", "qwen3", "o37", "phi14"],
        "strong8": sorted(set(p.ok) - {"gr8"}),
    }
    out = {k: baseline(p, signals, ms) for k, ms in panels.items()}
    for k, v in out.items():
        print(k, v["correct"])
    save_json(
        REPORT / f"{task}_vote.json",
        dict(
            ready=not any(d["n_different"] for d in audit.values()),
            audit=audit,
            hashes=p.hashes,
            comparison=out,
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("bird", "tab"))
    main(parser.parse_args().task)
