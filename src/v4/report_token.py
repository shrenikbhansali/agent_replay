"""Single-token credit. Unconstrained responses paired by seed, item and display."""

import argparse
import numpy as np

from tiebench import sha256_file, save_json, load_json
from . import REPORT
from . import token_design as d
from .cross_metrics import sampler, joint, Writer, matching
from .report_names import read

FIELDS = ("gap", "positive", "reverse", "net", "both", "copies", "aligned", "opposed", "hidden_misses")
ENROLL = REPORT / "token" / "enrollment.json"
GROUPS = {"primary": d.ARMS[:4], "tail": d.ARMS[:6], "symmetric": d.ARMS[:7], "full": d.ARMS}


def writer(task, arm, mode, reader, seeds, p, ix, field, matched, common, inputs, proof):
    labels = [p.ok[a][ix] for a in d.PAIR[mode]]
    proposals = [[p.proposals[a][i] for i in ix] for a in d.PAIR[mode]]
    data = []
    for seed in seeds:
        record, contract, tokens, key = read(p, ix, task, mode, reader, arm, seed, d)
        assert contract == matched.setdefault(seed, contract)
        entry = proof[f"{mode}_{reader}_{seed}"]
        assert contract[0] == entry["contract"] and contract[1]
        folder, cfg = d.station(mode, reader, arm, seed)
        assert cfg == {**entry["identifiers"], "arm": arm}
        if not common:
            common.extend(tokens)
        assert tokens == common and len(set(tokens)) == 3
        grades, texts = record
        series = np.array([[z[field] for z in grades[v]] for v in d.VIEWS], int)
        stable, copy = matching([texts[v] for v in d.VIEWS[1:]], proposals, labels)
        data.append(Writer(series[:1], series[None, 1:], copy[None], stable[None]))
        tag = f"{arm}_{seed}"
        check = load_json(folder / "checked.json")
        assert check["train"]["final"] != contract[1]
        costs = check["costs"][task]
        totals = check["totals"][task]
        inputs[tag] = dict(
            receipt=key,
            cap={k: z["capped"] for k, z in costs.items()},
            status={k: z["status"] for k, z in totals.items()},
            training_time=check["train"]["training_seconds"],
        )
    return Writer.stack(data)


def metrics(runs, labels, feasible, cluster):
    assert len(cluster) > 1 and np.not_equal(*labels).all()
    if len(set(cluster)) < 2:
        raise ValueError("at least two independent items or groups required")
    evaluate = sampler(cluster)
    methods = {}
    by = {}
    left = labels[0]
    for k, w in runs.items():
        first = np.where(left, w.assisted[:, 0], w.assisted[:, 1])
        last = np.where(left, w.assisted[:, 1], w.assisted[:, 0])
        methods[k] = {
            "solo": w.solo,
            "both_orders": w.assisted.mean(1),
            "front": first,
            "back": last,
            "gap": first - last,
            "copies": w.copy.mean(1),
        }
    pairs = [k for k in ("fork", "all", "tail", "next") if k + "F" in runs]
    changes = {}
    for condition in pairs:
        front, last = (condition + label for label in ("F", "L"))
        z = joint((runs[front], runs[last]), labels, feasible)
        assert np.array_equal(z["gap"], (methods[front]["gap"] - methods[last]["gap"]) / 2)
        by[condition] = {k: evaluate(z[k].astype(float)) for k in FIELDS}
        by[condition]["joint_conditional"] = dict(
            positive=int(z["positive"].sum()),
            reverse=int(z["reverse"].sum()),
            both=int(z["both"].sum()),
            positive_pct=float(100 * z["positive"].sum() / z["both"].sum())
            if z["both"].sum()
            else None,
        )
        changes[condition] = z["gap"]
    effects = {
        "fork": changes["fork"],
        "all": changes["all"],
        "over_half": changes["fork"] - 0.5 * changes["all"],
        "vs_full": changes["fork"] - changes["all"],
    }
    if "tail" in changes:
        effects["interaction"] = changes["all"] - changes["fork"] - changes["tail"]
        effects["vs_tail"] = changes["fork"] - changes["tail"]
    if "next" in changes:
        effects["vs_next"] = changes["fork"] - changes["next"]
    return dict(
        n=len(cluster),
        groups=len(set(cluster)),
        fits={
            a: {k: evaluate(x.astype(float)) for k, x in vals.items()} for a, vals in methods.items()
        },
        pairs=by,
        contrasts={k: evaluate(v) for k, v in effects.items()},
    )


def report(task, reader, n, series):
    mode = "python" if task == "apps" else "sql"
    p, _, _, ix = d.sample_bank(task)
    proof = load_json(ENROLL)
    arms = GROUPS[series]
    labels = [p.ok[a][ix].astype(int) for a in d.PAIR[mode]]
    signals = [p.signal[a][ix].astype(int) for a in d.PAIR[mode]]
    common = []
    matched = {}
    receipts = {}
    runs = {}
    seeds = d.SEEDS[:n]
    for a in arms:
        field = "pass" if mode == "python" else "success"
        runs[a] = writer(task, a, mode, reader, seeds, p, ix, field, matched, common, receipts, proof)
    scores = metrics(runs, labels, signals, p.cluster[ix])
    paid = [matched[s][0]["percent"]["fork"] for s in seeds]
    primary = ("fork", "all", "over_half")
    estimates = scores["contrasts"]
    above_half = (
        n == 3
        and max(paid) < 5
        and all(
            estimates[k]["simultaneous6"][0] > 0 and min(estimates[k]["per_seed"]) > 0 for k in primary
        )
    )
    specificity = n == 3 and "vs_next" in estimates and estimates["vs_next"]["simultaneous6"][0] > 0
    for key, value in estimates.items():
        print(task, reader, key, *(round(z, 2) for z in (value["point"], *value["simultaneous6"])))
    return dict(
        verified=True,
        task=task,
        reader=reader,
        history=series,
        inputs=receipts,
        protocol=d.tc.PROTOCOL,
        fixed=common,
        seeds=list(seeds),
        enrollment=sha256_file(ENROLL),
        train=matched,
        scores=scores,
        changed_percent=paid,
        most=above_half,
        specific=specificity,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("bird", "spider", "apps"))
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("--n", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--series", choices=GROUPS, default="primary")
    a = p.parse_args()
    record = report(**vars(a))
    save_json(
        REPORT / d.REPORT_KEY / f"{a.task}_{a.reader}_{a.series}_{a.n}s.json", record, overwrite=True
    )
