"""Which errors can be corrected without choosing either candidate?"""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import ROOT, trace_data as d, trace_report as r, path_check as grader
from .explain_report import stats

LOCK = "160db2b291fad8b933609b455f08870ae5cd2d66910b4f9db02e8029bdf04247"
TASKS = ("gsm", "svamp", "tab")
FLAGS = (
    "ceiling",
    "valid_miss",
    "invalid_miss",
    "unseen",
    "both_hidden",
    "distinct",
    "different",
)
TARGET = d.OUT / "correction"


def cohorts():
    cases = defaultdict(list)
    for task, i, q, gold, (s, x), (t, y) in d.g.roster("o37", "test"):
        z = grader.conditions(q, gold, x, y, s, t)
        ok = z["s0"] or z["s1"]
        valid = not ok and z["both"]
        ca, cb = d.g.mentions(x, y, q, gold)
        absent = (
            valid
            and not ca
            and all(gold not in expr.steps for expr in [x, y])
            and d.p.number(gold) not in (q + "\n" + s + "\n" + t)
        )
        both = absent and not cb
        distinct = both and x.final != y.final
        cases[task].append(
            (
                i,
                x.final,
                y.final,
                gold,
                [
                    ok,
                    valid,
                    not ok and not valid,
                    absent,
                    both,
                    distinct,
                    valid and x.final != y.final,
                ],
            )
        )
    assert sum(map(len, cases.values())) == 8029
    return cases


def values(m, arm, seed, group, full):
    if arm == "base":
        root = d.p.HIDDEN / "fits" / f"{m}_base_174001"
        audit = load_json(d.p.OUT / "checks" / (root.name + ".json"))
        access = audit["outputs"]
    else:
        root = d.RAW / "fits" / f"{m}_{arm}_{seed}"
        audit = load_json(d.OUT / "checks" / (root.name + ".json"))
        access = audit["archive"]
    file = root / (audit["job"] + ".json.gz")
    assert sha256_file(file) == access and audit[
        "validation" if arm != "base" else "program"
    ] == sha256_file(grader.__file__)
    with gzip.open(file, "rt") as f:
        rows = json.load(f)
    if arm == "base":
        rows = rows["rows"]
    replies = {i["id"]: i for i in rows}
    assert len(replies) == len(rows)
    ans = {}
    for t, cases in group.items():
        panel = audit["panels"][("o37_" if arm == "base" else "") + t]
        assert hx([z[0] for z in cases]) == panel["enrollment"]
        totals = []
        for uid, x, y, gold, features in cases:
            pair = []
            for j in (0, 1):
                key = (f"o37:{uid}:choose" if arm == "base" else uid + ":") + str(j)
                nums, _ = grader.parse(replies[key])
                a = nums[-1] if nums else None
                offered = (x, y)[:: 1 if j == 0 else -1]
                pair.append(
                    [
                        a == gold,
                        a is not None and a == offered[0],
                        a is not None and a == offered[1],
                    ]
                )
            totals.append(pair)
        z = np.asarray(totals, float)
        h = 0 if arm == "base" else d.SEEDS.index(seed)
        assert all(
            np.array_equal(z[:, j, 0], full[t][arm]["full" + str(j)][h]) for j in (0, 1)
        )
        ans[t] = z
    return ans


def evaluation(items, observed, arms, seed):
    labels = np.array([rec[-1] for rec in items], bool)
    mask = {k: labels[:, i] for i, k in enumerate(FLAGS)}
    assert np.all(labels[:, :3].sum(1) == 1)
    baseline = mask["ceiling"].astype(float)
    full = {}
    descriptive = {}
    for arm in arms:
        x = observed[arm][..., 0]
        acc = x.mean(-1)
        misses = (1 - acc) * baseline
        valid = acc * mask["valid_miss"]
        invalid = acc * mask["invalid_miss"]
        gap = acc - baseline
        assert np.array_equal(gap, valid + invalid - misses)
        for side in (0, 1):
            y = x[..., side]
            assert np.array_equal(y - baseline, y * (1 - baseline) - (1 - y) * baseline)
        full[arm] = gap
        full[arm + "_valid"] = valid
        full[arm + "_invalid"] = invalid
        full[arm + "_lost"] = misses
        per = []
        for fit in x:
            per.append(
                dict(
                    solved=fit.sum(0).tolist(),
                    rescue_valid=(fit * mask["valid_miss"][:, None]).sum(0).tolist(),
                    rescue_invalid=(fit * mask["invalid_miss"][:, None])
                    .sum(0)
                    .tolist(),
                    missed=((1 - fit) * baseline[:, None]).sum(0).tolist(),
                )
            )
        descriptive[arm] = per
    report = stats(full, seed, 6, 10000)
    report["sustained"] = {
        k: bool(
            report["values"][k]["joint"][0] > 0
            and min(report["values"][k]["fits"]) > 0
            and len(observed[k]) == 3
            and k != "base"
        )
        for k in arms
    }
    details = {}
    for index, subset in enumerate(("valid_miss", "unseen", "both_hidden", "distinct")):
        selector = mask[subset]
        if not selector.any():
            continue
        metrics = {}
        signed = {}
        for arm in arms:
            t = observed[arm][:, selector]
            metrics[arm + "_correct"] = t[..., 0].mean(-1)
            metrics[arm + "_both_orders"] = t[..., 0].prod(-1)
            if subset == "distinct":
                assert (t.sum(-1) <= 1).all()
                signed[arm] = (t[..., 1] - t[..., 2]).mean(-1)
                metrics[arm + "_first_minus_last"] = signed[arm]
        if subset == "distinct":
            for a, b in (
                ("p100", "p0"),
                ("balance100", "balance0"),
                ("p80", "p20"),
                ("p65", "p35"),
            ):
                if a not in arms:
                    continue
                c = (signed[a] - signed[b]) / 2
                metrics[a + "_effect"] = c
                metrics[a + "_quarter"] = c / 2
                metrics[a + "_aligned"] = ((signed[a] == 1) & (signed[b] == -1)).astype(
                    float
                )
                metrics[a + "_mirror"] = ((signed[b] == 1) & (signed[a] == -1)).astype(
                    float
                )
        details[subset] = stats(metrics, seed + index + 1, 6, 10000)
    return dict(
        questions=len(items),
        ids=hx([i[0] for i in items]),
        populations=dict(zip(FLAGS, labels.sum(0).tolist())),
        counts=descriptive,
        analysis=report,
        details=details,
    )


def main(reader, phase, check):
    assert sha256_file(ROOT / "prereg/v4_correction.md") == LOCK
    full, inputs, seeds = r.collect(reader, phase)
    cases = cohorts()
    assert seeds == (d.SEEDS if phase == "all" else d.SEEDS[:1])
    arms = tuple(full[TASKS[0]])
    z = defaultdict(dict)
    for arm in arms:
        outs = [
            values(reader, arm, s, cases, full)
            for s in (seeds if arm != "base" else seeds[:1])
        ]
        for t in TASKS:
            z[t][arm] = np.stack(
                [x[t] for x in outs] if arm != "base" else [outs[0][t]] * len(seeds)
            )
    panels = {}
    for j, t in enumerate(TASKS):
        p = evaluation(
            cases[t], z[t], arms, 152621 + j * 10 + d.READERS.index(reader) * 100
        )
        panels[t] = p
        print(
            reader,
            phase,
            t,
            p["populations"],
            {a: round(p["analysis"]["values"][a]["mean"], 1) for a in arms},
            flush=True,
        )
    out = TARGET / f"{reader}_{phase}.json"
    doc = dict(
        reader=reader,
        phase=phase,
        seeds=list(seeds),
        sources=inputs,
        program=sha256_file(__file__),
        protocol=LOCK,
        panels=panels,
    )
    if not check and not out.exists():
        save_json(out, doc)
    assert load_json(out) == doc
    print("verified", hx(doc))


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=d.READERS)
    a.add_argument("phase", choices=("extra", "all"))
    a.add_argument("--check", action="store_true")
    main(**vars(a.parse_args()))
