"""Score frozen calibrated tests, with prospective and retrospective panels distinct."""

import argparse
from collections import Counter
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import committee_lock as l, committee_score as new, reference_totals as ref
from . import sham_lock as controls, leader_transfer
import policy_gap as g

RULES = l.c.RULES
TASKS = l.c.TASKS
OUT = l.FOLDER / "scores"
PRIMARY = new.q.PRIMARY


def proposed(task):
    choices, card = l.get(task)
    assert sha256_file(l.manifest(task)) == new.q.FROZEN[task]
    (old, names, den), (base, refs, n) = ref.tables(task)
    assert len(base) == 512 and den == 10240 and len(old) == len(base)
    assert refs == card["names"] and list(PRIMARY) == ["phi14", "gemma412"]
    data, _ = l.d.ppe.load(l.d.PPE, task)
    array, keys = [], {}
    for who in PRIMARY:
        z, support, key = new.check(who, task)
        assert support.all() and len(z) == len(base) and np.isfinite(z).all()
        array.append(np.sign(z) * np.array([1, -1]))
        keys[who] = key
    correct = (1 + np.stack(array, axis=4)) / 2
    # Doubling either one orientation permits a common denominator and integer checks.
    both = np.concatenate(
        [
            correct,
            *(np.repeat(correct[:, :, :, i : i + 1], 2, axis=3) for i in range(2)),
        ],
        axis=4,
    )
    pair = ref.j.pack(data, both)
    extra, sky, m = ref.cc.matrices(l.d.PPE, task, "official", leader_transfer.scores())
    assert n == m and refs == sky[:13]
    for (p, i, e), (q, j, b), (r, k, c), (s, o, a) in zip(
        base, old, pair, extra, strict=True
    ):
        assert i == j == k == o and all(np.array_equal(v, e) for v in (a, b, c))
        assert np.array_equal(p, s[:, :13]) and r.shape == (len(q), 6)
    choices = dict(released=[i for _, i, _ in base], **choices)
    combined = [
        (np.c_[p, q[:, :2]], i, e)
        for (p, i, e), (q, _, _) in zip(old, pair, strict=True)
    ]
    fresh = [(q[:, :2], i, e) for q, i, e in pair]
    skyrows = [(x[:, 13:], i, e) for x, i, e in extra]
    return dict(
        choices=choices,
        card=card,
        base=base,
        targets=pair,
        keys=keys,
        panels={
            "old6": (old, names, den),
            "all8": (combined, names + list(PRIMARY), den),
            "new2": (fresh, PRIMARY, den),
            "scalar3": (skyrows, sky[13:], n),
        },
    )


def original_check(task, x):
    labels = x["choices"]
    refcounts = g.panel(x["base"], x["card"]["names"], 2560, labels)
    for k, r in x["card"]["results"].items():
        for tag in ("calibrated", "plain"):
            assert refcounts["released"] == r["study"]["release"]["ref"]
            assert refcounts[tag + "_" + k] == r["study"][tag]["ref"]
        assert refcounts["released"] == refcounts["calibrated_" + k]
    stats = {
        k: g.comparisons(g.panel(rows, n, den, labels), n, den)
        for k, (rows, n, den) in x["panels"].items()
    }
    for label in labels:
        assert (
            stats["all8"]["counts"][label]
            == stats["old6"]["counts"][label] + stats["new2"]["counts"][label]
        )
    return stats


def summarize_controls(task, x):
    choices = controls.load(task)
    docs = []
    for part in range(controls.PARTS):
        docs.extend(load_json(controls.public(task, part))["tests"])
    # This implementation is for the complete, twice verified batteries.
    assert len(docs) == len(choices) == 796 and all(
        v is not None for v in choices.values()
    )
    totals = g.panel(x["base"], x["card"]["names"], 2560, choices)
    slots = np.stack(list(choices.values()))
    start = np.array(x["choices"]["released"])
    edits = np.array([z[2][slots[:, i]] for i, z in enumerate(x["base"])]).sum(0)
    changed = (slots != start).sum(1)
    for i, ((number, rule), points) in enumerate(totals.items()):
        target = x["card"]["results"][rule]["study"]["calibrated"]
        assert points == target["ref"]
        assert target["edits"] == edits[i] and target["labels"] == changed[i]
    duplicates = len(docs) - len({d["assignment"] for d in docs})
    meta = dict(
        total=len(docs),
        repeated=duplicates,
        statuses=dict(Counter(str(d["status"][-1]) for d in docs)),
        median_gap=float(np.median([d["relative_gap"] for d in docs])),
        largest_gap=max(d["relative_gap"] for d in docs),
        contracts=[
            sha256_file(controls.public(task, i)) for i in range(controls.PARTS)
        ],
    )
    raw = g.panel(x["targets"], range(6), 10240, choices)
    scores = [{r: g.signed(raw[i, r]) for r in RULES} for i in range(controls.N)]
    return scores, meta


def score(task, check):
    tables = proposed(task)
    panels = original_check(task, tables)
    values = g.panel(tables["targets"], range(6), 10240, tables["choices"])
    gaps = {k: g.signed(v) for k, v in values.items()}
    for label, points in values.items():
        assert panels["new2"]["counts"][label] == points[:2]
    controls_scores, sham = summarize_controls(task, tables)
    outcome = dict(
        task=task,
        primary=list(PRIMARY),
        den=10240,
        unit="quarter decisions",
        orientations=["mean", "correct-left", "correct-right"],
        controls=sham,
        signed_controls=controls_scores,
        signed=gaps,
        prospective=values,
        panels=panels,
        grids=tables["keys"],
        freeze=sha256_file(l.manifest(task)),
        protocols=[l.PLAN, controls.PLAN],
        implementation=[sha256_file(k.__file__) for k in (g, ref, ref.j, ref.cc, new)],
        reporter=sha256_file(__file__),
    )
    f = OUT / (task + ".json")
    if not check and not f.exists():
        save_json(f, outcome)
    assert load_json(f) == outcome
    print(task, gaps)


def compare(check):
    docs = {t: load_json(OUT / (t + ".json")) for t in TASKS}
    factor = 100 / 10240
    inputs = {}
    for t, z in docs.items():
        assert z["task"] == t and z["den"] == 10240
        assert z["reporter"] == sha256_file(__file__) and z["implementation"][
            0
        ] == sha256_file(g.__file__)
        assert z["freeze"] == sha256_file(l.manifest(t)) == new.q.FROZEN[t]
        inputs[t] = sha256_file(OUT / (t + ".json"))
    analyses = {}
    for side in range(3):
        release = {t: v["signed"]["released"][side] * factor for t, v in docs.items()}
        observed = {
            t: {k: v["signed"]["calibrated_" + k][side] * factor for k in RULES}
            for t, v in docs.items()
        }
        null = [
            {
                t: {k: s["signed_controls"][i][k][side] * factor for k in RULES}
                for t, s in docs.items()
            }
            for i in range(controls.N)
        ]
        orientation = docs[TASKS[0]]["orientations"][side]
        assert all(d["orientations"][side] == orientation for d in docs.values())
        analyses[orientation] = dict(
            release=release,
            observed=observed,
            comparisons=g.evaluate(observed, null, release),
        )
    out = dict(
        data=inputs,
        n_controls=controls.N,
        unit="percentage points",
        studies=analyses,
        implementation=sha256_file(__file__),
    )
    f = OUT / "comparison.json"
    if not check and not f.exists():
        save_json(f, out)
    assert load_json(f) == out
    print(analyses["mean"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=(*TASKS, "compare"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.task == "compare":
        compare(a.check)
    else:
        score(a.task, a.check)
