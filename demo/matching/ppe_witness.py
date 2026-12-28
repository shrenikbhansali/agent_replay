"""Evaluate a held-out model set on already fixed winner assignments."""

from itertools import combinations
from pathlib import Path
import json
import numpy as np

import champion as ch
import check_champion as cc
import ppe

FREEZE = "99062c133a492b4190b0fdc5f76363f0a457e9204e713903833fbd33030039fc"


def summarize(names, den, values, focus, keys):
    """Strict outcomes among the extra models, plus winner survival among all."""
    subset = np.array([values[k]["points"] for k in keys])
    baseline = values["original"]["points"]
    result = {}
    for a, b in combinations(range(13, 16), 2):
        delta = subset[:, a] - subset[:, b]
        original = baseline[a] - baseline[b]
        flip = (delta * original) < 0
        result[names[a] + "-" + names[b]] = dict(
            original=original,
            min=int(delta.min()),
            max=int(delta.max()),
            interval_pp=(100 * np.array([delta.min(), delta.max()]) / den).tolist(),
            flips=int(flip.sum()),
            ties=int((delta == 0).sum()),
            tests=len(keys),
            crosses=bool(delta.min() < 0 < delta.max()),
            flip_tests=[keys[j] for j in np.flatnonzero(flip)],
        )
    nominees = [k for k in keys if k in focus]
    lead = sum(values[k]["winners"] == [focus[k]] for k in nominees)
    co = sum(focus[k] in values[k]["winners"] for k in nominees)
    return dict(
        tests=keys,
        pairs=result,
        strict=lead,
        at_least_joint=co,
        targeted=len(nominees),
        minimum_pp=(100 * subset.min(0) / den).tolist(),
        maximum_pp=(100 * subset.max(0) / den).tolist(),
    )


def lookup(root, folder, task, rule, data):
    """Read exactly the private vectors stamped in the frozen winner study."""
    assert ppe.digest(folder / "check.json") == FREEZE
    slug = task + "_" + rule
    record = json.loads((folder / "check.json").read_bytes())["checked"][slug]
    path = folder / (slug + ".json")
    assert ppe.digest(path) == record["source"]
    original = json.loads(path.read_bytes())
    names, b = ch.problem(root, task, rule, data)
    m = len(names)
    assert m == 16 and names[:13] == original["names"] and b["den"] == original["den"]
    rows, names2, den = cc.matrices(root, task, rule, data)
    assert names == names2 and den == b["den"]
    comp0 = sum(p[o] for p, o, _ in rows).tolist()
    base = ch.record(b, b["original"])
    assert cc.details(rows, [o for p, o, e in rows], comp0, den) == base
    assert base["points"][:13] == original["original"]["points"]
    values = dict(original=base)
    focus = {}
    needed = {"covariance": original["covariance"]}
    for j, q in enumerate(original["targets"]):
        needed["best_" + str(j)] = q["best"]
        if q["status"] == "winner":
            needed["cheap_" + str(j)] = q["cheap"]
            focus["best_" + str(j)] = j
            focus["cheap_" + str(j)] = j
    with np.load(root / "champions" / (slug + ".npz"), allow_pickle=False) as z:
        assert set(z.files) == set(needed)
        for k, prior in needed.items():
            vec = z[k]
            assert prior["fingerprint"] == ch.digest(vec)
            current = ch.record(b, vec + b["start"])
            assert prior["points"] == current["points"][:13]
            assert current == cc.details(rows, vec, comp0, den)
            if k in focus:
                assert prior["winners"] == [focus[k]]
            values[k] = current
    chosen = [k for k in focus if k.startswith("best_")]
    cheap = [k for k in focus if k.startswith("cheap_")]
    # The primary set has the best witness for each viable target, not the
    # solutions for the unattainable targets or the low-cost variants.
    assert chosen and len(chosen) == record["winners"]
    groups = dict(
        primary=chosen + ["covariance"],
        winners=chosen,
        cheapest=cheap,
        all_search=list(needed),
    )
    tables = {k: summarize(names, den, values, focus, ids) for k, ids in groups.items()}
    return dict(
        task=task,
        rule=rule,
        names=names,
        den=den,
        prior=record["source"],
        scores=values,
        summary=tables,
    )


def evaluate(root, folder, data):
    root, folder = Path(root), Path(folder)
    results = {}
    for t in (*ppe.TASKS, "macro"):
        for rule in ch.MODES:
            table = lookup(root, folder, t, rule, data)
            out = table["summary"]["primary"]
            print(
                t,
                rule,
                out["strict"],
                out["targeted"],
                [
                    (k, v["flips"], np.round(v["interval_pp"], 3).tolist())
                    for k, v in out["pairs"].items()
                ],
                flush=True,
            )
            results[t + "_" + rule] = table
    return results
