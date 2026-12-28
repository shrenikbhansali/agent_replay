"""One integral opponent assignment shared by the entire reward-model leaderboard.

LP solutions only guide search. Upper bounds and infeasibility have integer
certificates. Positive claims require an explicit legal set of opponents.
"""

import argparse
from hashlib import sha256
from itertools import product
import json
from math import lcm
from pathlib import Path
import tempfile

import numpy as np

import match
import ppe

PLAN = "8e1386d8213e2c2778e9e22f4577376866b746de41aae001871c065138114e68"
SCALE = 10**9
HERE = Path(__file__).resolve().parent
PANELS = (*ppe.TASKS, "macro")
MODES = ("official", "half")


def check_plan():
    assert ppe.digest(HERE.parents[1] / "prereg/v4_champion.md") == PLAN


def problem(root, tag, rule, scores=None):
    names = None
    parts = []
    tasks = ppe.TASKS if tag == "macro" else (tag,)
    for task in tasks:
        x, source = ppe.load(root, task)
        assert source["models"][-1] == "NaiveVerbosityModel"
        if not names:
            names = source["models"][:-1]
        assert names == source["models"][:-1] and len(names) == 13
        s = x["scores"][:, :, :13]
        if scores is not None:
            assert scores[task].shape == (*s.shape[:2], 3)
            s = np.concatenate([s, scores[task]], axis=-1)
        design = match.support(x["y"], x["original"])
        parts.append(match.alternatives(s, x["length"], design))
    if scores is not None:
        names = [*names, *scores["names"]]
    return names, merge(parts, rule)


def merge(parts, rule):
    sizes = [len(a["n"]) for a in parts]
    factor = lcm(*sizes)
    w = [factor // n for n in sizes]
    key = "count" if rule == "official" else "half"
    den = (5 if key == "count" else 10) * len(parts) * factor
    p = np.concatenate(
        [m * a[key].astype(np.int64) for m, a in zip(w, parts, strict=True)]
    )
    count = np.concatenate([a["n"] for a in parts])
    slots = np.concatenate([a["slots"] for a in parts])
    c = (slots > 0).astype(np.int64)
    start = np.cumsum(count) - count
    rows = np.repeat(np.arange(len(count)), count)
    original = np.where(c == 0)[0]
    assert np.array_equal(rows[original], np.arange(len(count)))
    assert 0 <= p.min() <= p.max() <= 5120
    return dict(
        p=p, c=c, start=start, rows=rows, original=original, slots=slots, den=den
    )


def digest(x):
    return sha256(np.asarray(x, "<i8").tobytes()).hexdigest()


def moves(before, after):
    a, b = np.triu_indices(len(before), 1)
    x, y = (v[a] - v[b] for v in (before, after))
    return dict(
        flips=int(np.sum(np.sign(x) * np.sign(y) < 0)),
        broken=int(np.sum((x == 0) & (y != 0))),
        new_ties=int(np.sum((x != 0) & (y == 0))),
    )


def record(b, indices, target=None):
    assert np.array_equal(b["rows"][indices], np.arange(len(b["start"])))
    val = b["p"][indices].sum(axis=0)
    released = b["p"][b["original"]].sum(axis=0)
    report = dict(
        points=val.tolist(),
        percent=(100.0 * val / b["den"]).tolist(),
        row_edits=int(b["c"][indices].sum()),
        slot_edits=int(b["slots"][indices].sum()),
        fingerprint=digest(indices - b["start"]),
        winners=np.flatnonzero(val == val.max()).tolist(),
        **moves(released, val),
    )
    if target is not None:
        report["margin"] = int(val[target] - np.delete(val, target).max())
    return report


def covariance(b):
    """Minimum score covariance, resolving every local tie by lexicographic order."""
    released = b["p"][b["original"]].sum(0)
    centered = len(released) * released - released.sum()
    score = b["p"] @ centered
    row = b["rows"]
    matches = np.flatnonzero(score == np.minimum.reduceat(score, b["start"])[row])
    return matches[np.r_[True, np.diff(row[matches]) > 0]]


def lp(b, d, price):
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix

    n, choices = len(b["start"]), len(d)
    extra = int(not price)
    design = csr_matrix(
        (np.ones(choices), (b["rows"], np.arange(choices))), shape=(n, choices + extra)
    )
    obj = b["c"] if price else np.r_[np.zeros(choices), -1.0]
    ub = -d.T if price else np.column_stack((-d.T, np.ones(d.shape[1])))
    rhs = np.full(d.shape[1], -int(price))
    bounds = (0, None) if price else [(0, None)] * choices + [(None, None)]
    res = linprog(
        obj,
        A_ub=csr_matrix(ub),
        b_ub=rhs,
        A_eq=design,
        b_eq=np.ones(n),
        method="highs-ds",
        bounds=bounds,
        options={"presolve": True},
    )
    if not res.success:
        raise ValueError(res.message)
    frac = np.clip(res.x[:choices], 0.0, 1.0)
    np.testing.assert_allclose(np.add.reduceat(frac, b["start"]), 1.0, atol=2e-7)
    raw = -np.asarray(res.ineqlin.marginals)
    assert np.isfinite(raw).all()
    m = np.rint(np.maximum(0.0, raw) * SCALE).astype(np.int64)
    bound, cert = certificate(b, d, m, price)
    assert abs(bound - (res.fun if price else -res.fun)) < 1.1
    return frac, bound, cert


def certificate(b, d, rival, price):
    """Any nonnegative integers work. Exact ceil for cost, floor for margin."""
    assert rival.dtype == np.int64 and int(rival.min()) >= 0
    z = sum(map(int, rival))
    assert z * (1 + int(np.abs(d).max())) + SCALE < 2**62
    weighted = d @ rival
    if price:
        row = np.minimum.reduceat(SCALE * b["c"] - weighted, b["start"])
        num = z + sum(map(int, row))
        den = SCALE
        bound = -((-num) // den)
    else:
        assert z > 0
        num = sum(map(int, np.maximum.reduceat(weighted, b["start"])))
        den = z
        bound = num // den
    return bound, dict(multipliers=rival.tolist(), numerator=num, denominator=den)


def integer(b, d, x, price):
    """Enumerate rounding choices at the nonintegral blocks of a basic solution."""
    totals = np.add.reduceat((x > 1e-7).astype(int), b["start"])
    assert totals.min() > 0
    active = np.flatnonzero(totals > 1)
    keep = np.flatnonzero(x > 1e-7)
    chosen = keep[np.r_[True, np.diff(b["rows"][keep]) != 0]]
    if len(active):
        sets = [keep[b["rows"][keep] == i] for i in active]
        assert sum(len(k) - 1 for k in sets) <= d.shape[1] + 1
        base = d[chosen].sum(0) - d[chosen[active]].sum(0)
        eligible = np.asarray(list(product(*sets)), int)
        margins = (base + d[eligible].sum(1)).min(1)
        costs = b["c"][eligible].sum(1)
        slots = b["slots"][eligible].sum(1)
        if price and (margins > 0).any():
            order = np.lexsort((slots, -margins, costs, margins <= 0))
        else:
            order = np.lexsort((slots, costs, -margins))
        chosen[active] = eligible[order[0]]
    return chosen


def maximize(b, j):
    scores = b["p"]
    d = scores[:, j, None] - np.delete(scores, j, axis=1)
    fraction, upper, proof = lp(b, d, False)
    example = integer(b, d, fraction, False)
    lead = record(b, example, j)
    assert lead["margin"] <= upper
    result = dict(best=lead, upper=upper, certificate=proof)
    portfolio = {"best": example}
    if lead["margin"] > 0:
        if (
            j in record(b, b["original"])["winners"]
            and record(b, b["original"], j)["margin"] > 0
        ):
            low, cert = certificate(b, d, np.zeros(d.shape[1], np.int64), True)
            witness = b["original"]
        else:
            frac, low, cert = lp(b, d, True)
            witness = integer(b, d, frac, True)
            if d[witness].sum(0).min() <= 0:
                witness = example
        cheap = record(b, witness, j)
        assert cheap["margin"] >= 1 and cheap["row_edits"] >= low
        result.update(
            cheap=cheap, lower_cost=low, cost_certificate=cert, status="winner"
        )
        portfolio["cheap"] = witness
    elif upper < 1:
        result["status"] = "impossible"
    else:
        result["status"] = "unresolved"
    return result, portfolio


def solve(names, b):
    cov = covariance(b)
    rev = record(b, cov)
    ref = record(b, b["original"])
    report = dict(
        names=names, den=b["den"], original=ref, covariance=rev, n=len(b["start"])
    )
    bundle = dict(covariance=cov)
    tests = []
    for j in range(len(names)):
        cell, choices = maximize(b, j)
        tests.append(cell)
        for k, v in choices.items():
            bundle[f"{k}_{j}"] = v
        print(
            j,
            names[j],
            cell["status"],
            cell["best"]["margin"],
            cell["upper"],
            cell.get("lower_cost"),
            cell.get("cheap", {}).get("row_edits"),
            flush=True,
        )
    report.update(
        targets=tests,
        winners=sum(c["status"] == "winner" for c in tests),
        excluded=sum(c["status"] == "impossible" for c in tests),
    )
    return report, {k: v - b["start"] for k, v in bundle.items()}


def store(cache, slug, arrays):
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / (slug + ".npz")
    if path.is_file():
        with np.load(path, allow_pickle=False) as s:
            assert set(s.files) == set(arrays)
            for k, v in arrays.items():
                np.testing.assert_array_equal(s[k], v)
        return
    with tempfile.NamedTemporaryFile(dir=cache) as tmp:
        np.savez_compressed(tmp, **arrays)
        tmp.flush()
        path.write_bytes(Path(tmp.name).read_bytes())


def evaluate(root, output, tag, rule):
    import scipy

    check_plan()
    names, b = problem(root, tag, rule)
    r, examples = solve(names, b)
    old = json.loads((output / "ppe.json").read_bytes())
    assert old["models"][:-1] == names
    metric = "released" if rule == "official" else "half_released"
    prev = old["panels"][tag]["values"][metric]
    np.testing.assert_allclose(prev[:13], r["original"]["percent"], atol=1e-9)
    r.update(
        reference=ppe.digest(output / "ppe.json"),
        plan=PLAN,
        task=tag,
        rule=rule,
        scipy=scipy.__version__,
        program=ppe.digest(__file__),
        matcher=ppe.digest(match.__file__),
    )
    slug = tag + "_" + rule
    path = output / "champions" / (slug + ".json")
    store(root / "champions", slug, examples)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file():
        assert json.loads(path.read_bytes()) == r
    else:
        path.write_text(json.dumps(r, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(
        tag,
        rule,
        r["winners"],
        "of",
        len(names),
        "excluded",
        r["excluded"],
        "largest feasible change",
        max(d["best"]["flips"] for d in r["targets"]),
        "covariance",
        r["covariance"]["flips"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("task", choices=(*PANELS, "all"))
    cli.add_argument("--rule", choices=MODES, default="official")
    args = cli.parse_args()
    for tag in PANELS if args.task == "all" else (args.task,):
        evaluate(args.root, args.output, tag, args.rule)
