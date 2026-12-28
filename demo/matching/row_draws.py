"""Audit the independence assumption without changing any uniform row law."""

from argparse import ArgumentParser
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np

import audit_gpqa as reader
import dependence as d
import ppe


def odds(p):
    assert 0 <= p <= 1
    with localcontext() as c:
        c.prec = 22
        w = Decimal(p.numerator) / Decimal(p.denominator)
    return dict(prob=float(p), decimal=str(w))


def rates(m):
    win = d.chance(m, 1)
    tie = Q(m.get(0, 0), d.mass(m))
    return dict(win=odds(win), tie=odds(tie), loss=odds(1 - win - tie))


def procedure(rows):
    by_number = []
    by_position = []
    release = []
    for good, bad, side, data in rows:
        first = {}
        for perm in permutations(range(len(bad))):
            if any(side[i] != side[j] for i, j in enumerate(perm)):
                continue
            choice = tuple(bad[j] for j in perm)
            if reader.profile(good, bad) == reader.profile(good, choice):
                first.setdefault(choice, data[choice])
        assert set(first) == set(data)
        by_number.append(np.stack([data[k] for k in sorted(data)]))
        by_position.append(np.stack(list(first.values())))
        release.append(data[bad])
    return dict(slot=by_number, position=by_position), sum(release)


def contrasts(p, a, b):
    return [(x[:, b] - x[:, a]).tolist() for x in p]


def stats(order, groups, a, b):
    standard = contrasts(order["slot"], a, b)
    independent = d.block_draw(standard, range(len(groups)))
    mean = d.expectation(independent)
    lo, hi, common, no, yes = d.envelope(standard)
    detail = dict(independent=rates(independent))
    for name, bank in order.items():
        x = contrasts(bank, a, b)
        assert all(sorted(s) == sorted(t) for s, t in zip(x, standard, strict=True))
        for key, z in [("question", d.block_draw(x, groups)), ("task", d.shared(x))]:
            assert d.expectation(z) == mean
            assert lo <= d.chance(z, 1) <= hi
            detail[name + "_" + key] = rates(z)
    assert lo <= d.chance(independent, 1) <= hi
    return dict(
        mean_pp=float(mean * 20 / len(standard)),
        scheduled=detail,
        common=odds(common),
        bounds=[str(lo), str(hi)],
        lower=no,
        upper=yes,
    )


def task(root, t):
    data, meta = ppe.load(root, t)
    rows = reader.prepare(data)
    order, score = procedure(rows)
    rank = np.argsort(-score, kind="stable")
    a, b = map(int, rank[:2])
    assert score[a] > score[b]
    groups = data["groups"].tolist()
    results = {}
    for j in range(len(score)):
        if j == a:
            continue
        results[str(j)] = stats(order, groups, a, j)
    return dict(
        task=t,
        rows=len(rows),
        groups=len(set(groups)),
        data=meta["index"],
        leader=a,
        runner=b,
        decisions=score.tolist(),
        names=meta["models"][: len(score)],
        results=results,
    )


def public(root, tasks, check_inputs=True):
    if check_inputs:
        ppe.cache(root, tasks, download=False)
    meta = {
        k: sha256(Path(s).read_bytes()).hexdigest()
        for k, s in {
            "enumerate": reader.__file__,
            "inputs": ppe.__file__,
            "bounds": d.__file__,
            "program": __file__,
        }.items()
    }
    results = {t: task(root, t) for t in tasks}
    return dict(inputs=meta, tables=results)


def show(z):
    for name, p in z["tables"].items():
        k = p["results"][str(p["runner"])]
        lo, hi = k["bounds"]
        print(
            name,
            [float(f"{100*g['win']['prob']:.6g}") for g in k["scheduled"].values()],
            "comonotone",
            k["common"]["prob"],
            "bounds",
            lo,
            hi,
            "tight",
            k["lower"]["attained"],
            k["upper"]["attained"],
            sum(
                y["lower"]["attained"] + y["upper"]["attained"]
                for y in p["results"].values()
            ),
            "/ 24",
            flush=True,
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--task", choices=ppe.TASKS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    z = public(args.root, [args.task] if args.task else ppe.TASKS, not args.cached)
    show(z)
    if not args.check:
        with args.result.open("x") as f:
            json.dump(z, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    assert z == json.loads(args.result.read_bytes())
