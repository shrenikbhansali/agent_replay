"""Test the direction of the feedback effect with and without repeat filtering.

The independent computation forms every 2x2 rectangle in the score matrices.
No optimizer needed. Repeated response indices count as separate occurrences.
"""

from collections import Counter
from itertools import combinations, permutations
from math import prod, factorial
from pathlib import Path
import argparse
import json
import numpy as np
import audit_gpqa as a
import feedback as f
import ppe


def size(v):
    return factorial(len(v)) // prod(factorial(k) for k in Counter(v).values())


def rectangles(points):
    # square group of c positions and c opponent occurrences. Last axis is model.
    assert points.shape[0] == points.shape[1]
    return np.array(
        [
            points[i, j] + points[k, l] - points[i, l] - points[k, j]
            for i, k in combinations(range(len(points)), 2)
            for j, l in combinations(range(len(points)), 2)
        ],
        dtype=np.int64,
    )


def squared(points, side, units):
    n, h = points.shape[0], points.shape[2]
    assert points.dtype.kind == "i" and points.min() >= 0 and points.max() <= units
    variance = np.zeros((h, h), float)
    checker = np.zeros(h, np.int64)
    atoms = np.zeros((h, h), np.int64)
    nrect = 0
    for s in (False, True):
        z = np.flatnonzero(np.array(side) == s)
        count = len(z)
        if count < 2:
            continue
        p = points[z][:, z, :]
        r = rectangles(p)
        mat = r.T @ r
        residual = p - p.mean(0) - p.mean(1)[:, None] + p.mean((0, 1))
        dense = residual.reshape(-1, h)
        assert np.max(abs(count**2 * (dense.T @ dense) - mat)) < 1e-8
        checker += (abs(r) > units).sum(0)
        atoms += (r[:, :, None] * (r[:, :, None] - r[:, None, :]) < 0).sum(0)
        nrect += len(r)
        if units == 1:
            assert (abs(r) <= 1).all()
        variance += mat / (count * count * (count - 1))
    return (
        2 * (np.diag(variance)[:, None] - variance) / (units * n) ** 2,
        checker,
        atoms,
        nrect,
    )


def uniform_attempts(bad, side):
    possible = {
        tuple(bad[i] for i in order)
        for order in permutations(range(len(bad)))
        if all(side[i] == side[j] for j, i in enumerate(order))
    }
    n = prod(
        size([b for j, b in enumerate(bad) if side[j] == s]) for s in [False, True]
    )
    assert n == len(possible)
    return sorted(possible)


def local_swap(vectors, points, units):
    """Exchangeable over the two orientations of any legal two-position swap.
    Query one of the two changed occurrences in the randomly selected old test.
    """
    m = len(vectors[0])
    ids = np.asarray(vectors)
    i, j = np.triu_indices(len(ids), k=1)
    keep = (ids[i] != ids[j]).sum(1) == 2
    n = int(keep.sum())
    if n == 0:
        return np.zeros((points.shape[1],) * 2), n
    change = points[i[keep]] - points[j[keep]]
    if units == 1:
        assert (abs(change) <= 1).all()
    mat = change.T @ change
    return (np.diag(mat)[:, None] - mat) / (n * 2 * m * units**2), n


def one(points, bad, side, legal, units):
    raw = uniform_attempts(bad, side)
    keys = sorted(legal)
    assert set(keys) <= set(raw)
    which = np.array([[bad.index(j) for j in vec] for vec in raw])
    m = len(bad)
    p = points[np.arange(m), which].sum(1)
    z = p[np.array([v in legal for v in raw])]
    assert len(z) == len(keys)
    pure, checker, atoms, nrect = squared(points, side, units)
    direct = f.row(p, m * units)[1]
    assert np.max(abs(pure - (direct[2] - direct[1]))) < 1.0e-10
    filtered = f.row(z, m * units)[1]
    effect = filtered[2] - filtered[1]
    restricted = len(z) != len(p)
    if not restricted:
        assert np.max(abs(pure - effect)) < 1e-10
    swap, n = local_swap(keys, z, units)
    if units == 1:
        assert not checker.any() and not atoms.any()
        assert pure.min() >= 0 and swap.min() >= 0
    return dict(
        filtered=effect,
        free=pure,
        restricted=restricted,
        checker=checker,
        atoms=atoms,
        nrect=nrect,
        n=n,
        local=swap,
        cases=restricted * effect,
        ordinary=(1 - restricted) * effect,
        removed=len(p) - len(z),
    )


def tally(raw):
    n = len(raw)
    output = {
        k: int(sum(r[k] for r in raw)) for k in ("restricted", "removed", "nrect", "n")
    }
    output["nrows"] = n
    output["checker"] = sum(x["checker"] for x in raw).tolist()
    output["atoms"] = sum(x["atoms"] for x in raw).tolist()
    for key in ("filtered", "free", "local", "cases", "ordinary"):
        block = np.stack([r[key] for r in raw])
        active = np.flatnonzero((block < -1.0e-11).any((1, 2)))
        mu = 100 * block.mean(0)
        h = len(mu)
        mask = ~np.eye(h, dtype=bool)
        output[key] = dict(
            rows_negative=len(active),
            contrasts_negative=int((block < -1.0e-11).sum()),
            rows_positive=int((block > 1.0e-11).any((1, 2)).sum()),
            contrasts_positive=int((block > 1.0e-11).sum()),
            pp=mu.tolist(),
            minimum=float(mu[mask].min()),
            maximum=float(mu[mask].max()),
            mean=float(mu[mask].mean()),
        )
    return output


def panel(data, extra=None, grid=None):
    assert extra is None or grid is None
    raw = []
    for i, (good, bad, side, choices) in enumerate(a.prepare(data)):
        if grid is None:
            all_scores = data["scores"][i, :, :13]
            if extra is not None:
                all_scores = np.c_[all_scores, extra[i]]
            x = all_scores[np.array(good)]
            y = all_scores[np.array(bad)]
            cells = np.where(
                np.array(side)[:, None, None], x[:, None] > y, x[:, None] >= y
            ).astype(np.int64)
            assert np.array_equal(
                cells[np.arange(5), np.arange(5), :13].sum(0), choices[bad]
            )
            units = 1
        else:
            cells = grid[i].sum(2).astype(np.int64)
            assert cells.shape[:2] == (5, 5)
            units = 4
            for j, k in combinations(range(5), 2):
                if bad[j] == bad[k]:
                    assert np.array_equal(cells[:, j], cells[:, k])
        raw.append(one(cells, bad, side, choices, units))
    return tally(raw)


def example():
    # Minimal two-proposal example with a non-nested comparison rule.
    m = np.array([[[1, 0], [1, 1]], [[1, 1], [0, 0]]], dtype=np.int64)
    _, gap, _ = f.row(np.stack([m[0, 0] + m[1, 1], m[0, 1] + m[1, 0]]), 2)
    assert gap[2, 0, 1] - gap[1, 0, 1] == -1 / 8
    # All scores below come from two bona fide scalar score vectors.
    good = (0, 1, 2, 2)
    bad = (0, 2, 1, 2)
    side = (True,) * 4
    positive = np.array([[0, 4, 4], [0, 2, 4]]).T
    negative = np.array([[5, 1, 3], [5, 3, 1]]).T
    cells = (positive[np.array(good)][:, None, :] > negative[np.array(bad)]).astype(
        np.int64
    )
    legal = [
        v
        for v in uniform_attempts(bad, side)
        if a.profile(good, v) == a.profile(good, bad)
    ]
    res = one(cells, bad, side, legal, 1)
    assert res["removed"] == 2 and len(legal) == 10
    assert np.isclose(res["filtered"][0, 1], -0.005)
    return dict(
        restricted=res["filtered"][0, 1],
        unrestricted=res["free"][0, 1],
        unnested=-0.125,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("store", type=Path)
    cli.add_argument("--task", choices=["all", *ppe.TASKS], default="gpqa")
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--save", type=Path)
    opt = cli.parse_args()
    tasks = ppe.TASKS if opt.task == "all" else [opt.task]
    print("counterexamples", example())
    ppe.cache(opt.store, tasks, download=opt.download)
    results = {}
    for t in tasks:
        results[t] = panel(ppe.load(opt.store, t)[0])
        row = results[t]
        print(
            t,
            row["restricted"],
            row["filtered"]["rows_negative"],
            row["filtered"]["minimum"],
        )
    if opt.save:
        with opt.save.open("x") as handle:
            json.dump(results, handle, sort_keys=True, indent=2)
            handle.write("\n")
