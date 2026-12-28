"""Verify the new comparison law without computing a single covariance.

Enumerate every (old assignment, proposed assignment, queried position).
Use an independent sparse matching implementation for the protected budget.
"""

import argparse
from itertools import permutations
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

import ppe


def build(data, row, grid):
    y = data["y"][row]
    a, b = data["original"][row].T
    left = y[a].astype(bool)
    assert (y[b] == ~left).all()
    right = np.where(left, a, b)
    wrong = np.where(left, b, a)

    def valid(seq):
        return (
            Counter(zip(seq, left, strict=True)),
            sorted(Counter(zip(seq, right, strict=True)).values()),
        )

    requirement = valid(wrong)
    vectors = np.array(
        [t for t in sorted(set(permutations(wrong))) if valid(t) == requirement]
    )
    n, m = vectors.shape
    assert n and m == 5
    if grid is None:
        scores = data["scores"][row, :, :13]
        x = scores[np.where(left, right, vectors)]
        w = scores[np.where(left, vectors, right)]
        z = ((x > w) == left[None, :, None]).astype(np.int64)
        units = 1
    else:
        idx = np.array(
            [next(j for j, a in enumerate(wrong) if a == b) for b in vectors.ravel()]
        ).reshape(n, m)
        z = grid[row, np.arange(m), idx].sum(2).astype(np.int64)
        units = 4
    return right, vectors, z, units


def permutation(cost):
    """Ties favor changing a whole row. All sparse edge weights are positive."""
    n = cost.shape[0]
    if n == 1:
        return np.zeros(1, dtype=int)
    assert np.all(np.diag(cost) == 0)
    obj = 1 + (n + 1) * cost + (cost != 0)
    i, j = min_weight_full_bipartite_matching(csr_matrix(obj), maximize=True)
    assert np.array_equal(i, np.arange(n)) and np.array_equal(np.sort(j), i)
    assert (j != i).all()
    return j


def analyze(good, vectors, z, units):
    """Directed score changes, in fractions, and renewal counts per row."""
    n, m, h = z.shape
    assert vectors.shape == (n, m) and m >= 2 and z.max() <= units and z.min() >= 0
    i, j = np.indices((n, n)).reshape(2, -1)
    count = (vectors[i] != vectors[j]).sum(1)
    cost = count.reshape(n, n)
    full_optim = int(cost[np.arange(n), permutation(cost)].sum())
    all_change = np.zeros((4, h, h), np.int64)
    denom = 1
    for k in range(2, m + 1):
        denom = int(np.lcm(denom, k))
    edited = np.zeros((2, h, 7))
    tested = 0
    total = n * n * m
    for k in range(m):
        # Old trigger state times the difference between proposing V and keeping U.
        pos = z[i, k]
        neg = units - pos
        w = pos - neg
        original = z[i]
        new = z[j]
        old = original.sum(1)
        future = new.sum(1)
        self_change = new[:, k] - original[:, k]
        left = new[:, np.arange(m) != k].sum(1) - original[:, np.arange(m) != k].sum(1)
        all_change[0] += w.T @ (future - old)
        all_change[1] += w.T @ self_change
        all_change[2] += w.T @ left
        assert np.array_equal(left + self_change, future - old)
        mask_good = (np.array(good) != good[k])[None, :]
        # Old queried identities are the same mask in both arms.
        old_remaining = mask_good & (vectors[i] != vectors[i, k, None])
        new_remaining = mask_good & (vectors[j] != vectors[i, k, None])

        def scored(x, mask):
            length = mask.sum(1)
            value = (x * mask[:, :, None]).sum(1)
            return value * (denom // np.maximum(1, length))[:, None]

        ok = (new_remaining.sum(1) > 0).reshape(n, n).all(1)
        assert np.all(old_remaining[ok[i]].sum(1) > 0)
        tested += int(ok.sum())
        response_delta = scored(new, new_remaining) - scored(original, old_remaining)
        all_change[3] += w[ok[i]].T @ response_delta[ok[i]]
        # One proposed permutation or an independent conditional draw per block.
        K = np.zeros((n, n))
        order = np.full(n, -1, int)
        for opponent in set(vectors[:, k]):
            indices = np.flatnonzero(vectors[:, k] == opponent)
            sub = cost[np.ix_(indices, indices)]
            pi = permutation(sub)
            order[indices] = indices[pi]
            K[np.ix_(indices, indices)] = 1 / len(indices)
        assert np.array_equal(np.sort(order), np.arange(n))
        assert (vectors[order, k] == vectors[:, k]).all()
        for s, hits in enumerate([pos, neg]):
            actual = hits.reshape(n, n, h)[:, 0, :]
            # Both proposal kernels conserve all incoming state probabilities.
            err = (K.T @ actual) - actual
            assert np.max(abs(err)) < 1e-10 and np.array_equal(actual[order], actual)
            x = hits.T
            edited[s, :, 0] += x @ count / n
            edited[s, :, 1] += x @ (count > 0) / n
            edited[s, :, 2] += x @ (K.ravel() * count)
            edited[s, :, 3] += x @ (K.ravel() * (count > 0))
            D = cost[np.arange(n), order]
            edited[s, :, 4] += actual.T @ D
            edited[s, :, 5] += actual.T @ (D > 0)
            edited[s, :, 6] += actual.sum(0)
    scale = [total * m, total, total * (m - 1), max(1, tested) * n * denom]
    raw = all_change / (np.asarray(scale)[:, None, None] * units**2)
    assert np.array_equal(all_change[0], all_change[1] + all_change[2])
    diff = raw - np.diagonal(raw, axis1=1, axis2=2)[:, :, None]
    return dict(
        delta=diff,
        tested=tested,
        total=n * m,
        change=edited / (n * m * units),
        optimum=full_optim / n,
        grid=z.mean((0, 1)) / units,
    )


def summarize(results):
    keep = [row for row in results if row["tested"]]
    assert keep

    def avg(z):
        return np.mean(z, 0)

    a = avg([r["delta"] for r in results])
    a[3] = avg([r["delta"][3] for r in keep])
    return dict(
        rows=len(results),
        dropped=len(results) - len(keep),
        tests=sum(x["total"] for x in results),
        eligible=sum(x["tested"] for x in results),
        fraction=float(np.mean([x["tested"] / x["total"] for x in results])),
        delta=a,
        edits=avg([x["change"] for x in results]),
        maximum=avg([x["optimum"] for x in results]),
    )


def report(v):
    names = ("full", "focal", "rest", "exclude_both")
    a = v["delta"]
    h = len(a[0])
    mask = ~np.eye(h, dtype=bool)
    cases = {}
    for name, values in zip(names, 100 * a, strict=True):
        x = values[mask]
        cases[name] = dict(
            positive=int((x > 1e-9).sum()),
            negative=int((x < -1e-9).sum()),
            smallest=float(x.min()),
            largest=float(x.max()),
            average=float(x.mean()),
            median=float(np.median(x)),
            effects=values.tolist(),
        )
    return dict(
        n=int(h * (h - 1)),
        outcomes=cases,
        turnover=v["edits"].tolist(),
        maximum=float(v["maximum"]),
        coverage={k: q for k, q in v.items() if k not in ["delta", "edits", "maximum"]},
    )


def verify(doc, target):
    for name in ("full", "focal", "rest"):
        v = doc["outcomes"][name]
        t = target["results"][name]
        np.testing.assert_allclose(v["effects"], t["effects"], rtol=0, atol=1e-9)

    def match(x, y):
        assert abs(x - y) < 1e-9, (x, y)

    pw = np.array(doc["turnover"])
    for name, z in (("win", pw[0]), ("miss", pw[1]), ("always", pw.sum(0))):
        ref = target["edits"][name]
        for j, kind in enumerate(
            ["changed", "rows", "protected", "protected_rows", "optimal"]
        ):
            match(z[:, j].mean(), ref[kind]["mean"])
            match(z[:, j].min(), ref[kind]["minimum"])
            match(z[:, j].max(), ref[kind]["maximum"])
    match(doc["maximum"], target["edits"]["optimal_always"])


def finish(sets):
    row = {}
    for k in ("delta", "edits", "maximum"):
        row[k] = np.mean([x[k] for x in sets.values()], axis=0)
    return dict(tables={t: report(z) for t, z in sets.items()}, mean=report(row))


def compute(store, tasks, grid=None, targets=None):
    blocks = {}
    for task in tasks:
        data, _ = ppe.load(store, task)
        points = None if grid is None else grid[task]
        block = [analyze(*build(data, i, points)) for i in range(len(data["y"]))]
        blocks[task] = summarize(block)
        print(task, blocks[task]["fraction"], flush=True)
    out = finish(blocks)
    if targets is not None:
        for t, z in out["tables"].items():
            verify(z, targets["tables"][t])
        if set(tasks) == set(ppe.TASKS):
            verify(out["mean"], targets["mean"])
    print("exclude both pp", out["mean"]["outcomes"]["exclude_both"]["average"])
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--save", type=Path)
    a = parser.parse_args()
    ref = json.loads(a.results.read_text())
    out = compute(a.store, sorted(ref["tables"]), targets=ref)
    if a.save:
        with a.save.open("x") as f:
            json.dump(out, f, sort_keys=True, indent=2)
            f.write("\n")
