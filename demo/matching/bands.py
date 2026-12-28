"""Disjoint single-score switches about one origin per unordered set of leaders."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from math import factorial
import os
from pathlib import Path
import time
import warnings

import numpy as np
import champion as ch
import check_champion as cc
import ppe
import rank_space as ranks


def plan(m, top, step, lead):
    """Spacing step for ranks within each group, lead at the cut."""
    group = np.zeros(m, bool)
    group[list(top)] = True
    k = len(top)
    a = m - k
    assert group.sum() == k and 0 < k < m and min(step, lead) >= 1
    need = np.where(group, (k - 1) * step, (a - 1) * step)
    target = group.astype(np.int64) * ((a - 1) * step + lead)
    return need, target


def system(b):
    from scipy.sparse import csr_matrix, vstack

    rows, low, high, owner = ranks.candidates(b, 1)
    take = np.flatnonzero(owner >= 0)
    n, m = len(b["start"]), b["p"].shape[1]
    places = csr_matrix(
        (np.ones(len(rows), int), (rows, np.arange(len(rows)))), shape=(n, len(rows))
    )
    counts = csr_matrix(
        (np.ones(len(take), int), (owner[take], take)), shape=(m, len(rows))
    )
    scores = b["p"][low]
    diffs = csr_matrix((scores[:, :-1] - scores[:, [-1]]).T)
    matrix = vstack([places, counts, diffs], format="csc")
    return dict(
        n=n, m=m, cols=np.stack([low, high, owner]), matrix=matrix, start=b["start"]
    )


def seek(data, top, step, lead, limit):
    from scipy.optimize import Bounds, LinearConstraint, milp

    need, target = plan(data["m"], top, step, lead)
    rhs = np.r_[np.ones(data["n"], int), need, target[:-1] - target[-1]]
    a = data["matrix"]
    n = a.shape[1]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        v = milp(
            np.zeros(n),
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, rhs, rhs),
            options={
                "time_limit": float(limit),
                "threads": 1,
                "parallel": False,
                "presolve": True,
            },
        )
    if v.x is None:
        return int(v.status), None
    y = np.rint(v.x).astype(int)
    assert set(np.unique(y)) <= {0, 1} and np.array_equal(a @ y, rhs)
    low, high, owner = data["cols"][:, y == 1]
    rec = np.stack([low - data["start"], high - data["start"], owner])
    return int(v.status), rec


def inspect(rows, alpha, top, step, lead):
    # Independently computed admissible matrices, with offsets relative to each row.
    m = rows[0][0].shape[1]
    assert alpha.shape == (3, len(rows))
    assert np.issubdtype(alpha.dtype, np.integer)
    base = np.zeros(m, np.int64)
    counts = np.zeros(m, int)
    for (lo, hi, j), (table, _, _) in zip(alpha.T, rows, strict=True):
        assert 0 <= lo < len(table) and 0 <= hi < len(table) and -1 <= j < m
        base += table[lo]
        if j < 0:
            assert lo == hi
        else:
            counts[j] += 1
            d = table[hi] - table[lo]
            d[j] -= 1
            assert np.ptp(d) == 0
    bottom = sorted(set(range(m)) - set(top))
    for group in (list(top), bottom):
        assert np.ptp(base[group]) == 0
        assert np.all(counts[group] == (len(group) - 1) * step)
    assert base[top[0]] - base[bottom[0]] == counts[bottom[0]] + lead
    return [int(base[bottom[0]]), int(base[top[0]])]


def apply(x, order, k, step):
    low, high, owner = x
    out = low.copy()
    for seq in (order[:k], order[k:]):
        for pos, j in enumerate(reversed(seq)):
            idx = np.flatnonzero(owner == j)[: pos * step]
            assert len(idx) == pos * step
            out[idx] = high[idx]
    return out


def init(data):
    global cached
    cached = data


def one(params):
    return seek(cached, *params)


def run(root, output, k, step, lead, seconds, workers, pilot, check):
    import scipy

    name = "gpqa_%d_%d_%d" % (k, step, lead)
    if pilot:
        name += "_sample"
    dst = output / "bands" / (name + ".json")
    store = root / "bands" / (name + ".npz")
    rows, names, den = cc.matrices(root, "gpqa", "official")
    n, m = len(rows), len(names)
    assert n == 512 and m == 13 and den == 2560
    choices = list(combinations(range(m), k))
    if pilot:
        index = np.argsort([sha256(bytes(q)).digest() for q in choices])[:18]
        choices = [choices[i] for i in index]
    cache = {}
    missing = []
    values = []
    start = time.monotonic()
    if check:
        with np.load(store, allow_pickle=False) as f:
            cache = {key: f[key] for key in f.files}
    else:
        people, b = ch.problem(root, "gpqa", "official")
        assert people == names
        data = system(b)
        print(n, m, len(choices), data["matrix"].shape, flush=True)
        with ProcessPoolExecutor(
            max_workers=workers, initializer=init, initargs=(data,)
        ) as ex:
            params = [(top, step, lead, seconds) for top in choices]
            for i, (status, x) in enumerate(ex.map(one, params)):
                if x is not None:
                    cache[str(i)] = x.astype(np.int16)
                if i < 18 or i % 100 == 0:
                    print(
                        k,
                        step,
                        lead,
                        i + 1,
                        status,
                        len(cache),
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
        ch.store(root / "bands", name, cache)
    for i, top in enumerate(choices):
        if str(i) not in cache:
            missing.append(i)
        else:
            x = cache[str(i)]
            values.append(inspect(rows, x, top, step, lead))
            rest = sorted(set(range(m)) - set(top))
            order = list(reversed(top)) + rest
            z = apply(x, order, k, step)
            score = sum(r[0][pos] for r, pos in zip(rows, z, strict=True))
            diffs = -np.diff(score[order])
            assert diffs.tolist() == [step] * (k - 1) + [lead] + [step] * (m - k - 1)
    assert len(cache) + len(missing) == len(choices)
    code = [ppe.digest(x) for x in (__file__, ranks.__file__, cc.__file__, ch.__file__)]
    rec = dict(
        k=k,
        step=step,
        lead=lead,
        n=n,
        m=m,
        den=den,
        grid=len(choices),
        found=len(cache),
        unresolved=missing,
        success=(not pilot and not missing),
        labels=names,
        base=values,
        outputs=[ch.digest(cache[key]) for key in sorted(cache, key=int)],
        certified=len(cache) * factorial(k) * factorial(m - k),
        all=factorial(m),
        code=code,
        scipy=scipy.__version__,
    )
    print(name, len(values), len(choices), rec["certified"], flush=True)
    if dst.is_file() or check:
        assert rec == json.loads(dst.read_bytes())
    else:
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_text(json.dumps(rec, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("k", type=int)
    p.add_argument("step", type=int)
    p.add_argument("lead", type=int)
    p.add_argument("--seconds", type=float, default=6)
    p.add_argument(
        "--workers", type=int, default=int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    )
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
