"""Check how the public best-of-k scorer couples the order across rows.

The first maximum wins an equal-score block. Inputs are public PPE scores. The
partial score curves are formed on all rows of a task, preserving duplicates.
"""

import ctypes as ct
from itertools import permutations
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import numpy as np
import ppe

METRICS = ("loss", "maximum", "endpoint")
FIELDS = ("loss", "mean_max_score", "mean_end_score")
ROOT = Path(__file__).resolve().parent
ALIGNMENTS = ("natural", "length", "truth", "shuffled")
K = 32


def compile_library(path):
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-fopenmp",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            str(ROOT / "curves.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    f = ct.CDLL(str(path)).trajectories
    f.restype = ct.c_int
    f.argtypes = (
        [ct.c_int] * 5
        + [np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")] * 3
        + [np.ctypeslib.ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS")]
    )
    return f


def ranks(x):
    """One plus how many entries have strictly smaller score. Equal values share a rank."""
    assert x.ndim == 2 and x.shape[1] <= K and not np.isnan(x).any()
    return (1 + (x[:, :, None] > x[:, None, :]).sum(-1)).astype(np.uint8)


def exact(scores, truth):
    """Return per-row expectations for every without-replacement prefix."""
    n, k = truth.shape
    assert scores.shape[1:] == (n, k) and scores.min() > 0 and scores.max() <= k
    ratio = np.array(
        [[comb(j, s) / comb(k, s) for s in range(1, k + 1)] for j in range(k + 1)]
    )
    oracle = 1 - ratio[k - truth.sum(1, dtype=int)]
    expectation = []
    for rank in scores:
        smaller = rank.astype(int) - 1
        equal = (rank[:, :, None] == rank[:, None, :]).sum(-1)
        weights = (ratio[smaller + equal] - ratio[smaller]) / equal[:, :, None]
        assert np.allclose(weights.sum(1), 1)
        pred = np.einsum("ijk,ij->ik", weights, truth)
        assert np.all(pred <= oracle + 1e-12)
        assert np.allclose(pred[:, 0], truth.mean(1))
        ties = rank == rank.max(1, keepdims=True)
        assert np.allclose(pred[:, -1], (ties * truth).sum(1) / ties.sum(1))
        expectation.append(pred)
    return np.asarray(expectation), oracle


def estimates(scores, truth):
    by_row, oracle = exact(scores, truth)
    gap = np.clip(oracle[None] - by_row, 0, 1)
    mu = by_row.mean(axis=1)
    g = gap.mean(axis=1)
    n = truth.shape[0]
    base = (g**2).mean(-1)
    extra = (gap * (1 - gap)).sum(axis=1).mean(axis=-1) / (n * n)
    return dict(
        curve=mu,
        oracle=oracle.mean(0),
        g=g,
        loss=base,
        variance=extra,
        independent=base + extra,
        per_example=gap.mean((1, 2)),
        maximum=mu.max(-1),
        at=mu.argmax(-1),
        endpoint=mu[:, -1],
    )


def align(scores, y, length, order, seed):
    m, n, k = scores.shape
    if order == "natural":
        loc = np.broadcast_to(np.arange(k), y.shape)
    elif order == "length":
        loc = np.argsort(length, axis=1, kind="stable")
    elif order == "truth":
        loc = np.argsort(y, axis=1, kind="stable")
    else:
        assert order == "shuffled"
        loc = np.random.default_rng(seed).permuted(
            np.broadcast_to(np.arange(k), y.shape), axis=1
        )
    return np.take_along_axis(scores, loc[None], 2), np.take_along_axis(y, loc, 1)


def trajectories(engine, r, y, orders):
    m, n, k = r.shape
    assert (
        n <= 512
        and r.dtype == np.uint8
        and 0 < r.min() <= r.max() <= k
        and y.shape == (n, k)
        and np.isin(y, [0, 1]).all()
    )
    assert orders.dtype == np.uint8 and orders.max() < k and orders.shape[1] == k
    assert orders.ndim == 2 or (orders.ndim == 3 and orders.shape[2] == n)
    t = len(orders)
    out = np.empty((t, m + 1, k), np.uint16)
    check = engine(
        n,
        m,
        k,
        t,
        int(orders.ndim == 2),
        np.ascontiguousarray(r.transpose(0, 2, 1)),
        np.ascontiguousarray(y.T, dtype=np.uint8),
        np.ascontiguousarray(orders),
        out,
    )
    assert check == 0 and np.all(out[:, :-1, :] <= out[:, [-1], :]) and out.max() <= n
    assert np.all(out[:, :-1, 0] == out[:, [-1], 0])
    return out


def literal(x, y, orders):
    """Direct Python port of the scoring convention, without vectorized argmax."""
    result = []
    for p in orders:
        if p.ndim == 1:
            z = x[:, p]
            t = y[:, p]
        else:
            z, t = [np.take_along_axis(u, p.T, 1) for u in (x, y)]
        chosen = np.array(
            [
                b[[np.argmax(a[: i + 1]) for i in range(len(a))]]
                for a, b in zip(z, t, strict=True)
            ]
        )
        result.append([chosen.sum(0), np.maximum.accumulate(t, axis=1).sum(0)])
    return np.array(result)


def inputs(folder, task, check_release=True):
    from zipfile import ZipFile
    from io import BytesIO
    import pandas as pd

    folder = Path(folder)
    board = (
        ppe.ensure(folder)
        if check_release
        else json.loads((folder / "board.json").read_text())
    )
    key = task + "_best_of_k"
    entry = board[key]
    pd.set_option("future.no_silent_downcasting", True)
    meta = {}
    pub = []
    out = []
    native = []
    known = label = length = None
    with ZipFile(folder / "data.zip") as z:
        files = {
            Path(k).stem: k
            for k in z.namelist()
            if k.startswith("data/" + key + "/") and k.endswith(".json")
        }
        assert len(files) == 14
        models = sorted(files.keys() - {ppe.CONTROL})
        missing = sorted(
            Path(k).stem
            for k in entry
            if k.endswith(".json") and k not in files.values()
        )
        assert missing == (["Qwen2.5-Math-RM-72B"] if task == "math" else [])
        for name in models:
            path = files[name]
            buf = z.read(path)
            rows = json.loads(buf)
            ids = sorted(map(ppe.tag, rows))
            if known is None:
                known = ids
            assert ids == known
            y, _, x, docs, bad = ppe.standardize(rows, known)
            x[bad] = -np.inf
            if docs:
                chars = np.array([[len(s) for s in doc] for q, doc in docs])
                if length is None:
                    length = chars
                else:
                    assert np.array_equal(chars, length)
            if label is None:
                label = y
            assert np.array_equal(y, label)
            frame = pd.read_json(BytesIO(buf)).replace({ppe.ERROR: -float("inf")})
            # The row key can be a digit string in JSON. Align on original record order.
            loc = sorted(range(len(rows)), key=lambda i: ppe.tag(rows[i]))
            assert frame["model_name"].tolist() == [r["model_name"] for r in rows]
            assert np.array_equal(np.array(frame["scores"].to_list())[loc], label)
            table = frame[[f"score_{i+1}" for i in range(K)]].to_numpy()[loc]
            assert not pd.isna(table).any()
            a = table.astype(float)
            assert np.array_equal(np.isneginf(a), bad) and np.isfinite(a[~bad]).all()
            ar, b = ranks(a), ranks(x)
            assert all(
                int(np.argmax(v)) == j for v, j in zip(table, ar.argmax(1), strict=True)
            )
            meta[name] = dict(
                errors=int(bad.sum()),
                missing=0,
                rank_rows=int(np.any(ar != b, axis=1).sum()),
                tie_rows=int(
                    np.any(
                        (ar[:, :, None] == ar[:, None, :])
                        != (b[:, :, None] == b[:, None, :]),
                        axis=(1, 2),
                    ).sum()
                ),
                top_equal=int(((ar == ar.max(1, keepdims=True)).sum(1) > 1).sum()),
            )
            out.append(ar)
            native.append(b)
            pub.append([entry[path]["all"][k] for k in FIELDS])
            del frame, buf, docs
    assert len(known) == (507 if task == "mbpp_plus" else 512) and length is not None
    a = np.stack(out)
    b = np.stack(native)
    smry = dict(scores=a, native=b, label=label, length=length, published=np.array(pub))
    return smry, dict(
        task=task,
        scorers=models,
        excluded=missing + [ppe.CONTROL],
        n=len(label),
        parsing=meta,
        pandas=pd.__version__,
        numpy=np.__version__,
    )


def checked(engine):
    rng = np.random.default_rng(23122)
    for k in [2, 3, 4, 5, 6, 7]:
        n = 5
        x = np.stack(
            [
                np.zeros((n, k)),
                rng.integers(0, k // 2 + 1, (n, k)),
                rng.normal(size=(n, k)),
            ]
        )
        x[1, 0, :2] = -np.inf
        y = (rng.uniform(size=(n, k)) < 0.4).astype(np.uint8)
        y[0, 0], y[0, -1] = 0, 1
        r = np.stack([ranks(z) for z in x])
        all_p = np.array(list(permutations(range(k))), dtype=np.uint8)
        common = trajectories(engine, r, y, all_p)
        assert np.allclose(
            common.mean(0) / n,
            np.vstack((exact(r, y)[0].mean(1), exact(r, y)[1].mean(0))),
        )
        iid = rng.permuted(
            np.broadcast_to(all_p[:6, :, None], (min(len(all_p), 6), k, n)), axis=1
        )
        relabel = rng.permutation(k)
        c = trajectories(
            engine,
            r[:, :, relabel],
            y[:, relabel],
            np.argsort(relabel)[all_p].astype(np.uint8),
        )
        assert np.array_equal(common, c)
        for orders in (all_p[:6], iid):
            sample = trajectories(engine, r, y, orders)
            for i in range(len(x)):
                assert np.array_equal(sample[:, [i, -1], :], literal(x[i], y, orders))
    print(
        "verified first maxima, tied scores, -infinity, exact curves, common relabeling and independent row orders"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        checked(compile_library(Path(root) / "curves.so"))
