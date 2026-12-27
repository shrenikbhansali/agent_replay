"""Independent reference for ten new datasets. NumPy, SciPy and local arrays."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read(path):
    return json.loads(path.read_bytes())


def checksum(f):
    h = sha256()
    with f.open("rb") as src:
        while buf := src.read(1024**2):
            h.update(buf)
    return h.hexdigest()


def map_weights(cache, model, record):
    file = cache / "heads" / (model + ".bf16")
    assert checksum(file) == record["sha256"]
    return np.memmap(file, dtype="<u2", mode="r").reshape(32000, 5120)


def convert(a):
    words = np.zeros((*a.shape, 2), "<u2")
    words[:, :, 1] = a
    return words.view("<f4")[:, :, 0].astype("<f8")


def normalize(a):
    return a / np.linalg.norm(a, axis=0, keepdims=True)


def coordinates(a):
    pos, neg = a[0]
    valid = (pos + neg >= 2) & (pos + neg <= 128) & (np.arange(32000) >= 3)
    ix = np.where(valid)[0]
    n = pos[ix] + neg[ix]
    bins = np.array([int(v).bit_length() for v in n])

    def center(x):
        r = np.array(x, dtype=float)
        for lev in np.unique(bins):
            r[bins == lev] -= np.mean(x[bins == lev], axis=0)
        return r

    z = np.zeros(32000)
    z[ix] = normalize(center((pos[ix] - neg[ix]) / n))

    def signed(x):
        return z[ix] @ normalize(center(x[ix]))

    return z, signed


def optimum(mat, report):
    ix, order = linear_sum_assignment(-mat)
    assert (ix == np.arange(len(mat))).all()
    value = mat[ix, order].sum()

    def alternative(k):
        x = mat.copy()
        x[k, order[k]] = -np.inf
        i, j = linear_sum_assignment(-x)
        assert j[k] != order[k]
        return mat[i, j].sum()

    second = max(alternative(i) for i in ix)
    np.testing.assert_allclose(
        [value, second], [report["best"], report["second"]], rtol=5.0e-6, atol=1.0e-8
    )
    assert int(np.sum(ix == order)) == report["correct"]
    return [int(np.sum(ix == order)), float(value), float(second)]


def solve(cache, first, report):
    a, b = read(first), read(report)
    assert checksum(first) == b["first"]
    initial, held = b["original"], b["new"]
    assert len(held) == 10 and len(initial) == 7 and set(initial).isdisjoint(held)
    labels = initial + held
    models = b["input"]["models"]
    start = map_weights(cache, "base", a["heads"]["base"])
    Q = []
    contrasts = {}
    for k in labels:
        old = k in initial
        path = cache / ("counts" if old else "more") / (k + ".npz")
        with np.load(path, allow_pickle=False) as z:
            hist = z["all" if old else "real"]
        stamp = a["exposure"][k]["arrays"]["all"] if old else models[k]["inputs"]["series"]["real"]
        assert sha256(hist.tobytes()).hexdigest() == stamp
        w, contrasts[k] = coordinates(hist)
        Q.append(w)
    q = np.stack(Q, axis=1)
    mag, dirs = [], {}
    y = {}
    for i, k in enumerate(labels):
        data = map_weights(cache, k, models[k]["head"])
        # Full calculation in FP64 using a separate conversion and contraction.
        d = convert(data) - convert(start)
        m = d.T @ q
        mag.append(np.linalg.norm(m, axis=0) / np.linalg.norm(d))
        if k in initial:
            dirs[k] = normalize(m[:, i])
        else:

            def direction(omit):
                return normalize(sum(x for j, x in dirs.items() if j != omit))

            y[k] = d @ np.stack([direction("hh"), direction(None)], axis=1)
        del d
    mag = np.asarray(mag)
    checks = {}
    anchor = b["results"]["change_tail"]
    for k, z in (("mixed", mag), ("new", mag[len(initial) :, len(initial) :])):
        ref = anchor[k]
        np.testing.assert_allclose(z, ref["scores"], rtol=2.0e-5, atol=5.0e-9)
        checks[k] = dict(raw=optimum(z, ref["sum"]), log=optimum(np.log(z), ref["log"]))
    for k in ("common", "selective"):
        scores = np.zeros((len(held), len(held)))
        for i, t in enumerate(held):
            j = int(k == "selective" and t != "hh_rlhf_60k")
            scores[i] = [contrasts[u](y[t][:, j]) for u in held]
        ref = b["signed"][k]
        np.testing.assert_allclose(scores, ref["scores"], rtol=2.0e-5, atol=1.0e-7)
        checks[k] = dict(
            raw=optimum(scores, ref["sum"]),
            row=int((scores.argmax(1) == np.arange(10)).sum()),
            col=int((scores.argmax(0) == np.arange(10)).sum()),
            residual=float(np.max(np.abs(scores - ref["scores"]))),
        )
    return dict(
        first=checksum(first), main=checksum(report), source=checksum(Path(__file__)), checks=checks
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("reports", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = solve(args.cache, args.reports / "head_readout.json", args.reports / "second.json")
    print(result)
    if args.output:
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
