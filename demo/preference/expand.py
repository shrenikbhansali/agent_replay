"""Frozen out-of-sample assignment test on public DPO checkpoints."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np

import extend_data as ext
import heads
import exposure
import readout as ro

OLD = ro.BANKS
EXTRA = tuple(ext.manifest())
NAMES = OLD + EXTRA
PROTOCOL = "e13b6e79e0c966b35525d25689bbc15bf2db03171622360c98103ee3a240e9e5"


def optimal(scores):
    """Maximize an assignment by shortest augmenting paths; square, finite arrays."""
    n = len(scores)
    assert scores.shape == (n, n) and np.isfinite(scores).all()
    cost = (-scores).tolist()
    u, v = [0.0] * (n + 1), [0.0] * (n + 1)
    match = [0] * (n + 1)
    for i in range(1, n + 1):
        match[0] = i
        j = 0
        dist = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        prev = [0] * (n + 1)
        while match[j]:
            used[j] = True
            row = match[j]
            best = float("inf")
            for k in range(1, n + 1):
                if used[k]:
                    continue
                cur = cost[row - 1][k - 1] - u[row] - v[k]
                if cur < dist[k]:
                    prev[k], dist[k] = j, cur
                if dist[k] < best:
                    best, next_j = dist[k], k
            for k in range(n + 1):
                if used[k]:
                    u[match[k]] += best
                    v[k] -= best
                else:
                    dist[k] -= best
            j = next_j
        while j:
            k = prev[j]
            match[j] = match[k]
            j = k
    perm = np.argsort(match[1:])
    np.testing.assert_array_equal(np.sort(match[1:]), np.arange(1, n + 1))
    val = float(scores[np.arange(n), perm].sum())
    assert np.isclose(val, v[0], rtol=0, atol=1.0e-7)
    return val, perm


def select(scores, names):
    val, order = optimal(scores)
    n = len(scores)
    assert n == len(names) and n > 1
    # Any different permutation avoids at least one of the selected edges.
    second = []
    for i, j in enumerate(order):
        w = scores.copy()
        w[i, j] = scores.min() - n * (1 + np.ptp(scores))
        s, ix = optimal(w)
        assert ix[i] != j
        second.append((s, i, ix))
    v, _, alt = max(second, key=lambda r: r[:2])
    assert v < val + 1e-10

    def labels(x):
        return {u: names[j] for u, j in zip(names, x, strict=True)}

    return dict(
        best=val,
        second=v,
        margin=val - v,
        designated=float(np.trace(scores)),
        correct=int(np.sum(order == np.arange(n))),
        winner=labels(order),
        runner_up=labels(alt),
        unique=bool(val - v > 1e-11),
    )


def summarize(s, names, logs=True):
    s = np.asarray(s, float)

    def ranks(rows):
        status = {}
        for i, r in enumerate(rows):
            status[names[i]] = dict(
                rank=int(1 + np.sum(r > r[i] + 1e-11)),
                other_ties=int(np.sum(np.abs(r - r[i]) <= 1.0e-11) - 1),
                gap=float(r[i] - np.delete(r, i).max()),
                top=names[r.argmax()],
            )
        return dict(ranks=status, first=sum(x["gap"] > 1.0e-11 for x in status.values()))

    z = dict(scores=s.tolist(), sum=select(s, names), row=ranks(s), column=ranks(s.T))
    if logs:
        z["log"] = select(np.log(np.maximum(s, 1.0e-100)), names)
    return z


def inputs(cache, parent):
    if parent["models"] != list(OLD):
        raise ValueError("Other original files")
    base = heads.weights(cache, "base", False)
    assert parent["heads"]["base"] == base
    meta = {}
    hists = {}
    null = {}
    codes = {}
    for k in NAMES:
        if k in OLD:
            card = heads.weights(cache, k, False)
            h, exp = exposure.read(cache, k)
            assert card == parent["heads"][k] and exp == parent["exposure"][k]
            hists[k] = h["all"]
            meta[k] = dict(head=card)
        if k in EXTRA or k == "hh":
            d, m = ext.read(cache, k)
            if k in EXTRA:
                meta[k] = dict(head=ext.projection(cache, k))
                hists[k] = d["real"]
            else:
                np.testing.assert_equal(hists[k], d["real"])
            # npz container timestamps can vary across reconstructions.
            meta[k]["inputs"] = {name: x for name, x in m.items() if name != "data"}
            null[k] = d["null"]
            if k in (*ext.PARENT, *ext.PARENT.values()):
                codes[k] = Counter(bytes(x) for x in d["codes"])
    subsets = {}
    for partial, full in ext.PARENT.items():
        not_found = sum((codes[partial] - codes[full]).values())
        subsets[partial] = dict(
            complete=full,
            all=sum(codes[full].values()),
            size=sum(codes[partial].values()),
            absent=not_found,
        )
        if not_found == 0:
            comp = hists[full] - hists[partial]
            assert np.all(comp >= 0)
            hists[partial + "_rest"] = comp
    return hists, null, dict(models=meta, base=base, subsets=subsets)


def feature(a, mode):
    if mode == "unsigned":
        z = np.log1p(a[0].sum(0)[3:])
        return np.r_[np.zeros(3), ro.unit(z - z.mean())]
    return ro.predictor(a, mode)["w"]


def run(cache, path):
    start = time.monotonic()
    parent = json.loads(path.read_bytes())
    hist, null, cards = inputs(cache, parent)
    vectors = {
        (mode, k): feature(h, mode) for k, h in hist.items() for mode in (*ro.METHODS, "unsigned")
    }
    vectors.update({("permuted", k): feature(null[k], "tail") for k in EXTRA})
    ok = {
        mode: {k: int(np.count_nonzero(x)) for (m, k), x in vectors.items() if m == mode}
        for mode in [*ro.METHODS, "unsigned", "permuted"]
    }
    w = np.ascontiguousarray(np.stack(list(vectors.values())), np.float32)
    pos = {k: i for i, k in enumerate(vectors)}
    products = {}
    norms = {}
    for k in NAMES:
        products[k], norms[k], _ = ro.contrasts(cache, k, w)
        print(k, "projection", round(time.monotonic() - start, 1), flush=True)

    def magnitude(names, cols, variant, method):
        return np.asarray(
            [
                [
                    np.linalg.norm(products[k][variant][pos[method, b]]) / (norms[k][variant] or 1)
                    for b in cols
                ]
                for k in names
            ]
        )

    results = {}
    for transform in ("change", "sign"):
        for mode in (*ro.METHODS, "unsigned", "permuted"):
            key = transform + "_" + mode
            m = magnitude(EXTRA, EXTRA, transform, mode)
            rec = dict(new=summarize(m, EXTRA))
            if mode != "permuted":
                mixed = magnitude(NAMES, NAMES, transform, mode)
                rec["mixed"] = summarize(mixed, NAMES)
                if mode in ro.METHODS:
                    ref = np.array(parent["panels"][key]["unsigned"])
                    np.testing.assert_allclose(
                        mixed[: len(OLD), : len(OLD)], ref, rtol=2.0e-5, atol=1.0e-9
                    )
            results[key] = rec
            z = rec["new"]
            print(
                key,
                z["sum"]["correct"],
                z["log"]["correct"],
                z["column"]["first"],
                z["row"]["first"],
                "mixed",
                rec.get("mixed", {}).get("sum", {}).get("correct"),
                flush=True,
            )
    dirs = {k: ro.unit(products[k]["change"][pos["tail", k]]) for k in OLD}
    main = ro.unit(np.sum(list(dirs.values()), axis=0))
    reduced = ro.unit(np.sum([x for k, x in dirs.items() if k != "hh"], axis=0))
    columns = np.stack([main, reduced], axis=1).astype(np.float32)
    cal = {}
    for k in EXTRA:
        y = np.zeros((heads.N, 2), np.float32)
        for i, d in ro.chunks(cache, k):
            y[i] = d @ columns
        cal[k] = y
    scores = {}
    for name, exclude in (("common", True), ("selective", False)):
        matrix = []
        for k in EXTRA:
            j = int(exclude or k == "hh_rlhf_60k")
            matrix.append([ro.signed(ro.predictor(hist[t], "tail"), cal[k][:, j]) for t in EXTRA])
        scores[name] = summarize(np.array(matrix), EXTRA, logs=False)
        print(name, scores[name]["sum"]["correct"], np.round(np.diag(matrix), 3), flush=True)
    for partial, z in cards["subsets"].items():
        if z["absent"]:
            continue
        full = z["complete"]
        cols = [partial, partial + "_rest"]
        z["overlap"] = magnitude([partial, full], cols, "change", "tail").tolist()
        z["shared_and_rest"] = [ro.predictor(hist[k], "tail")["summary"] for k in cols]
    return dict(
        protocol=PROTOCOL,
        first=heads.digest(path),
        manifest=ext.PINS,
        original=OLD,
        new=EXTRA,
        source=heads.digest(Path(__file__)),
        input=cards,
        nonzero=ok,
        results=results,
        signed=scores,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cache", type=Path)
    a.add_argument("first", type=Path)
    a.add_argument("report", type=Path)
    a.add_argument("--check", action="store_true")
    cfg = a.parse_args()
    raw = (
        json.dumps(run(cfg.cache, cfg.first), allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    )
    if cfg.check:
        ro.verify(json.loads(raw), json.loads(cfg.report.read_bytes()))
    else:
        with cfg.report.open("x") as f:
            f.write(raw)
