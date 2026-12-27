"""Can a learned direction in output weights distinguish public choices?"""

import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import time

import numpy as np

import exposure
import heads

METHODS = ("tail", "all", "once", "fork")
BANKS = tuple(k for k in heads.models() if k != "base")
SPECIAL = ("inverted", "dominated", "tie", "other")


def unit(a):
    n = float(np.linalg.norm(a))
    return a / n if n else np.zeros_like(a)


def center(x, bin_id):
    num = np.bincount(bin_id, weights=x)
    den = np.maximum(1, np.bincount(bin_id))
    return x - (num / den)[bin_id]


def predictor(hist, mode):
    if mode not in METHODS:
        raise ValueError(mode)
    a, b = hist[int(mode == "fork")]
    n = a + b
    use = (np.arange(len(n)) >= 3) & (n > 0)
    if mode in ("tail", "fork"):
        use &= (n >= 2) & (n <= 128)
    if mode == "once":
        use &= n == 1
    if not use.any():
        raise ValueError("Empty predictor")
    bins = np.floor(np.log2(n[use])).astype("i")
    w = unit(center((a[use] - b[use]) / n[use], bins))
    full = np.zeros(len(n), float)
    full[use] = w
    return dict(
        w=full,
        bins=bins,
        idx=np.flatnonzero(use),
        summary=dict(
            supported=int(use.sum()),
            variable=int(np.count_nonzero(w)),
            preferred=int(a.sum()),
            rejected=int(b.sum()),
            by_bin={str(k): int(n) for k, n in enumerate(np.bincount(bins)) if n},
        ),
    )


def signed(p, y):
    ix = p["idx"]
    z = center(y[ix].astype(float), p["bins"])
    if np.linalg.norm(z) == 0 or not p["summary"]["variable"]:
        return None
    return float(p["w"][ix] @ unit(z))


def deviations(p, y, seed=273017, count=999):
    ix = p["idx"]
    b = p["bins"]
    w = p["w"][ix]
    z = unit(center(y[ix].astype(float), b))
    rng = np.random.default_rng(seed)
    offsets = np.zeros(count)
    for k in np.unique(b):
        i = np.where(b == k)[0]
        for start in range(0, count, 64):
            s = slice(start, min(start + 64, count))
            u = rng.permuted(np.broadcast_to(w[i], (s.stop - s.start, len(i))), axis=1)
            offsets[s] += u @ z[i]
    obs = w @ z
    return dict(
        observed=float(obs),
        seed=seed,
        n=count,
        mean=float(offsets.mean()),
        sd=float(offsets.std()),
        max=float(offsets.max()),
        min=float(offsets.min()),
        more_abs=int((np.abs(offsets) >= abs(obs)).sum()),
    )


def pairing(scores, names):
    if scores.shape != (len(names), len(names)) or not np.isfinite(scores).all():
        raise ValueError("Non-square pairing")
    z = {}
    for i, k in enumerate(names):
        z[k] = dict(
            column=1 + int((scores[:, i] > scores[i, i]).sum()),
            row=1 + int((scores[i] > scores[i, i]).sum()),
            row_ties=int((scores[i] == scores[i, i]).sum()) - 1,
            column_ties=int((scores[:, i] == scores[i, i]).sum()) - 1,
        )
    out = dict(ranks=z)
    n = len(names)
    all_choices = np.array(list(permutations(range(n))))
    for name, m in (("sum", scores), ("log", np.log(np.maximum(1e-100, scores)))):
        sums = m[np.arange(n)[None, :], all_choices].sum(1)
        winner = all_choices[sums.argmax()]
        out[name] = dict(
            n=len(sums),
            designated=float(sums[0]),
            best=float(sums.max()),
            best_data_for_model={u: names[j] for u, j in zip(names, winner, strict=True)},
            at_least=int((sums >= sums[0] - 1e-11).sum()),
            log_floor_count=int((scores < 1e-100).sum()) if name == "log" else 0,
        )
    return out


def bf16(a):
    return (a.astype("<u4") << 16).view("<f4")


def chunks(cache, model, batch=512):
    base, aug = (
        np.memmap(heads.location(cache, k)[0], mode="r", dtype="<u2", shape=(heads.N, heads.D))
        for k in ("base", model)
    )
    for i in range(0, heads.N, batch):
        s = slice(i, min(heads.N, i + batch))
        a, b = bf16(base[s]), bf16(aug[s])
        delta = b - a
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite matrix")
        yield s, delta


def contrasts(cache, k, w):
    sectors = {}
    norm = 0.0
    changed = 0
    changed_rows = 0
    peak = 0.0
    counts = Counter()
    for s, d in chunks(cache, k):
        diff = np.count_nonzero(d, axis=1)
        changed_rows += np.count_nonzero(diff)
        changed += int(diff.sum())
        peak = max(peak, float(np.max(np.abs(d))))
        norm += float(np.sum(d * d, dtype=np.float64))
        counts.update(
            {
                str(k): int(n)
                for k, n in enumerate(np.bincount(np.floor(np.log2(np.maximum(1, diff))).astype(int)))
                if n
            }
        )
        for transform, matrix in (("change", d), ("sign", np.sign(d))):
            a = w[:, s] @ matrix
            if transform not in sectors:
                sectors[transform] = np.zeros_like(a, dtype=np.float64)
            sectors[transform] += a
    norm = norm**0.5
    diag = dict(
        total=heads.N * heads.D,
        nonzero=changed,
        rows=int(changed_rows),
        l2=norm,
        abs_max=peak,
        row_magnitude_bins=dict(counts),
    )
    return sectors, dict(change=norm, sign=changed**0.5), diag


def project(cache, k, vectors):
    # Each column corresponds to one held calibration direction or exclusion.
    y = {t: np.empty((heads.N, v.shape[1]), dtype=np.float32) for t, v in vectors.items()}
    for s, d in chunks(cache, k):
        y["change"][s] = d @ vectors["change"]
        y["sign"][s] = np.sign(d) @ vectors["sign"]
    return y


def directions(matrix, k):
    col = {m: i for i, m in enumerate(BANKS)}
    output, keys = [], []
    for mode in METHODS:

        def record(skip, tag):
            ix = [(m, (mode, m)) for m in BANKS if m not in skip]
            z = np.stack([unit(matrix[name][col[m]]) for m, name in ix]).mean(axis=0)
            keys.append((mode, tag))
            output.append(unit(z))

        for target in BANKS:
            record({k, target}, target)
        if k == "help":
            for m in BANKS:
                if m != k:
                    record({k, m}, "drop_" + m)
    return keys, np.ascontiguousarray(np.stack(output).T, dtype=np.float32)


def compute(cache):
    t = time.monotonic()
    input_files = {k: heads.weights(cache, k, False) for k in ("base", *BANKS)}
    labels = {k: exposure.read(cache, k) for k in BANKS}
    print("inputs", round(time.monotonic() - t, 1), flush=True)
    P = {(mode, k): predictor(labels[k][0]["all"], mode) for mode in METHODS for k in BANKS}
    F = {(mode, s): predictor(labels["help"][0][s], mode) for mode in METHODS for s in SPECIAL}
    w = np.ascontiguousarray(np.stack([p["w"] for p in P.values()]), dtype=np.float32)
    stats = {}
    vals = {}
    norms = {}
    for m in BANKS:
        vals[m], norms[m], stats[m] = contrasts(cache, m, w)
        print("contrast", m, stats[m]["nonzero"], round(time.monotonic() - t, 1), flush=True)
    panels = {}
    predictors = {}
    model_order = list(BANKS)
    for tr in ("change", "sign"):
        vectors = np.stack([vals[m][tr] for m in BANKS], axis=0)
        predictors[tr] = {key: vectors[:, j, :] for j, key in enumerate(P)}
        for mode in METHODS:
            mat = np.asarray(
                [
                    [
                        float(np.linalg.norm(predictors[tr][mode, k][i])) / (norms[m][tr] or 1)
                        for k in BANKS
                    ]
                    for i, m in enumerate(BANKS)
                ]
            )
            panels[tr + "_" + mode] = dict(
                unsigned=mat.tolist(),
                assignment=pairing(mat, BANKS),
                correlations={},
                subgroups={},
                help_drops={},
            )
    for m in BANKS:
        projections = {tr: directions(spec, m) for tr, spec in predictors.items()}
        y = project(cache, m, {tr: vec for tr, (_, vec) in projections.items()})
        for tr, (keys, _) in projections.items():
            for mode in METHODS:
                row = panels[tr + "_" + mode]
                row["correlations"][m] = {
                    k: signed(P[mode, k], y[tr][:, keys.index((mode, k))]) for k in BANKS
                }
                h = y[tr][:, keys.index((mode, "help"))]
                row["subgroups"][m] = {k: signed(F[mode, k], h) for k in SPECIAL}
                if m == "help":
                    row["help_drops"] = {
                        k: signed(P[mode, "help"], y[tr][:, keys.index((mode, "drop_" + k))])
                        for k in BANKS
                        if k != "help"
                    }
                    row["help_shuffled"] = deviations(P[mode, "help"], h)
        print("project", m, round(time.monotonic() - t, 1), flush=True)
    return dict(
        heads=input_files,
        exposure={k: v[1] for k, v in labels.items()},
        weights=stats,
        panels=panels,
        models=model_order,
        support={mode: {k: P[mode, k]["summary"] for k in BANKS} for mode in METHODS},
        groups={mode: {k: F[mode, k]["summary"] for k in SPECIAL} for mode in METHODS},
        sources={
            k: heads.digest(Path(__file__).with_name(k + ".py"))
            for k in ("heads", "exposure", "readout")
        },
    )


def verify(a, b, path="/"):
    if type(a) is not type(b):
        raise ValueError(path)
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(path)
        for k, v in a.items():
            verify(v, b[k], path + "/" + k)
    elif isinstance(a, list):
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            verify(u, v, path + "/" + str(i))
    elif isinstance(a, float):
        if not np.isclose(a, b, rtol=2e-5, atol=2e-6):
            raise ValueError((path, a, b))
    elif a != b:
        raise ValueError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--check", action="store_true")
    arg = p.parse_args()
    report = compute(arg.cache)
    raw = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if arg.check or arg.output.exists():
        verify(json.loads(raw), json.loads(arg.output.read_text()))
        print("verified", arg.output)
    else:
        with arg.output.open("x") as stream:
            stream.write(raw)
    print("HelpSteer", report["panels"]["change_tail"]["correlations"]["help"])


if __name__ == "__main__":
    main()
