"""Cross-scale projection comparison with no model inference and no learned matches."""

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import wide_source as src
import wide_data as data

SPLITS = 32
METRICS = (
    *data.LABELS,
    "unsigned",
    "tail",
    "raw",
    "random_tail",
    "unsigned_tail",
    "strict_signed",
    "permuted",
)
PARTS = ("all", "tail", "random", "unsigned")


def unit(w):
    n = np.linalg.norm(w)
    return w / n if n > 0 else w * 0


def feature(hist, case="all", keep=None):
    """Use only ordinary token IDs. L2-normalize after centering by log-count bin."""
    a, b = hist
    n = a + b
    use = n > 0
    if case.endswith("tail"):
        use = (n >= 2) & (n <= 128)
    if keep is not None:
        use = use & keep
    w = np.zeros(len(n), float)
    if not use.any():
        return w
    den = n[use].astype(float)
    if case == "raw":
        w[use] = den
    elif case == "strict_signed":
        w[use] = a[use] - b[use]
    else:
        bins = np.floor(np.log2(den)).astype(int)
        val = np.log(den) if case.startswith("unsigned") else (a[use] - b[use]) / den
        mu = np.bincount(bins, weights=val) / np.maximum(1, np.bincount(bins))
        w[use] = val - mu[bins]
        if case == "permuted":
            g = np.random.default_rng(146431)
            ix = np.flatnonzero(use)
            for j in np.unique(bins):
                v = ix[bins == j]
                w[v] = g.permutation(w[v])
    return unit(w)


def which(case):
    if case == "random_tail":
        return "random"
    if case in data.LABELS:
        return case
    return "all"


def dot(a, b):
    return float(unit(a) @ unit(b))


def split_masks(v, count=SPLITS):
    rng = np.random.default_rng(146428)
    return np.vstack([rng.permutation(v) < v // 2 for _ in range(count)])


def column_features(t, masks=None):
    if masks is None:
        return np.stack([feature(t[which(k)], k) for k in METRICS])
    return np.stack(
        [feature(t[which(case)], case, keep) for case in PARTS for m in masks for keep in (m, ~m)]
    )


def stream(pair, n, block=2048):
    if pair[0][0].shape != pair[1][0].shape or n > len(pair[0][0]):
        raise ValueError("Shape")
    for i in range(0, n, block):
        s = slice(i, min(n, i + block))
        u, v = (src.cast(z[s], dtype) for z, dtype in pair)
        d = v - u
        if not np.isfinite(d).all():
            raise ValueError("Non-finite weights")
        yield s, d


def align(pair, features, double):
    """Features [comparisons x methods x tokens]. Return products in hidden space."""
    v = features.shape[-1]
    cols = np.ascontiguousarray(features.reshape(-1, v), dtype=np.float64 if double else np.float32)
    out = np.zeros((len(cols), pair[0][0].shape[1]), float)
    norm = np.zeros(v)
    for s, d in stream(pair, v, 1024 if double else 2048):
        if double:
            d = d.astype(np.float64)
        norm[s] = np.einsum("ij,ij->i", d, d, dtype=np.float64)
        out += cols[:, s] @ d
    return out.reshape(*features.shape[:2], -1), np.sqrt(norm)


def original_scores(pair, feat):
    """Projection norms under SFT and under DPO separately. No label calibration."""
    n = feat.shape[1]
    result = []
    for w, key in pair:
        scale = 0.0
        y = np.zeros((len(feat), w.shape[1]), float)
        for i in range(0, n, 1024):
            j = slice(i, min(n, i + 1024))
            d = src.cast(w[j], key).astype(np.float64)
            scale += np.einsum("ij,ij->", d, d)
            y += feat[:, j] @ d
        result.append(np.linalg.norm(y, axis=1) / np.sqrt(scale) if scale else np.zeros(len(y)))
    return np.stack(result)


def correlations(n, x):
    mask = n > 0
    a = np.log(n[mask].astype(float))
    b = x[mask]
    return dot(a - a.mean(), b - b.mean())


def compare(over, pair, masks, second=True, block=4):
    tags = tuple(over)
    feats = np.stack([column_features(over[k]) for k in tags])
    arr, length = align(pair, feats, True)
    norm = float(np.linalg.norm(length))
    if norm <= 0:
        raise ValueError("Output layer unchanged")
    scores = np.linalg.norm(arr, axis=-1) / norm
    columns = {key: METRICS.index(key) for key in METRICS}
    a, b = (arr[:, columns[k]] for k in ("front", "back"))
    baseline = original_scores(pair, feats[:, 0])
    result = {}
    for i, k in enumerate(tags):
        t = over[k]
        assert np.allclose(feats[i, columns["all"]], -feature(t["all"][::-1]))
        result[k] = dict(zip(METRICS, scores[i].tolist(), strict=True))
        result[k]["sft"] = float(baseline[0, i])
        result[k]["dpo"] = float(baseline[1, i])
        result[k]["diagonal"] = float(np.linalg.norm(feats[i, 0] * length) / norm)
        result[k]["off_diagonal"] = result[k]["all"] ** 2 - result[k]["diagonal"] ** 2
        result[k]["prompt_halves"] = dot(a[i], b[i])
        result[k]["row_exposure"] = correlations(t["all"].sum(0), length)
        result[k]["all_vs_count"] = dot(arr[i, 0], arr[i, columns["raw"]])
    # Compare one pass in double against accumulation of smaller SGEMMs.
    approx, l = align(pair, feats.astype(np.float32), False)
    np.testing.assert_allclose(l, length, rtol=1e-8, atol=1e-12)
    alt = np.linalg.norm(approx, axis=-1) / norm
    delta = float(np.max(np.abs(scores - alt)))
    if not np.allclose(scores, alt, rtol=1e-4, atol=1e-9):
        raise ValueError("Instability at float32")
    if second:
        for start in range(0, len(tags), block):
            keys = tags[start : start + block]
            h = np.empty((len(keys), len(PARTS) * len(masks) * 2, feats.shape[-1]), np.float32)
            for i, k in enumerate(keys):
                h[i] = column_features(over[k], masks)
            x, l = align(pair, h, False)
            y = x.reshape(len(keys), len(PARTS), len(masks), 2, -1)
            inner = np.einsum("...i,...i->...", y[:, :, :, 0, :], y[:, :, :, 1, :])
            scales = np.linalg.norm(y, axis=-1)
            if not (scales > 0).all():
                raise ValueError("Empty token segment")
            sim = inner / scales[:, :, :, 0] / scales[:, :, :, 1]
            for i, k in enumerate(keys):
                for j, case in enumerate(PARTS):
                    result[k]["split_" + case] = float(sim[i, j].mean())
                    result[k]["split_" + case + "_sd"] = float(sim[i, j].std())
                    result[k]["product_" + case] = float(inner[i, j].mean() / (norm * norm))
    return dict(
        output_norm=norm,
        zero_rows=int((length == 0).sum()),
        n=len(length),
        max_rounding=delta,
        by_file=result,
    )


def run(cache, root, tag, spool, local, fetch):
    group = src.space(tag)
    tables = {k: data.totals(cache, root, k, group) for k in src.FILES}
    start = time.monotonic()
    pair = src.matrices(cache, tag, spool, local, fetch)
    elapsed = time.monotonic() - start
    print("Projection bytes verified", tag, round(elapsed, 3), flush=True)
    masks = split_masks(src.TOKENS[group])
    results = compare(tables, pair, masks)
    hs = {r: data.record(spool / f"{tag}_{r}.receipt.json") for r in "sd"}
    out = dict(
        manifest=src.MANIFEST,
        plan=src.PLAN,
        format=data.FORMAT,
        policy=tag,
        headers=hs,
        splits=data.fingerprint(masks),
        panel=results,
        inputs={k: src.digest(root / "stats" / (k + "_" + group + ".json")) for k in src.FILES},
        source=src.digest(Path(__file__)),
    )
    path = root / "policy" / (tag + ".json")
    if path.exists():
        old = data.record(path)
        for key in out:
            if key != "panel":
                assert old[key] == out[key], key
        for t, z in results["by_file"].items():
            for k, v in z.items():
                np.testing.assert_allclose(v, old["panel"]["by_file"][t][k], rtol=1e-5, atol=1e-8)
    else:
        src.write_record(path, out)
    print("Verified", tag, round(time.monotonic() - start, 3), flush=True)
    return out


def summarize(panels):
    from expand import summarize as assignment

    block = {}
    keys = list(panels[src.FILES[0]][src.FILES[0]])
    rng = np.random.default_rng(146430)
    for label, datasets in dict(complete=src.FILES, **src.FAMILIES).items():
        group = block[label] = {}
        for m in keys:
            if m.endswith("_sd"):
                continue
            q = np.asarray([[panels[i][j][m] for j in datasets] for i in datasets])
            if not np.isfinite(q).all():
                raise ValueError(m)
            signflip = m in (*METRICS, "sft", "dpo", "diagonal")
            z = assignment(q, datasets, signflip)
            check = np.log(np.maximum(q, 1.0e-100)) if signflip else q
            ix = rng.permutation(len(q))
            iy = rng.permutation(len(q))
            p = assignment(check[np.ix_(ix, iy)], datasets, False)["sum"]
            original = z["log" if signflip else "sum"]
            assert abs(p["best"] - original["best"]) < 1.0e-9
            if original["unique"]:
                remapped = {
                    datasets[ix[i]]: datasets[iy[datasets.index(p["winner"][key])]]
                    for i, key in enumerate(datasets)
                }
                assert remapped == original["winner"]
            group[m] = z
    extra = {}
    for m in keys:
        if m.endswith("_sd"):
            continue
        scores = {k: panels[src.EXTRA][k][m] for k in src.FILES}
        ranking = sorted(scores, key=scores.get, reverse=True)
        extra[m] = dict(
            scores=scores,
            ranking=ranking,
            instruct=ranking.index("o3ig") + 1,
            think=ranking.index("o3t") + 1,
        )
    return dict(
        roster={k: list(v) for k, v in dict(complete=src.FILES, **src.FAMILIES).items()},
        blocks=block,
        extra=extra,
    )


def combine(root):
    rows = {k: data.record(root / "policy" / (k + ".json")) for k in src.POLICIES}
    for key, row in rows.items():
        assert row["policy"] == key and row["manifest"] == src.MANIFEST and row["plan"] == src.PLAN
        assert row["format"] == data.FORMAT and row["source"] == src.digest(Path(__file__))
        assert row["inputs"] == {
            k: src.digest(root / "stats" / (k + "_" + src.space(key) + ".json")) for k in src.FILES
        }
    report = summarize({k: rec["panel"]["by_file"] for k, rec in rows.items()})
    report.update(
        plan=src.PLAN,
        manifest=src.MANIFEST,
        policies={k: src.digest(root / "policy" / (k + ".json")) for k in rows},
    )
    src.write_record(root / "matrix.json", report)
    for label, tb in report["blocks"].items():
        print(
            label,
            [
                (
                    k,
                    z["row"]["first"],
                    z["column"]["first"],
                    z["log" if k in METRICS else "sum"]["correct"],
                )
                for k, z in tb.items()
                if k in ("all", "tail", "unsigned", "random", "split_all", "unique")
            ],
            flush=True,
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("job", choices=src.POLICIES + ("combine",))
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--local", type=Path)
    p.add_argument("--keep", type=Path)
    a = p.parse_args()
    if a.job == "combine":
        combine(a.root)
    elif a.keep:
        run(a.cache, a.root, a.job, a.keep, a.local, a.fetch)
    else:
        with tempfile.TemporaryDirectory() as d:
            run(a.cache, a.root, a.job, Path(d), a.local, a.fetch)
