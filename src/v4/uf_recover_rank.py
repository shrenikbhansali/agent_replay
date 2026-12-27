"""Fit and evaluate an ordering of opaque generator IDs from two trained policies."""

from collections import Counter
from itertools import combinations
from math import factorial
import numpy as np
from tiebench import sha256_file, save_json, model_path, hx
from . import REPORT, ROOT
from . import hidden_preference as h
from . import uf_join as origin
from . import reference_curve as rc

PLAN = "8386dfef0ad2e04c7a6cbc21f2319d140efd094c724b2bee17eba3da043ad426"
DRAWS = 10000


def laplacian(ids, n):
    a, b = ids.T
    assert ids.shape == (len(a), 2) and (a != b).all()
    return np.eye(n)[a] - np.eye(n)[b]


def fit(ids, value, n):
    """Only opaque integer endpoints and a signed outcome enter this regression."""
    x = laplacian(ids, n)
    if np.linalg.matrix_rank(x) < n - 1:
        return None
    y = np.linalg.lstsq(x, value, rcond=None)[0]
    return y - y.mean()


def rank(v):
    """One-based descending midranks. Tied scores are possible under sign summaries."""
    a = np.asarray(v)
    x = a[..., None, :] - a[..., :, None]
    return 0.5 + ((x > 0) + 0.5 * (x == 0)).sum(-1)


def exact(n, k):
    """Probability of at most k inversions for one uniformly permuted ranking."""
    counts = [1]
    for m in range(2, n + 1):
        tmp = [0] * (len(counts) + m - 1)
        for i, x in enumerate(counts):
            for j in range(m):
                tmp[i + j] += x
        counts = tmp
    assert sum(counts) == factorial(n)
    return sum(counts[: k + 1]) / factorial(n)


def concordant(x, truth):
    a, b = np.triu_indices(len(truth), 1)
    assert len(set(truth)) == len(truth)
    return (0.5 + 0.5 * np.sign(x[..., a] - x[..., b]) * np.sign(truth[a] - truth[b])).sum(-1)


def agreement(pred, actual):
    return float((0.5 + 0.5 * np.sign(pred) * np.sign(actual)).mean() * 100)


def describe(ids, vals, truth, raw):
    k = len(truth)
    u = fit(ids, vals, k)
    if u is None:
        return dict(connected=False, n=len(vals))
    q = laplacian(ids, k) @ u
    good = float(concordant(u, truth))
    total = k * (k - 1) // 2
    return dict(
        connected=True,
        n=len(vals),
        score=u.tolist(),
        order=rank(u).tolist(),
        correct=good,
        pairs=total,
        tau=2 * good / total - 1,
        p=exact(k, int(total - good)) if len(set(u)) == k else None,
        raw=agreement(q, raw),
        observed=agreement(q, vals),
        fraction=float(1 - np.sum((vals - q) ** 2) / np.sum(vals**2)) if np.sum(vals**2) > 0 else None,
    )


def holdout(ids, value, n):
    """Leave out both orientations of every direct edge from the audit."""
    u, v = ids.T
    direct = []
    estimate = np.full(len(ids), np.nan)
    for a, b in combinations(range(n), 2):
        mask = ((u == a) & (v == b)) | ((v == a) & (u == b))
        fit0 = fit(ids[~mask], value[~mask], n)
        if fit0 is None:
            direct.append((a, b, None))
            continue
        change = fit0[a] - fit0[b]
        estimate[mask] = change * np.where(u[mask] == a, 1, -1)
        direct.append((a, b, float(change)))
    return direct, estimate


def score_edges(ids, value, truth, raw):
    direct, fitted = holdout(ids, value, len(truth))
    usable = np.isfinite(fitted)
    out = [0.5 + 0.5 * np.sign(x) * np.sign(truth[a] - truth[b]) for a, b, x in direct if x is not None]
    y, z = value[usable], fitted[usable]
    err = float(np.mean((y - z) ** 2))
    base = float(np.mean(y * y))
    return dict(
        direct=direct,
        concordant=float(sum(out)),
        pairs=len(out),
        n=len(z),
        raw=agreement(z, raw[usable]),
        movement=agreement(z, y),
        mse=err,
        zero=base,
        fraction=1 - err / base,
    )


def bootstrap(ids, values, truth, draws=DRAWS):
    """The 16-source graph is connected in almost all, but not assumed all, draws."""
    rng = np.random.default_rng(143399)
    n = len(ids)
    k = len(truth)
    x = laplacian(ids, k)
    sw = rng.multinomial(3, [1 / 3] * 3, size=draws) / 3
    out = []
    seen = 0
    for i in range(0, draws, 96):
        s = sw[i : i + 96]
        weights = rng.multinomial(n, np.full(n, 1 / n), size=len(s)).astype(float)
        rhs = (weights * (s @ values)) @ x
        lhs = x.T @ (weights[:, :, None] * x[None, :, :])
        m = lhs + 1 / k
        ok = np.linalg.eigvalsh(m)[:, 0] > 1e-8
        y = np.linalg.solve(m[ok], rhs[ok, :, None])[:, :, 0]
        assert np.allclose(y.sum(1), 0, atol=1e-7)
        out.append(y)
        seen += len(s)
    q = np.concatenate(out)
    hits = concordant(q, truth)
    tau = 2 * hits / (k * (k - 1) / 2) - 1
    percent = lambda a: np.percentile(a, [2.5, 97.5], axis=0).T.tolist()
    return dict(
        draws=seen,
        connected=len(q),
        correct=percent(hits),
        tau=percent(tau),
        score=percent(q),
        order=percent(rank(q)),
    )


def collect(t, lookup, history, roster):
    group, filters, length, earlier, exposure, data = rc.read(t, lookup, history)
    index = np.flatnonzero([v["unique"] for v in lookup]) if t == "strict" else np.arange(len(lookup))
    take = np.array(
        [lookup[k]["unique"] and all(g in roster for g in lookup[k]["models"]) for k in index]
    )
    sources = [lookup[k]["models"] for k in index[take]]
    # Hide which answer has the higher score, and check orientation invariance again in fitting.
    side = np.array([1 if hx(["hide", str(x)])[0] in "02468ace" else -1 for x in group[take]])
    labels = np.array([[roster.index(g) for g in z] for z in sources])
    ids = np.where(side[:, None] == 1, labels, labels[:, ::-1])
    assert len(set(group[take])) == len(ids)
    margin = (
        lambda z, norm: (
            z[:, 0] / length[:, 0] - z[:, 1] / length[:, 1] if norm else z[:, 0] - z[:, 1]
        )[take]
        * side
        / h.SCALE
    )
    arms = lambda tag, norm: np.stack([margin(data[tag, s], norm) for s in h.SEEDS])
    main = {tag: arms(tag, False) for tag in h.ARMS}
    delta = main["released"] - main["reversed"]
    normalized = arms("released", True) - arms("reversed", True)
    base = margin(data["zs_base", 0], False)
    masks = {name: filters[name][take] for name in ("all", "unclipped", "conservative")}
    masks["clean"] = masks["unclipped"] & np.array([not lookup[k]["mentions"] for k in index[take]])
    return dict(
        ids=ids,
        raw=earlier[take] * side,
        arms=main,
        delta=delta,
        norm=normalized,
        base=base,
        zd=margin(data["zd_released", 0], False),
        gold=side,
        loglen=side * (np.log(length[take, 0]) - np.log(length[take, 1])),
        masks=masks,
    )


def evaluate(tag, data, roster, exposure):
    ids, raw = data["ids"], data["raw"]
    y = data["delta"]
    truth = np.array([exposure[g] for g in roster])
    n = len(roster)
    v = y.mean(0)
    result = describe(ids, v, truth, raw)
    assert result["connected"]
    u = np.array(result["score"])
    np.testing.assert_allclose(u, fit(ids[:, ::-1], -v, n), atol=1e-9)
    lexical = -np.array([sorted(roster).index(g) for g in roster])
    controls = {}
    for name, vals in [
        ("sign", np.sign(y).mean(0)),
        ("norm", data["norm"].mean(0)),
        ("labels", data["gold"]),
        ("log_length", data["loglen"]),
        ("official", data["zd"] - data["base"]),
    ]:
        controls[name] = describe(ids, vals, truth, raw)
    for key, arr in data["arms"].items():
        controls[key] = describe(ids, arr.mean(0) - data["base"], truth, raw)
        for i, j in combinations(range(3), 2):
            controls[f"{key}_{i}_{j}"] = describe(ids, arr[i] - arr[j], truth, raw)
    for first, second in [
        ("released", "tie_aware"),
        ("tie_aware", "reversed"),
        ("random", "tie_aware"),
    ]:
        arr = (data["arms"][first] - data["arms"][second]).mean(0)
        controls[first + "_minus_" + second] = describe(ids, arr, truth, raw)
    for j in range(3):
        controls[f"seed{j}"] = describe(ids, y[j], truth, raw)
    for label, m in data["masks"].items():
        controls[label] = describe(ids[m], v[m], truth, raw[m])
    rec = dict(
        roster=roster,
        count=np.bincount(ids.ravel(), minlength=n).tolist(),
        main=result,
        exposure=truth.tolist(),
        alpha=float(concordant(u, lexical)),
        comparisons=controls,
    )
    if tag == "core":
        rec["held_pairs"] = score_edges(ids, v, truth, raw)
        rec["ci95"] = bootstrap(ids, y, truth)
    return rec


def run():
    assert sha256_file(ROOT / "prereg/v4_source_recovery.md") == PLAN
    for asset in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        zs = model_path("zs") / asset
        zd = model_path("zd") / asset
        assert zs.exists() == zd.exists()
        if zs.exists():
            assert sha256_file(zs) == sha256_file(zd)
    _, history, _ = h.archive()
    bank = origin.read()
    exposure = origin.exposure()
    count = Counter(g for z in bank["strict"] if z["unique"] for g in z["models"])
    all_sources = sorted(exposure, key=lambda label: hx(["opaque", label]))
    core = [x for x in all_sources if count[x] >= 30]
    assert len(core) == 16 and len(all_sources) == 17
    results = {}
    for tag, t, names in [
        ("core", "strict", core),
        ("all", "strict", all_sources),
        ("tied", "ties", core),
    ]:
        vals = collect(t, bank[t], history, names)
        results[tag] = evaluate(tag, vals, names, exposure)
        print(
            tag,
            {k: v for k, v in results[tag]["main"].items() if k not in ("score", "order")},
            flush=True,
        )
    save_json(
        REPORT / "hidden/source_rank.json",
        dict(
            protocol=PLAN,
            inputs=sha256_file(origin.CARD),
            source=h.E15,
            analysis=sha256_file(__file__),
            results=results,
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    run()
