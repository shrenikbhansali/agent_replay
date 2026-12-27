"""Compare anonymized source effects on external texts to the frozen H4 ranking."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import ROOT, REPORT
from . import uf_checks as check
from . import uf_bank as b
from . import uf_recover_rank as rank
from . import uf_design as d
from . import uf_score as us
from . import hidden_preference as h

FROZEN = "5dcca47767e257453a55ce0cf7309c1fb9312a51e36a7f2c8162abdc3a6442e6"
PRE = "7fe85b1fbb22f21ebce440daf891742bb2759a5bc59f058efedf8ea542e58d26"
DRAWS = 10000


def joint(ids, values, truth, groups, draws=DRAWS):
    n = len(ids)
    k = len(truth)
    index, inv = np.unique(groups, return_inverse=True)
    m = len(index)
    r = values.shape[0]
    assert values.shape == (r, n) and len(inv) == n
    a, l = ids.T
    gram = np.zeros((m, k, k))
    for x, y, v in [(a, a, 1), (l, l, 1), (a, l, -1), (l, a, -1)]:
        np.add.at(gram, (inv, x, y), v)
    target = np.zeros((m, k, r))
    np.add.at(target, (inv, a), values.T)
    np.add.at(target, (inv, l), -values.T)
    rng = np.random.default_rng(143476)
    sw = rng.multinomial(r, np.full(r, 1 / r), size=draws) / r
    out = []
    for i in range(0, draws, 128):
        w = sw[i : i + 128]
        samples = rng.multinomial(m, np.full(m, 1 / m), size=len(w)).astype(float)
        mat = (samples @ gram.reshape(m, -1)).reshape(-1, k, k) + 1 / k
        y = (samples @ target.reshape(m, -1)).reshape(-1, k, r)
        target0 = np.einsum("ij,ikj->ik", w, y)
        ok = np.linalg.eigvalsh(mat)[:, 0] > 1e-8
        scores = np.linalg.solve(mat[ok], target0[ok, :, None])[:, :, 0]
        assert np.allclose(scores.sum(1), 0, atol=1e-6)
        out.append(scores)
    u = np.concatenate(out)
    hits = rank.concordant(u, truth)
    q = lambda v: np.percentile(v, [2.5, 97.5], axis=0).T.tolist()
    return dict(
        prompts=m,
        draws=draws,
        connected=len(hits),
        ci95=q(hits),
        ci975=np.percentile(hits, [1.25, 98.75]).tolist(),
        ci9875=np.percentile(hits, [0.625, 99.375]).tolist(),
        score=q(u),
        order=q(rank.rank(u)),
    )


def solve(ids, value, truth):
    n = len(truth)
    est = rank.fit(ids, value, n)
    if est is None:
        return dict(connected=False)
    correct = float(rank.concordant(est, truth))
    pairs = n * (n - 1) // 2
    err = np.square(value - rank.laplacian(ids, n) @ est).sum()
    return dict(
        connected=True,
        correct=correct,
        pairs=pairs,
        rate=100 * correct / pairs,
        p=rank.exact(n, int(pairs - correct)) if len(set(est)) == n else None,
        score=est.tolist(),
        order=rank.rank(est).tolist(),
        tau=2 * correct / pairs - 1,
        fraction=float(1 - err / np.square(value).sum()) if np.any(value) else None,
    )


def exposure_slope(sources, training, truth):
    # The fitted difference has the same projection on any source-only score
    # as the original response differences by the least-squares normal equations.
    x = np.array([truth[a] - truth[b] for a, b in sources])
    y = np.array([training[a] - training[b] for a, b in sources])
    return float(x @ y / (x @ x))


def transport(sources, train, truth, slope, truth_delta):
    pred = np.array([train[a] - train[b] for a, b in sources])
    simpler = np.array([truth[a] - truth[b] for a, b in sources]) * slope
    out = {}
    for label, score in [("zero", 0 * pred), ("h4", pred), ("slope", simpler)]:
        error = truth_delta - score
        out[label] = dict(
            mse=float(np.mean(error**2)),
            mae=float(abs(error).mean()),
            sign=rank.agreement(score, truth_delta),
        )
    return out


def analysis(panel, train, slope, reader, t, draws=DRAWS):
    records = panel["rows"]
    sources = [r["models"] for r in records]
    roster = sorted({g for z in sources for g in z}, key=lambda g: hx(["deidentify", g]))
    assert len(roster) == {"arena": 9, "alpaca": 11, "strict": 16}[t]
    exposure = d.origin.exposure()
    truth = np.array([exposure[k] for k in roster])
    side = np.array([1 if hx(["flip", j])[0] in "02468ace" else -1 for j in range(len(records))])
    loc = np.array([[roster.index(x) for x in p] for p in sources])
    ids = np.where(side[:, None] == 1, loc, loc[:, ::-1])
    groups = np.array([r["group"] for r in records])
    docs = panel["ids"]
    length = panel["length"]

    def diff(x):
        return side * (x[..., docs[:, 0]] - x[..., docs[:, 1]])

    vals = panel["values"]
    lp = {k: diff(v) for k, v in vals.items()}
    deltas = lp["released"] - lp["reversed"]
    y = deltas.mean(0)
    main = solve(ids, y, truth)
    assert main["connected"]
    pred = dict() if t == "strict" else transport(sources, train, exposure, slope, y * side)
    stats = joint(ids, deltas, truth, groups, draws)
    low = stats["ci975" if reader == "zs" else "ci9875"][0]
    rec = dict(
        roster=roster,
        n=len(ids),
        exposure=truth.tolist(),
        count=np.bincount(ids.ravel()).tolist(),
        main=main,
        prediction=pred,
        stats=stats,
        per_fit=[solve(ids, x, truth) for x in deltas],
        strong=bool(main["rate"] >= 75 and low > main["pairs"] / 2) if len(deltas) == 3 else None,
    )
    sensitivity = dict(
        sign=solve(ids, np.sign(deltas).mean(0), truth),
        norm=solve(ids, diff((vals["released"] - vals["reversed"]) / length).mean(0), truth),
    )
    for key, v in lp.items():
        sensitivity[key] = solve(ids, v.mean(0) - diff(panel["ref"]), truth)
    if "tie_aware" in lp:
        sensitivity.update(
            released_soft=solve(ids, (lp["released"] - lp["tie_aware"]).mean(0), truth),
            soft_reversed=solve(ids, (lp["tie_aware"] - lp["reversed"]).mean(0), truth),
        )
    if "random" in lp and "tie_aware" in lp:
        sensitivity["random_soft"] = solve(ids, (lp["random"] - lp["tie_aware"]).mean(0), truth)
    anonymous = np.array([not r["mention"] for r in records])
    unclipped = ~panel["clip"][docs].any(1)
    a, b0 = length[docs].T
    similar = 4 * np.maximum(a, b0) <= 5 * np.minimum(a, b0)
    for key, m in dict(
        anonymous=anonymous,
        unclipped=unclipped,
        similar=similar,
        conservative=anonymous & unclipped & similar,
    ).items():
        sensitivity[key] = dict(n=int(m.sum()), **solve(ids[m], y[m], truth))
    rec["sensitivity"] = sensitivity
    print(t, main["correct"], main["pairs"], stats["ci975"], pred, flush=True)
    return rec


def legacy(n, controls):
    certified = {}
    arms = h.ARMS if controls else h.ARMS[:2]
    inputs = {}
    for a, s in [("zs_base", 0), *[(a, s) for a in arms for s in h.SEEDS[:n]]]:
        inputs[a, s], certified[us.e.destination(a, s).name] = us.read(a, s)
    panels = {}
    for t in d.banks.FRAMES:
        ref, length, clip = inputs["zs_base", 0][t]
        records = d.banks.load_frame(t, "pairs")
        vals = {a: np.stack([inputs[a, s][t][0] for s in h.SEEDS[:n]]) for a in arms}
        panels[t] = dict(
            rows=records,
            ids=np.array([v["which"] for v in records]),
            ref=ref,
            length=length,
            clip=clip,
            values=vals,
        )
    return panels, certified


def modern(reader, n, controls, eligible, certify):
    ctx = check.common(reader, certify)
    forward = np.stack([check.paired(ctx, "natural", 0, s) for s in d.SEEDS[:n]])
    vals = dict(released=forward[:, 0], reversed=forward[:, 1])
    if controls:
        vals["tie_aware"] = np.stack([check.arm(ctx, "natural", None, 1, s) for s in d.SEEDS[:n]])
    panels = {}
    for t in ["strict", *d.banks.FRAMES]:
        ids, ref, length, clip = check.frame(ctx, t)
        if t == "strict":
            rows = d.origin.read()[t]
            g = h.load_pairs(t)[2]
            ix = [
                i for i, z in enumerate(rows) if z["unique"] and all(x in eligible for x in z["models"])
            ]
            records = [
                dict(models=rows[i]["models"], group=g[i], mention=rows[i]["mentions"]) for i in ix
            ]
            ids = ids[ix]
        else:
            records = d.banks.load_frame(t, "pairs")
        panels[t] = dict(
            ref=ref,
            length=length,
            clip=clip,
            ids=ids,
            rows=records,
            values={a: v[:, ctx["indices"][t]] for a, v in vals.items()},
        )
    return panels, ctx["receipts"]


def run(reader, n, controls, certify):
    assert sha256_file(ROOT / "prereg/v4_external_rank.md") == PRE
    source = REPORT / "hidden/source_rank.json"
    assert sha256_file(source) == FROZEN
    core = load_json(source)["results"]["core"]
    keep = set(core["roster"])
    sources = [
        z["models"]
        for z in d.origin.read()["strict"]
        if z["unique"] and all(x in keep for x in z["models"])
    ]
    assert len(sources) == core["main"]["n"] == 1683
    results = {}
    if reader == "zs":
        train = dict(zip(core["roster"], core["main"]["score"], strict=True))
        panels, receipts = legacy(n, controls)
    else:
        panels, receipts = modern(reader, n, controls, keep, certify)
        fit = analysis(panels["strict"], None, None, reader, "strict")
        results["strict"] = fit
        train = dict(zip(fit["roster"], fit["main"]["score"], strict=True))
    slope = exposure_slope(sources, train, d.origin.exposure())
    for t in d.banks.FRAMES:
        results[t] = analysis(panels[t], train, slope, reader, t)
    output = dict(
        reader=reader,
        n=n,
        controls=controls,
        training=FROZEN,
        slope=slope,
        panels=results,
        receipts=receipts,
        protocol=PRE,
        source_digest=sha256_file(__file__),
        recovery=sha256_file(rank.__file__),
        strong=all(results[t]["strong"] for t in d.banks.FRAMES) if n == 3 else None,
    )
    name = f"rank_{n}s" + ("_ctrl" if controls else "")
    save_json(b.PUBLIC / reader / (name + ".json"), output, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=["zs", *d.MODELS])
    p.add_argument("--n", type=int, choices=(1, 3), default=3)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--check", action="store_true")
    q = p.parse_args()
    run(q.reader, q.n, q.controls, q.check)
