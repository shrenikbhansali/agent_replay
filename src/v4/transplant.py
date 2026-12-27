"""Compare different readers on pairs of opposite switches between the same sources."""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import counterfactual_score as cf, response_variation as variation

PLAN = "1a4de2b1f7896d7ce9e6e2e9234b99022f0280397d7241cb3aa10903823c3cb3"
METHODS = ("donor", "random", "length", "log_length", "lexical")
CONTROLS = METHODS[1:] + ("short", "log_short")
DRAWS = 10_000


def categories(a):
    labels, i = np.unique(a, return_inverse=True, axis=0)
    return i.reshape(-1), len(labels)


def ordered(w, cols, mov):
    """Ranks relative to switches in the opposite direction, within the same stratum."""
    p, q = np.flatnonzero(mov == 1), np.flatnonzero(mov == -1)
    lower, upper = (
        np.searchsorted(np.sort(w[q]), w[p]),
        np.searchsorted(np.sort(w[q]), w[p], side="right"),
    )
    starts = []
    template = np.empty(len(w), dtype=[("group", "i8"), ("signal", "f8")])
    template["group"] = w
    for col in cols.T:
        template["signal"] = col
        b = q[np.lexsort((col[q], w[q]))]
        left = np.searchsorted(template[b], template[p])
        right = np.searchsorted(template[b], template[p], side="right")
        assert ((lower <= left) & (left <= right) & (right <= upper)).all()
        starts.append((b, left, right))
    return p, q[np.argsort(w[q])], lower, upper, starts


def counts(precomp, weights, by_item=False):
    p, q, lo, hi, starts = precomp
    left, right = weights[:, p], weights[:, q]
    prefix = np.zeros((len(weights), len(q) + 1))
    prefix[:, 1:] = np.cumsum(right, axis=1)
    base = prefix[:, lo]
    totals = left * (prefix[:, hi] - base)
    out = [totals if by_item else np.sum(totals, axis=1)]
    for indices, a, b in starts:
        prefix[:, 1:] = np.cumsum(weights[:, indices], axis=1)
        hits = left * ((prefix[:, a] + prefix[:, b]) / 2 - base)
        out.append(hits if by_item else np.sum(hits, axis=1))
    return np.stack(out, axis=-1)


def prepare(pair, group, cols, mov):
    """Exclude self-matches even in a cluster draw with repeated copies of a prompt."""
    assert np.isin(mov, [-1, 0, 1]).all() and np.isfinite(cols).all()
    assert len(group) == len(cols) == len(mov) == len(pair)
    sub, _ = categories(np.column_stack([pair, group]))
    idx = np.flatnonzero(mov)
    same = np.intersect1d(sub[mov > 0], sub[mov < 0])
    if len(same):
        own = ordered(sub[idx], cols[idx], mov[idx])
    else:
        own = None
    return group[idx], ordered(pair[idx], cols[idx], mov[idx]), own


def raw(setup, clusters, by_item=False):
    group, strata, own = setup
    w = clusters[:, group]
    result = counts(strata, w, by_item)
    if own is not None:
        result -= counts(own, w, by_item)
    n = result[..., 0]
    assert np.min(n, initial=0) >= 0
    assert np.all(result[..., 1:] <= n[..., None]) and np.all(result[..., 1:] >= 0)
    return result


def enrich(x):
    n, a = x[..., :1], x[..., 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * np.concatenate([a, n - a[..., 2:4]], axis=-1) / n


def as_dict(labels, values):
    return {
        k: None if not np.isfinite(v) else float(v)
        for k, v in zip(labels, values, strict=True)
    }


def summary(pair, group, signal, movement, setup, g):
    """A matched observation needs one opposite switch with a distinct prompt."""
    mask = movement != 0
    one = np.ones((1, g))
    by = raw(setup, one, True)[0]
    j = pair[movement == 1]
    table = np.zeros((int(pair.max()) + 1, by.shape[-1]))
    np.add.at(table, j, by)
    valid = table[:, 0] > 0
    directed = np.sign(signal[mask]) * movement[mask, None]
    direction = (
        50 + 50 * directed.mean(0)
        if len(directed)
        else np.full(signal.shape[1], np.nan)
    )
    other = raw(prepare(pair, group, -signal, -movement), one, True)[0]
    np.testing.assert_allclose(other.sum(0), by.sum(0), atol=0)
    used = np.zeros(len(group), bool)
    used[movement > 0] = by[:, 0] > 0
    used[movement < 0] = other[:, 0] > 0
    score = enrich(table.sum(0))
    macro = enrich(table[valid]).mean(0) if valid.any() else score
    return dict(
        matches=int(by[:, 0].sum()),
        switches=int(mask.sum()),
        supporting=int(used.sum()),
        prompts=int(len(np.unique(group[used]))),
        pairs=int(valid.sum()),
        concordance=as_dict(("donor", *CONTROLS), score),
        macro=as_dict(("donor", *CONTROLS), macro),
        direction=as_dict(METHODS, direction),
    )


def gap(x):
    baseline = np.full_like(x[..., :1], 50.0)
    best = np.max(x[..., 1:], axis=-1, keepdims=True)
    return x[..., :1] - np.concatenate((baseline, best, x[..., 1:]), axis=-1)


def rank_study(authors, groups, features, target, draws=DRAWS):
    x, y = target["released"], target["reversed"]
    assert x.shape == y.shape and features.shape == (len(groups), len(METHODS))
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.all(authors[:, 0] != authors[:, 1])
    pair, _ = categories(np.sort(authors, axis=1))
    ids, g = categories(groups)
    orient = np.where(authors[:, 0] < authors[:, 1], 1, -1)
    signals = features * orient[:, None]
    shifts = np.where(np.sign(x) * np.sign(y) < 0, np.sign(x), 0) * orient
    saved = [prepare(pair, ids, signals, s) for s in shifts]
    by = [
        summary(pair, ids, signals, s, z, g) for s, z in zip(shifts, saved, strict=True)
    ]
    record = dict(n=len(groups), prompts=g, seeds=by, switch_only=True)
    trials = len(by)
    if any(r["matches"] == 0 for r in by):
        return dict(record, eligible=False)
    means = np.array([[z["concordance"][k] for k in ("donor", *CONTROLS)] for z in by])
    record.update(eligible=True, scores=as_dict(("donor", *CONTROLS), means.mean(0)))
    if not draws:
        return record
    rng = np.random.default_rng(147301)
    seeds = rng.multinomial(trials, [1 / trials] * trials, size=draws) / trials
    scores = np.zeros((draws, means.shape[1]))
    for start in range(0, draws, 64):
        sb = seeds[start : start + 64]
        weights = rng.multinomial(g, np.full(g, 1.0 / g), size=len(sb))
        block = scores[start : start + len(sb)]
        for j, z in enumerate(saved):
            vals = enrich(raw(z, weights))
            block += np.where(sb[:, [j]] > 0, vals * sb[:, [j]], 0.0)
    ok = np.isfinite(scores).all(1)
    record.update(draws=draws, valid=int(ok.sum()))
    if not ok.any():
        return record
    samples = gap(scores[ok])
    pct = np.percentile(samples, [0.625, 2.5, 97.5, 99.375], axis=0)
    diff = gap(means.mean(0))
    keys = ("chance", "best", *CONTROLS)
    record["advantages"] = {
        k: dict(
            point=float(diff[i]),
            ci9875=pct[[0, 3], i].tolist(),
            ci95=pct[[1, 2], i].tolist(),
        )
        for i, k in enumerate(keys)
    }
    record["passes"] = {
        k: bool(ok.mean() >= 0.99 and pct[0, j] > 0 and (means[:, 0] > 50).all())
        for j, k in enumerate(("chance", "best"))
    }
    return record


def centered(authors, features):
    resid = features - variation.pair_constant(authors, features)[0]
    return resid


def cosine(z, w):
    p = np.linalg.norm(z, axis=0) * np.linalg.norm(w, axis=0)
    xy = np.sum(z * w, axis=0)
    return [float(a / b) if b > 0 else None for a, b in zip(xy, p, strict=True)]


def similarity(authors, target, features, donor_by_fit):
    z = (target["released"] - target["reversed"]).T
    x = centered(authors, np.column_stack([features, z, donor_by_fit]))
    first = z.shape[1]
    output = {}
    for label, data in [
        ("centered", x),
        ("joint", variation.remove(x[:, 2:5], x)[0]),
    ]:
        y = data[:, 5 : 5 + first]
        d = data[:, [0]]
        ds = data[:, 5 + first :]
        output[label] = dict(
            donor=cosine(y, d),
            random=cosine(y, data[:, [1]]),
            mean=cosine(y.mean(1, keepdims=True), d)[0],
            donor_holdout=cosine(ds, (ds.sum(axis=1, keepdims=True) - ds) / 2),
        )
    return output


def corrections(authors, groups, feats, target, linear, grade, draws=DRAWS):
    d = feats[:, 0]
    predictions = dict(
        zero=np.zeros_like(d),
        linear=linear,
        donor=d / 2,
        half=d / 4,
        double=d,
        random=feats[:, 1],
        residual=linear + centered(authors, feats)[:, 0] / 2,
    )
    p, n, u = (target[k] for k in cf.TRIAD)
    active = grade != 0
    all_rows = np.ones(len(groups), bool)
    output = {}
    tests = {}

    def agreement(z):
        return 50 + 50 * np.sign(z) * grade

    if active.any():
        output["equal_agreement"] = cf.summarize(agreement(u)[:, active])
    for arm, raw_scores in [("released", p), ("reversed", n)]:
        saved = {}
        levels = {}
        for k, c in predictions.items():
            estimated = cf.k.shift(raw_scores, c, arm)
            levels[k] = dict(
                disagree=50 * abs(np.sign(estimated) - np.sign(u)),
                distance=abs(estimated - u),
            )
            saved[k] = {a: cf.summarize(v) for a, v in levels[k].items()}
            if active.any():
                saved[k]["agreement"] = cf.summarize(agreement(estimated)[:, active])
                if k == "donor":
                    for comp, y in [("original", raw_scores), ("equal", u)]:
                        tests[f"{arm}_agreement_{comp}"] = (
                            agreement(estimated) - agreement(y),
                            active,
                        )
        for metric, v in levels["donor"].items():
            for alt in ("zero", "linear"):
                tests[f"{arm}_{metric}_{alt}"] = (v - levels[alt][metric], all_rows)
        output[arm] = saved
    if draws:
        checkpoints = cf.metrics.bootstrap(groups, tests, draws)
        output["tests"] = checkpoints
        output["passes"] = {
            metric: all(
                max(z["per_seed"]) < 0 and z["ci9875"][1] < 0
                for z in (
                    checkpoints[f"released_{metric}_{alt}"]
                    for alt in ("zero", "linear")
                )
            )
            for metric in ("distance", "disagree")
        }
    return output


def panel(name, modern, archive, forecasts, draws=DRAWS):
    rows, m, _ = modern
    earlier, d, _ = archive
    if name == "strict" and len(rows) > len(earlier):
        take = np.array([r["unique"] for r in cf.d.origin.read()["strict"]])
    else:
        take = np.ones(len(rows), dtype=bool)
    assert earlier == [r for r, sel in zip(rows, take, strict=True) if sel]
    ix, authors, groups, grade, _ = cf.metrics.comparison(
        "h4", forecasts["roster"], earlier
    )
    old = {k: x[:, ix] for k, x in d.items()}
    target = {k: x[:, take][:, ix] for k, x in m.items()}
    raw, _ = variation.lex.read(name)
    lens = raw["lengths"][take][ix].astype(float)
    assert len(lens) == len(ix) and lens.min() > 0
    words = raw["scores"][take][ix]
    z = old["released"] - old["reversed"]
    w = old["random"] - old["tie_aware"]
    feat = np.stack(
        [
            z.mean(0),
            w.mean(0),
            *(v[:, 0] - v[:, 1] for v in (lens, np.log(lens), words)),
        ],
        axis=-1,
    )
    linear = cf.k.offset(forecasts["vectors"]["natural_0"]["linear"], authors)
    rank = rank_study(authors, groups, feat, target, draws)
    associations = similarity(authors, target, feat, z.T)
    print(
        name, len(ix), rank.get("scores"), associations["centered"]["donor"], flush=True
    )
    estimates = corrections(authors, groups, feat, target, linear, grade, draws)
    print(
        "P vs U",
        *[
            (k, round(estimates["released"][k]["disagree"]["point"], 3))
            for k in ("zero", "linear", "donor")
        ],
        flush=True,
    )
    return dict(ranks=rank, angles=associations, correction=estimates)


def run(reader, n):
    assert sha256_file(cf.ROOT / "prereg/v4_transplant.md") == PLAN
    forecasts = cf.fixed()
    training, rec = cf.archive(3)
    outside, record = cf.external(3, True)
    target, proofs = cf.natural(reader, n)
    bank = {**training, **outside}
    assert set(bank) == set(target) == set(cf.d.TASKS)
    panels = {t: panel(t, target[t], bank[t], forecasts) for t in cf.d.TASKS}
    item = dict(
        protocol=PLAN,
        forecast=cf.graph.LOCKED,
        draws=DRAWS,
        n=n,
        reader=reader,
        programs=[sha256_file(__file__)]
        + [sha256_file(k.__file__) for k in (variation, cf, cf.metrics, cf.k)],
        bank=dict(
            zephyr=rec,
            external=record,
            target=proofs,
            lexical=sha256_file(variation.lex.LOCK),
        ),
        panels=panels,
    )
    path = cf.DIR / f"transplant_{reader}_{n}.json"
    if path.exists():
        assert load_json(path) == item
    else:
        save_json(path, item)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reader", choices=cf.d.MODELS)
    cli.add_argument("--n", type=int, choices=(1, 3), required=True)
    args = cli.parse_args()
    run(args.reader, args.n)
