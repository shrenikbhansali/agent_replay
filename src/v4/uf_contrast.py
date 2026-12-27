"""Pairwise, order-invariant estimands for the seven controlled DPO contrasts."""

from itertools import combinations, permutations
import numpy as np
from . import uf_checks as check
from . import uf_design as d
from . import uf_network as nn

G = d.G
E = list(combinations(range(8), 2))
LOOKUP = np.full((8, 8), -1)
for k, (i, j) in enumerate(E):
    LOOKUP[i, j] = LOOKUP[j, i] = k
FULL = tuple(range(1, 8))
SIZES = dict(ties=113, strict=510, arena=5610, alpaca=22288)
DRAWS = 10000


def name(e):
    a, b = E[e]
    return G[a] + "/" + G[b]


def enrollment(t):
    if t in ("ties", "strict"):
        meta = d.origin.read()[t]
        groups = d.h.load_pairs(t)[2]
        records = [
            dict(
                models=z.get("models", []),
                group=g,
                exact=True,
                mention=z["mentions"],
                prior=z["train_overlap"],
                vote=(0 if t == "strict" else 2),
                unique=z["unique"],
            )
            for g, z in zip(groups, meta, strict=True)
        ]
    else:
        records = d.banks.load_frame(t, "pairs")
    ids = np.array(
        [
            i
            for i, z in enumerate(records)
            if z.get("unique", True) and len(z["models"]) == 2 and all(x in G for x in z["models"])
        ]
    )
    assert len(ids) == SIZES[t]
    data = [records[i] for i in ids]
    x, y = np.array([[G.index(g) for g in z["models"]] for z in data]).T
    assert (x != y).all()
    attr = lambda tag: np.array([z[tag] for z in data])
    return dict(
        task=t,
        idx=ids,
        x=x,
        y=y,
        edge=LOOKUP[x, y],
        group=attr("group"),
        vote=attr("vote"),
        prior=attr("prior"),
        mentions=attr("mention"),
        exact=attr("exact"),
    )


def frame(ctx, t):
    meta = enrollment(t)
    ids, ref, length, clip = check.frame(ctx, t)
    ix = ids[meta["idx"]]
    a, b = length[ix].T
    return dict(
        **meta,
        refs=ref,
        docs=ix,
        length=length,
        similar=4 * np.maximum(a, b) <= 5 * np.minimum(a, b),
        clipped=clip[ix].any(1),
        sl=ctx["indices"][t],
    )


def diff(q, ix):
    return q[..., ix[:, 0]] - q[..., ix[:, 1]]


def value(meta, score):
    """Win of first listed response under any number of histories."""
    ref, ix = meta["refs"], meta["docs"]
    lp = score[..., meta["sl"]]
    assert np.isfinite(lp).all() and np.isfinite(ref).all()
    raw = diff(lp, ix)
    r = lp - ref
    margin = diff(r, ix)
    norm = diff(r / meta["length"], ix)
    win = lambda z: 50.0 * (1 + np.sign(z))
    return dict(
        reward=win(margin),
        norm=win(norm),
        raw=win(raw),
        sigmoid=100 * np.exp(-np.logaddexp(0, -nn.BETA * margin)),
        logit=nn.BETA * margin,
        tie=(margin == 0) * 100.0,
    )


def coefficients(rules):
    assert len(set(rules)) == len(rules) > 0 and min(rules) > 0 and max(rules) <= 10
    return np.array([d.CUTS[k - 1] for k in rules], int)


def opposite(meta, keys):
    return (keys[:, meta["x"]] - keys[:, meta["y"]]) // 2


def oriented_rows(mask, values):
    assert mask.shape == values.shape and mask.ndim == 2
    w = np.count_nonzero(mask, axis=0)
    return (mask * values).sum(0) / np.maximum(w, 1)


def families(i):
    if i in (0, 1):
        return "GPT"
    if i in (2, 3, 4):
        return "Llama"
    return "Vicuna" if i == 5 else "WizardLM"


def bootstrap(groups, measures, draws=DRAWS):
    """Cluster all arms and source pairs for one normalized prompt in the same draw."""
    names = [k for k, (v, m) in measures.items() if m.any()]
    unique, rev = np.unique(groups, return_inverse=True)
    z = np.zeros((len(unique), len(names), 2))
    result = {}
    for j, key in enumerate(names):
        v, m = measures[key]
        assert np.isfinite(v[m]).all() and v.shape == m.shape == rev.shape and m.dtype == bool
        np.add.at(z[:, j, 0], rev[m], v[m])
        np.add.at(z[:, j, 1], rev[m], 1)
        result[key] = dict(
            n=int(m.sum()), groups=int(np.count_nonzero(z[:, j, 1])), point=float(v[m].mean())
        )
    rng = np.random.default_rng(143109)
    n = len(unique)
    table = z.reshape(n, -1)
    out = []
    for i in range(0, draws, 128):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(draws - i, 128))
        a = (weights @ table).reshape(len(weights), len(names), 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(a[:, :, 0] / a[:, :, 1])
    values = np.concatenate(out)
    for j, k in enumerate(names):
        v = values[:, j]
        q = np.nanpercentile(v, [0.625, 2.5, 97.5, 99.375])
        assert np.isfinite(q).all()
        result[k].update(
            draws=int(np.isfinite(v).sum()), ci9875=q[[0, 3]].tolist(), ci95=q[[1, 2]].tolist()
        )
    return result


def reverse_lookup(meta, keys, delta):
    """Number of hidden positive assignments recovered from the two fitted models."""
    x, y = meta["x"], meta["y"]
    assert meta["task"] == "alpaca" and (np.bincount(meta["edge"], minlength=28) == 796).all()
    by_source = np.zeros_like(keys, float)
    for i in range(8):
        weight = (x == i).astype(float) - (y == i)
        by_source[:, i] = delta @ weight / np.abs(weight).sum()
    selected = np.zeros_like(keys)
    cutoff_ties = []
    for j, v in enumerate(by_source):
        ix = np.argsort(-v, kind="stable")
        selected[j, ix[:4]] = 1
        cutoff_ties.append(bool(v[ix[3]] == v[ix[4]]))
    actual = keys > 0
    overlap = np.sum(selected * actual, axis=1)
    table = np.array(list(permutations(range(8))), int)
    matched = np.sum(selected[:, None, :] * actual[:, table], axis=(0, 2))
    assert len(matched) == 40320 and matched[0] == overlap.sum()
    return dict(
        per_source=by_source.tolist(),
        credited=(selected > 0).tolist(),
        cutoff_ties=cutoff_ties,
        identified=int(overlap.sum()),
        out_of=4 * len(keys),
        intersection=overlap.tolist(),
        correct_bits=int(2 * overlap.sum()),
        total_bits=8 * len(keys),
        at_least=int((matched >= overlap.sum()).sum()),
        permutations=len(matched),
        null_quantiles=np.percentile(matched, [2.5, 50, 97.5]).tolist(),
    )


def agreement(meta, w):
    sign = 1 - 2 * meta["vote"]
    mask = np.isin(meta["vote"], [0, 1])
    if not mask.any():
        return None
    return (50 + sign[mask] * (w[..., mask] - 50)).mean(axis=-1).tolist()


def estimate(meta, vals, rules, neutral=None, draws=DRAWS):
    keys = coefficients(rules)
    c = opposite(meta, keys)
    usable = np.any(c != 0, axis=0)
    count = (c != 0).sum(0)
    if tuple(rules) == FULL:
        assert (count == 4).all()
    x, y = meta["x"], meta["y"]
    w = vals["reward"]
    changes = {k: v[:, 0] - v[:, 1] for k, v in vals.items()}
    shift = changes["reward"]
    z = oriented_rows(c, shift)
    judge = np.isin(meta["vote"], [0, 1])
    same = np.array([families(a) == families(b) for a, b in zip(x, y, strict=True)])
    filters = dict(
        all=usable,
        exact=meta["exact"],
        not_prior=~meta["prior"],
        no_mention=~meta["mentions"],
        matched_length=meta["similar"],
        unclipped=~meta["clipped"],
        within_family=same,
        between_family=~same,
        strict=judge,
        tied=meta["vote"] == 2,
    )
    filters["conservative"] = (
        filters["not_prior"] & filters["no_mention"] & filters["matched_length"] & filters["unclipped"]
    )
    measures = {k: (z, m & usable) for k, m in filters.items()}
    for j in ("norm", "sigmoid", "raw", "logit"):
        measures[j] = (oriented_rows(c, changes[j]), usable)
    measures["switch"] = (oriented_rows(abs(c), abs(shift)), usable)
    measures["numeric_ties"] = (oriented_rows(abs(c), vals["tie"].mean(1)), usable)
    measures["switch_same_priority"] = (
        oriented_rows((c == 0).astype(float), abs(shift)),
        (count < len(c)),
    )
    for i, g in enumerate(G):
        measures["without_" + g] = (z, usable & (x != i) & (y != i))
    per = {}
    for k, rule in enumerate(rules):
        inc = c[k] != 0
        per[str(rule)] = dict(
            n=int(inc.sum()),
            oriented=float((shift[k, inc] * c[k, inc]).mean()),
            switch=float(abs(shift[k, inc]).mean()),
            agreement=agreement(meta, w[k]),
        )
        if neutral is not None:
            per[str(rule)]["to_neutral"] = [
                float(((w[k, j, inc] - neutral["reward"][inc]) * c[k, inc] * s).mean())
                for j, s in enumerate((1, -1))
            ]
    pairs = {}
    for ix in range(28):
        rows = (meta["edge"] == ix) & usable
        if rows.any():
            pairs[name(ix)] = dict(
                n=int(rows.sum()), point=float(z[rows].mean()), same_family=bool(same[rows][0])
            )
    out = bootstrap(meta["group"], measures, draws=draws)
    avg = float(np.mean([q["point"] for q in pairs.values()]))
    rec = dict(stats=out, conditions=per, pairs=pairs, equal_pair=avg, roster=len(G))
    if meta["task"] == "alpaca":
        rec["identification"] = reverse_lookup(meta, keys, shift)
    if neutral is not None:
        rec["soft_agreement"] = agreement(meta, neutral["reward"])
    if tuple(rules) == FULL:
        rec["positive"] = bool(out["all"]["ci9875"][0] > 0)
        rec["material"] = bool(out["all"]["point"] >= 2 and rec["positive"])
    return rec
