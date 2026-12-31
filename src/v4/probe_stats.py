"""Slot prediction from exchange-invariant inputs, with no target decisions as features."""

from hashlib import blake2b
import re
import numpy as np

SEED = 256031
DRAWS = 5000
PERMUTATIONS = 1000


def features(s):
    return [
        len(s),
        len(s.splitlines()),
        len(s.split()),
        sum(c.isdecimal() for c in s),
        sum(not c.isalnum() and not c.isspace() for c in s),
        sum(s.count(c) for c in "\\$^_{}"),
        sum(c.isupper() for c in s),
    ]


def lexical(texts, width=4096):
    vec = np.zeros(width, np.float32)
    for s in texts:
        tokens = re.findall(r"\w+|[^\w\s]", s.casefold())
        for item in tokens + [a + " " + b for a, b in zip(tokens, tokens[1:])]:
            h = int.from_bytes(blake2b(item.encode(), digest_size=8).digest(), "big")
            vec[h % width] += 1
    return vec / max(np.linalg.norm(vec), 1.0)


def inputs(r):
    q = r["q"]
    a, b = sorted(r["solutions"], key=lambda x: (len(x), x))
    return np.array(features(q) + features(a) + features(b), float), np.concatenate(
        (lexical([q]), lexical([a, b]))
    )


def audit(scores):
    return np.stack((scores.mean(1), abs(scores[:, 0] - scores[:, 1]) / 2), axis=1)


def base_kernel(x, n):
    # Standardize from discovery only. Trace per training case is one.
    mu, sigma = x[:n].mean(0), x[:n].std(0)
    z = (x - mu) / np.where(sigma == 0, 1.0, sigma)
    return (z @ z[:n].T) / max(1, np.count_nonzero(sigma))


def kernels(simple, words, calls, tr, ev):
    idx = np.r_[tr, ev]
    n = len(tr)
    base = base_kernel(simple[idx], n)
    text = (words[idx] @ words[tr].T).astype(float) / 2
    # Each lexical field is L2-normalized. A small float32 rounding asymmetry is harmless.
    text[:n] = (text[:n] + text[:n].T) / 2
    return dict(
        mundane=base,
        text=(base + text) / 2,
        audit=base_kernel(np.c_[simple[idx], calls[idx]], n),
    )


def fit(kernel, y):
    """Unit-regularized weighted least squares with an unpenalized intercept."""
    n = len(y)
    assert kernel.shape[1] == n and set(y) == {-1, 1}
    # w_c = n/(2*n_c)
    k = kernel[:n].copy()
    k[np.diag_indices(n)] += np.where(y > 0, (y > 0).mean() * 2, (y < 0).mean() * 2)
    v = np.linalg.solve(k, np.stack([y, np.ones(n)], axis=1))
    b = v[:, 0].sum() / v[:, 1].sum()
    return b + kernel[n:] @ (v[:, 0] - b * v[:, 1])


def targets(scores, pick, coin):
    """Sign is physical position (+1 first). Candidate 0 is left in view 0."""
    assert scores.shape == (len(pick), 2) and np.isfinite(scores).all()
    pos = (1 - 2 * pick[:, None]) * np.array([1, -1])
    decisions = np.sign(scores).astype(int)
    single = decisions[np.arange(len(pick)), coin]
    wins = decisions == pos
    accepted = np.where(wins[np.arange(len(pick)), coin], single, 0)
    switches = np.where(decisions[:, 0] == decisions[:, 1], decisions[:, 0], 0)
    stats = dict(
        n=len(pick),
        ties=int((decisions == 0).sum()),
        accepts=int(np.count_nonzero(accepted)),
        switches=int(np.count_nonzero(switches)),
        expected_accepts=float(wins.sum() / 2),
        expected_from_switches=float(np.count_nonzero(switches) / 2),
        switch_share=float(np.count_nonzero(switches) / wins.sum())
        if wins.any()
        else None,
    )
    return accepted, switches, stats


def auc(y, score):
    neg = np.sort(score[y < 0])
    pos = score[y > 0]
    return float(
        (np.searchsorted(neg, pos) + np.searchsorted(neg, pos, side="right")).mean()
        / (2 * len(neg))
    )


def resample(y, scores, metric, draws=DRAWS):
    """Paired bootstrap within the two classes. Row zero is the point estimate."""
    rng = np.random.default_rng(SEED)
    ix = [np.flatnonzero(y == v) for v in (1, -1)]
    m, n = map(len, ix)
    out = {key: [] for key in scores}
    for start in range(0, draws, 200):
        b = min(draws - start, 200)
        p, d = [rng.choice(a, size=(b, len(a))) for a in ix]
        if start == 0:
            p, d = np.vstack((ix[0], p)), np.vstack((ix[1], d))
        for key, s in scores.items():
            if metric == "auc":
                _, codes = np.unique(s, return_inverse=True)
                codes = codes.ravel()
                table = np.zeros((len(p), len(y)), int)
                w = np.arange(len(p))[:, None]
                np.add.at(table, (w, codes[d]), 1)
                mass = table.cumsum(1) - 0.5 * table
                a = mass[w, codes[p]].mean(1) / n
            else:
                assert metric == "balanced_accuracy"
                a = 0.5 + 0.25 * (np.sign(s[p]).mean(1) - np.sign(s[d]).mean(1))
            out[key].extend(a)
    return {key: np.asarray(vals) for key, vals in out.items()}


def estimate(draws):
    return dict(
        value=float(draws[0]), interval90=np.quantile(draws[1:], [0.05, 0.95]).tolist()
    )


def evaluate(simple, words, calls, y, n, metric):
    tr, ev = np.flatnonzero(y[:n]), n + np.flatnonzero(y[n:])

    def counts(idx):
        return [int((y[idx] == c).sum()) for c in [1, -1]]

    out = dict(metric=metric, discovery=counts(tr), evaluation=counts(ev))
    if min(out["discovery"] + out["evaluation"]) == 0:
        return dict(**out, status="missing class")
    z = kernels(simple, words, calls, tr, ev)
    scores = {key: fit(k, y[tr]) for key, k in z.items()}
    samples = resample(y[ev], scores, metric)
    if metric == "auc":
        for name, v in samples.items():
            assert abs(v[0] - auc(y[ev], scores[name])) < 1e-10
    samples["text_minus_mundane"] = samples["text"] - samples["mundane"]
    out.update({key: estimate(v) for key, v in samples.items()})
    point = out["text"]["value"]
    better = out["text"]["interval90"][0] > 0.5
    if metric == "auc":
        rng = np.random.default_rng(SEED)
        null = []
        for _ in range(PERMUTATIONS):
            s = fit(z["text"], rng.permutation(y[tr]))
            null.append(auc(rng.permutation(y[ev]), s))
        out["permuted"] = dict(
            average=float(np.mean(null)),
            q95=float(np.quantile(null, 0.95)),
            repetitions=PERMUTATIONS,
        )
        ok = point >= 0.55 and better and point > out["permuted"]["q95"]
    else:
        if min(out["discovery"]) < 20 or min(out["evaluation"]) < 30:
            return dict(**out, status="insufficient support")
        gap = out["text_minus_mundane"]
        ok = (
            point >= 0.60
            and better
            and gap["value"] >= 0.03
            and gap["interval90"][0] > 0
        )
    return dict(**out, status="pass" if ok else "stop")
