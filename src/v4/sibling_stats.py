"""Label-free disagreement detection and matched direction contrasts."""

import numpy as np


def placements(pos, neg):
    """Probability each positive beats an independent negative, with half credit at ties."""
    x = np.sort(neg)
    assert len(x) and np.isfinite(x).all() and np.isfinite(pos).all()
    return (x.searchsorted(pos, "left") + x.searchsorted(pos, "right")) / (2 * len(x))


def top(scores, label, rate=0.1):
    """Expected precision when allocating any tied places uniformly."""
    n = len(scores)
    k = rate * n
    cutoff = np.sort(scores)[-int(np.ceil(k))]
    mask = scores > cutoff
    return float((label[mask].sum() + (k - mask.sum()) * label[scores == cutoff].mean()) / k)


def rank(scores, label, g):
    assert len(scores) == len(label) == len(g) and label.dtype == np.bool_
    x = scores[label]
    y = scores[~label]
    u = placements(x, y)
    v = placements(-y, -x)
    a = float(u.mean())
    assert abs(float(v.mean()) - a) < 1e-10
    # Each question may contribute more than one comparison. Sandwich on the prompt.
    grad = np.zeros(len(label), float)
    grad[label] = (u - a) / len(x)
    grad[~label] = (v - a) / len(y)
    keys, ix = np.unique(g, return_inverse=True)
    z = np.bincount(ix, weights=grad)
    return dict(
        auc=a,
        se=float(np.sqrt(z.dot(z) * len(keys) / (len(keys) - 1))) if len(keys) > 1 else None,
        precision_at_tenth=top(scores, label),
    ), z


def overlap(length):
    a, b = np.array(length, dtype=float).T
    assert np.minimum(a, b).min() > 0
    gap = np.abs(a - b)
    rel = gap / np.maximum(a, b)
    # Pre-specified length band, split the remainder at rounded quintile-sized gaps.
    bins = np.searchsorted([0.0, 0.1, 0.2, 0.4, 0.6, 0.8], rel, side="left")
    return dict(raw=gap, relative=rel), bins


def detect(score, label, g, lengths):
    tests, bins = overlap(lengths)
    tests["absolute"] = np.abs(score)
    stats = {}
    rows = {}
    for k, s in tests.items():
        rows[k], stats[k] = rank(s, label, g)
    for k in ("raw", "relative"):
        diff = stats["absolute"] - stats[k]
        rows[k]["delta_vs_length"] = rows["absolute"]["auc"] - rows[k]["auc"]
        rows[k]["paired_se"] = (
            float(np.linalg.norm(diff) * np.sqrt(len(diff) / (len(diff) - 1)))
            if len(diff) > 1
            else None
        )
    slices = {}
    pooled = {k: 0.0 for k in tests}
    n = 0
    for b in np.unique(bins):
        mask = bins == b
        z = label[mask]
        w = int(z.sum()) * int((~z).sum())
        panel = {"cases": int(z.sum()), "controls": int((~z).sum())}
        if w:
            for k, s in tests.items():
                auc = placements(s[mask][z], s[mask][~z]).mean()
                panel[k] = float(auc)
                pooled[k] += w * float(auc)
            n += w
        slices[str(int(b))] = panel
    return dict(
        rows=len(label),
        positive=int(label.sum()),
        prevalence=float(label.mean()),
        results=rows,
        slices=slices,
        stratified={k: v / n for k, v in pooled.items()} if n else {},
        pairs_in_common_bins=n,
    )


def macro_signs(y, delta):
    if np.any(delta > 0) and np.any(delta < 0):
        return float((y[delta > 0].mean() + y[delta < 0].mean()) / 2)
    return None
