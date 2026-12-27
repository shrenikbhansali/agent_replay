"""Weight-only directional audits for adaptations of a gated last block.

All signals in this module are independent of the nominal preference direction.
The only vocabulary information in them is the frozen final projection.
"""

from itertools import permutations
import numpy as np

TAPS = ("down", "full", "isotropic", "constant", "shuffled")


def moment(gate, up, covariance):
    """Expected SiLU(Gx) * Ux under any centrally symmetric input, componentwise."""
    assert gate.shape == up.shape and gate.ndim == 2
    w = np.asarray(covariance)
    if w.ndim == 1:
        assert len(w) == up.shape[1] and (w >= 0).all()
        return np.einsum("ij,j,ij->i", gate, w, up) / 2
    assert w.shape == (gate.shape[1],) * 2
    np.testing.assert_allclose(w, w.T, atol=1e-12, rtol=1e-12)
    return np.einsum("ij,ij->i", gate @ w, up) / 2


def changes(gate, up, down, second, post, factors):
    """Return projected directions in final hidden space, before unembedding.

    Each factor entry is (left, right), with any adapter scaling folded into left.
    The result depends only on the three products left @ right.
    """
    assert gate.shape == up.shape == down.T.shape
    k, h = gate.shape
    assert post.shape == second.shape == (h,) and np.min(second) >= 0
    assert set(factors) == {"gate", "up", "down"}
    (g, ga), (u, ua), (b, a) = (factors[name] for name in ("gate", "up", "down"))
    assert (
        g.shape[0] == u.shape[0] == a.shape[1] == k
        and ga.shape[1] == ua.shape[1] == b.shape[0] == h
    )
    mu = moment(gate, up, second)
    iso = moment(gate, up, np.ones_like(second))
    # Three contributions to half the diagonal of G' S U'^T - G S U^T.
    one = np.einsum("ij,ij->i", (up @ (ga * second).T), g)
    two = np.einsum("ij,ij->i", (gate @ (ua * second).T), u)
    both = np.einsum("ij,ij->i", g @ ((ga * second) @ ua.T), u)
    shift = (one + two + both) / 2
    updated = down @ shift + b @ (a @ (mu + shift))
    shuffle = np.random.Generator(np.random.PCG64(147516)).permutation(mu)
    targets = np.stack([mu, iso, np.ones_like(mu), shuffle], axis=1)
    y = b @ (a @ targets)
    z = post[:, None] * np.column_stack([y[:, 0], updated, y[:, 1:]])
    assert z.shape == (h, len(TAPS)) and np.isfinite(z).all()
    return z


def unit(v):
    v = np.asarray(v, float)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(length == 0, 1, length)


def center(v, bins):
    """Center each row on the unsigned frequency bins of the vocabulary."""
    assert v.ndim == 2 and v.shape[1] == len(bins) and len(bins) > 0
    n = np.maximum(1, np.bincount(bins))
    return np.stack([x - (np.bincount(bins, weights=x) / n)[bins] for x in v])


def predict(raw, positive, negative, allowed):
    """Compare token changes to grouped pair counts without reading the true assignments.

    positive and negative are G x V hypothetical histograms. Identical total
    count vectors are used for all G directions. raw is K x V.
    """
    assert positive.shape == negative.shape and positive.shape[1] == raw.shape[
        1
    ] == len(allowed)
    assert allowed.dtype == bool and np.isfinite(raw).all()
    assert np.min(positive) >= 0 and np.min(negative) >= 0
    tot = np.sum(positive + negative, axis=0).astype(float)
    use = allowed & (tot > 0)
    bins = np.floor(np.log2(tot[use])).astype(int)
    assert (
        use.any()
        and (positive[:, use].sum(1) > 0).all()
        and (negative[:, use].sum(1) > 0).all()
    )
    direction = (positive[:, use].astype(float) - negative[:, use]) / tot[use]
    change = unit(center(raw[:, use].astype(float), bins))
    basis = unit(center(direction, bins))
    pos = positive[:, use] / positive[:, use].sum(1, keepdims=True)
    neg = negative[:, use] / negative[:, use].sum(1, keepdims=True)
    means = unit(raw[:, use]) @ unit(pos - neg).T
    # Difference of the mean token readouts before either vector is normalized.
    difference = raw[:, use] @ (pos - neg).T
    return dict(
        support=int(use.sum()),
        variable=np.count_nonzero(basis, axis=1).tolist(),
        positive_counts=positive[:, use].sum(1).tolist(),
        negative_counts=negative[:, use].sum(1).tolist(),
        cosine=(change @ basis.T),
        means=means,
        difference=difference,
    )


def top_half(x):
    """For rows of scores, mark the top four columns positive, then the bottom four negative."""
    assert x.shape[1] == 8 and np.isfinite(x).all()
    pos = np.argsort(-x, axis=1, kind="stable")[:, :4]
    labels = np.full(x.shape, -1, int)
    np.put_along_axis(labels, pos, 1, axis=1)
    return labels


def decode(values, labels):
    """Joint permutation over names for every cut and orientation, with ties included."""
    assert labels.shape == values.shape and np.isin(labels, (-1, 1)).all()
    assert (labels.sum(1) == 0).all()
    pred = top_half(values)
    right = (pred == labels).sum(axis=1)
    perms = np.array(list(permutations(range(8))), int)
    contrast = pred.T @ labels
    scores = contrast[np.arange(8), perms].sum(1)
    scores = (scores + pred.size) // 2
    assert scores[0] == right.sum()
    return dict(
        choices=pred.tolist(),
        bits=right.tolist(),
        correct=int(right.sum()),
        total=int(pred.size),
        exact=int((right == 8).sum()),
        frequency=np.bincount(scores, minlength=pred.size + 1).tolist(),
        draws=int(len(scores)),
        p=float(np.mean(scores >= scores[0])),
    )
