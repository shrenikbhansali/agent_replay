"""Budget a second order without exposing grades or its scores to the ranking rule."""

import numpy as np
from hashlib import sha256

from .symmetry import signed

BUDGETS = (0, 10, 25, 50, 100)
RULES = ("raw", "median", "mean")
RANKS = ("distance", "change", "random")


def hashes(label, n, r=0):
    return np.array(
        [
            int.from_bytes(sha256(f"v4|{label}|{n}|{r}|{i}".encode()).digest()[:8], "big")
            for i in range(n)
        ],
        dtype=np.uint64,
    )


def partitions(n, rotations=32, k=32):
    if n < 5 or n - (n + 4) // 5 < k or k < 1 or rotations < 1:
        raise ValueError("Calibration and prompts must be disjoint")
    fold = hashes("fold", n).argsort().argsort() % 5
    for r in range(rotations):
        order = hashes("select", n, r).argsort()
        side = (hashes("side", n, r) % 2).astype(int)
        ties = hashes("ties", n, r)
        train, test = [], []
        for f in range(5):
            train.append(order[fold[order] != f][:k])
            test.append(order[fold[order] == f])
        yield train, test, side, ties


def signals(shown, bank, rule):
    """shown is the first vs second margin. bank includes *only* calibration differences."""
    if rule == "median":
        b = np.median(bank, axis=-1, keepdims=True)
    elif rule == "mean":
        b = bank.mean(axis=-1, keepdims=True)
    elif rule == "raw":
        b = 0.0
    else:
        raise ValueError(rule)
    r = shown - b
    p = signed(r)
    # Integrate over the empirical distribution of the nuisance offset.
    prob = np.abs(p[..., None] - signed(shown[..., None] - bank[..., None, :])).mean(-1)
    return p, {"distance": -np.abs(r), "change": prob}


def acquired(gain, keys):
    """Rank within independent batches. Return inverse priority ranks."""
    assert gain.shape[-1] == len(keys) and np.isfinite(gain).all()
    ix = np.lexsort((np.broadcast_to(keys, gain.shape), -gain), axis=-1)
    return np.argsort(ix, axis=-1)


def panel(margins, plans):
    """Last axes are question and display, earlier axes enumerate independent fitted readers."""
    z = np.asarray(margins, float)
    assert z.ndim >= 2 and z.shape[-1] == 2 and np.isfinite(z).all()
    n = z.shape[-2]
    # Inputs in higher-rated orientation. Neither the proposal rating nor its
    # sign enters the ranking. Each display only observes its own first margin.
    beta = (z[..., 0] - z[..., 1]) * 0.5
    target = signed(z.mean(-1))
    response = {}
    visits = 0
    for train, test, side, ties in plans:
        assert np.array_equal(np.sort(np.concatenate(test)), np.arange(n))
        for cal, ids in zip(train, test, strict=True):
            assert not np.intersect1d(cal, ids).size
            slots = np.stack((side[ids], 1 - side[ids]), axis=0)
            # Shape ... x independently ranked batches (mirror images) x questions.
            first = (1 - 2 * slots) * z[..., ids, slots]
            cost = np.array([(len(ids) * b) // 100 for b in BUDGETS])
            actual = cost / len(ids)
            visits += len(ids)
            for rule in RULES:
                raw, ranks = signals(first, beta[..., None, cal], rule)
                current = np.where(slots, 1 - raw, raw)
                for method in RANKS:
                    if method == "random":
                        use = actual.reshape((-1,) + (1,) * current.ndim)
                    else:
                        rank = acquired(ranks[method], ties[ids])
                        use = rank[None] < cost.reshape((-1,) + (1,) * current.ndim)
                    final = (
                        np.where(use == 1, target[..., None, ids], current)
                        if method != "random"
                        else (use * target[..., None, ids] + (1 - use) * current)
                    )
                    # Integrate over a fair order lottery. Both batches hit the same target.
                    # Absolute mismatch is affine as the new score interpolates toward target.
                    score = final.mean(-2)
                    miss = np.abs(final - target[..., None, ids]).mean(-2)
                    if method == "random":
                        # Independently rescore each of the two presentations with this probability.
                        c0, c1 = current[..., 0, :], current[..., 1, :]
                        ref = target[..., ids]
                        u = actual.reshape((-1,) + (1,) * c0.ndim)
                        disp = (1 - u) ** 2 * abs(c0 - c1) + u * (1 - u) * (
                            abs(c0 - ref) + abs(c1 - ref)
                        )
                    else:
                        disp = abs(final[..., 0, :] - final[..., 1, :])
                    key = rule + "/" + method
                    row = np.stack(
                        (
                            score.sum(-1),
                            miss.sum(-1),
                            disp.sum(-1),
                            np.broadcast_to(
                                cost.reshape((-1,) + (1,) * (z.ndim - 2)), score.shape[:-1]
                            ),
                        ),
                        axis=-1,
                    )
                    response[key] = response.get(key, 0) + row
    assert visits and visits % n == 0
    for key, v in response.items():
        v /= visits
        assert v.min() >= -1e-12 and v.max() <= 1 + 1e-12
        np.testing.assert_allclose(v[-1, ..., 0], target.mean(-1), rtol=0, atol=1e-11)
        np.testing.assert_allclose(v[-1, ..., 1:3], 0, rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            v[0], response[key.split("/")[0] + "/distance"][0], rtol=0, atol=1e-11
        )
        if key.endswith("/random"):
            np.testing.assert_allclose(v[..., -1], response[key.split("/")[0] + "/distance"][..., -1])
    return response
