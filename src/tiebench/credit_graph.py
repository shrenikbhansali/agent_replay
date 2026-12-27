"""Matched preference labels as a regularized comparison graph, in DPO logit units.

The surrogate represents one real-valued parameter per response generator.
No neural outcomes enter the forecasts.  The difference of its two fits can
be inverted if both parameter vectors and the unsigned training graph are known.
"""

import numpy as np


def array(x):
    z = np.array(x, dtype=float)
    if z.ndim != 2 or z.shape[0] != z.shape[1] or len(z) == 0:
        raise ValueError("need a square count matrix")
    if not np.all(np.isfinite(z)) or np.min(z) < 0 or np.any(z.diagonal() != 0):
        raise ValueError("invalid comparison counts or self-edges")
    return z


def probability(z):
    return np.exp(-np.logaddexp(0, -z))


def differences(z):
    z = np.asarray(z, float)
    return z[:, None] - z[None, :]


def expected(a, z):
    return (a * probability(differences(z))).sum(axis=1)


def laplacian(weights):
    return np.diag(weights.sum(1)) - weights


def objective(wins, z, ridge=1.0):
    return np.sum(wins * np.logaddexp(0, -differences(z))) + 0.5 * ridge * (z @ z)


def estimate(wins, ridge=1.0):
    """Damped Newton solution of summed logistic loss with quadratic penalty."""
    w = array(wins)
    if not (ridge > 0 and np.isfinite(ridge)):
        raise ValueError("positive ridge is required")
    n = len(w)
    a = w + w.T
    z = np.zeros(n)
    y = w.sum(1)
    for it in range(100):
        p = probability(differences(z))
        grad = (a * p).sum(1) - y + ridge * z
        err = np.max(np.abs(grad))
        if err < 1e-8:
            return z
        h = laplacian(a * p * (1 - p)) + ridge * np.eye(n)
        change = np.linalg.solve(h, grad)
        value = objective(w, z, ridge)
        for m in range(40):
            step = 0.5**m
            nxt = z - step * change
            if objective(w, nxt, ridge) <= value - 1e-4 * step * (grad @ change) + 1e-13 * max(
                1, value
            ):
                z = nxt - np.mean(nxt)
                break
        else:
            raise ArithmeticError("failed line search for logistic optimum")
    raise ArithmeticError(f"non-convergence after {it+1} iterations (max gradient {err:g})")


def reconstruct(adjacency, z_pos, z_neg, ridge=1.0):
    """Net tie wins given the unlabeled graph and two fitted source scores."""
    g = array(adjacency)
    if not np.array_equal(g, g.T):
        raise ValueError("unordered comparisons require symmetric counts")
    if not (ridge > 0 and np.isfinite(ridge)):
        raise ValueError("invalid ridge")
    x, y = np.asarray(z_pos, float), np.asarray(z_neg, float)
    if not (x.shape == y.shape == (len(g),) and np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("mismatched or invalid scores")
    return expected(g, x) - expected(g, y) + ridge * (x - y)


def ratio(v, t):
    return np.divide(v, t, where=t > 0, out=np.zeros_like(v, dtype=float))


def forecast(strict, ties):
    """Compare nonlinear, linearized, degree and tie-rate-only predictions."""
    strict = array(strict)
    ties = array(ties)
    if strict.shape != ties.shape:
        raise ValueError("the generator rosters differ")
    a = strict + strict.T + ties + ties.T
    n = a.sum(1)
    t = (ties + ties.T).sum(1)
    v = (ties - ties.T).sum(1)
    if n.sum() == 0:
        raise ValueError("empty graph")
    tau = t.sum() / n.sum()
    result = dict(
        zero=np.zeros(len(a)),
        exposure=4 * tau * ratio(v, t),
        degree=4 * ratio(v, n),
        linear=np.linalg.solve(np.eye(len(a)) + laplacian(a) / 4, v),
    )
    for rho, key in [(1.0, "graph"), (0.01, "ridge001"), (10.0, "ridge10"), (100.0, "ridge100")]:
        first = estimate(strict + ties, rho)
        second = estimate(strict + ties.T, rho)
        result[key] = first - second
        recovered = reconstruct(a, first, second, rho)
        np.testing.assert_allclose(recovered, v, atol=5e-8, rtol=0)
    return result
