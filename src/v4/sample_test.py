"""Check the signed formula against a finite optimization over the full outcome space."""

from itertools import product
import numpy as np
from scipy.optimize import linprog
from .joint_sample import sharp, ranges, example, UNIT


def linear(p, q, r, s, kind, delta=0):
    k, d = len(p), len(r)
    atoms = np.asarray(list(product(*([[1, -1, 0]] * k + [[1, 0]] * d))), int)
    a, b = atoms[:, :k], atoms[:, k:]
    yes = (a == 1).all(1) & (b == 1).all(1)
    no = (a == -1).all(1) & (b == 1).all(1)
    c = yes.astype(float) - no
    features = np.concatenate((a == 1, a == -1, b == 1, b == 0), axis=1).astype(float).T
    m = np.concatenate([p, q, r, s])
    low = np.clip(m - delta, 0, 1)
    high = np.clip(m + delta, 0, 1)
    if kind == "all":
        # An unknown spelling can increase any reported mass. Ignored outcomes
        # can also increase the complementary Direct indicator.
        high = np.ones_like(high)
    elif kind == "exact":
        high[-d:] = 1 if d else high[-d:]
    else:
        raise ValueError(kind)
    params = dict(
        A_ub=np.vstack([features, -features]),
        b_ub=np.r_[high, -low],
        A_eq=np.ones((1, len(atoms))),
        b_eq=[1],
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    x, y = linprog(c, **params), linprog(-c, **params)
    assert x.success and y.success
    return np.array([x.fun, -y.fun])


def trial():
    rng = np.random.default_rng(183999)
    n = 0
    for k, d in ((2, 0), (2, 1), (2, 3), (3, 0), (3, 2), (4, 0), (4, 1), (4, 4)):
        for j in range(18):
            p, q, _ = rng.dirichlet([0.75, 1, 0.6], size=k).T
            r, s, _ = rng.dirichlet([1, 0.65, 0.4], size=d).T
            if j % 3 == 0:
                p = rng.uniform(0.77, 1, size=k)
                q = (1 - p) * rng.random(k)
                r = rng.uniform(0.81, 1, size=d)
                s = (1 - r) * rng.random(d)
            if j % 4 == 0:
                p, q = q, p
            if j % 5 == 0:
                p = rng.integers(0, 3, size=k) / 2
                q = 1 - p
                r = rng.integers(0, 3, size=d) / 2
                s = 1 - r
            if j % 7 == 0:
                p, q, r, s = [np.rint(x * 65535) / 65535 for x in [p, q, r, s]]
            if (p + q <= 1 + 1e-11).all() and (r + s <= 1 + 1e-11).all():
                y = linear(p, q, r, s, "exact")
                goal = sharp(p, q, r)
                assert np.allclose(y, goal, atol=1e-8, rtol=0), (y, goal, p, q, r, s)
                n += 2
            for delta in (UNIT, 0.008):
                v = ranges(p, q, r, s, unit=delta)
                for kind, keys in [
                    ("all", ("lower", "upper")),
                    ("exact", ("canonical_low", "canonical_high")),
                ]:
                    y = linear(p, q, r, s, kind, delta)
                    goal = np.array([v[key] for key in keys])
                    assert np.allclose(y, goal, atol=1e-8, rtol=0), (
                        y,
                        goal,
                        p,
                        q,
                        r,
                        s,
                    )
                    n += 2
    print("Verified", n, "extrema by direct finite linear programs.")


if __name__ == "__main__":
    example()
    trial()
