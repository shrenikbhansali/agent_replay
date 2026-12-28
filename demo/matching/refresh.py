"""Can prior test results influence the apparent value of a new checkpoint?

All operations here use ONLY the 13 scalar references and the old judge's
outcomes on the 5 released pairs. Neither the alternative pairs' outcomes
nor any result of the future judge is an input.
"""

import warnings
import numpy as np
from scipy.sparse import csc_matrix, vstack
from scipy.optimize import Bounds, LinearConstraint, milp, linprog
import ppe
from audit_gpqa import prepare, check_vector

CODES = ("miss", "win", "miss_bit", "win_bit")
N = 199
SCALE = 1000000


def signals(released, sides):
    """released is the sign of A minus B, both orientations. +1 means correct-left."""
    raw = np.asarray(released)
    assert sides.ndim == 2 and sides.shape[1] == 5 and sides.dtype == bool
    assert raw.shape == (*sides.shape, 2)
    assert np.isin(raw, [-1, 0, 1]).all()
    # 2 - [(1 + sign when correct is left) + (1 - sign when correct is right)]
    miss = raw[..., 1].astype(np.int64) - raw[..., 0]
    bit = 1 - 2 * np.where(sides, raw[..., 0] > 0, raw[..., 1] <= 0).astype(np.int64)
    return dict(miss=miss, win=-miss, miss_bit=bit, win_bit=-bit)


class Trial:
    def __init__(self, task, data):
        assert task in ppe.TASKS
        self.task = task
        self.rows = prepare(data)
        self.n = len(self.rows)
        self.left = np.array([s for _, _, s, _ in self.rows], bool)
        self.sizes = np.array([len(d) for _, _, _, d in self.rows])
        self.starts = np.cumsum(self.sizes) - self.sizes
        self.row = np.repeat(np.arange(self.n), self.sizes)
        self.good = np.array([g for g, _, _, _ in self.rows])[self.row]
        self.original = np.array([sorted(d).index(w) for _, w, _, d in self.rows])
        self.options = np.concatenate([sorted(d) for _, _, _, d in self.rows])
        self.changed = (
            self.options != np.array([w for _, w, _, _ in self.rows])[self.row]
        )
        self.ref = np.stack([d[z] for _, _, _, d in self.rows for z in sorted(d)])
        old = self.ref[self.starts + self.original]
        self.target = old.sum(0)
        self.delta = self.ref - old[self.row]
        self.edits = np.c_[self.changed.any(1), self.changed.sum(1)].astype(np.int64)
        self.groups = {}

    def values(self, signs):
        return {
            name: (z[self.row] * self.changed).sum(1)
            for name, z in signals(signs, self.left).items()
        }

    def placebo(self, rule, j):
        assert rule in CODES[:2] and 0 <= j < N
        seed = np.random.SeedSequence(
            [181207, ppe.TASKS.index(self.task), CODES.index(rule), j]
        )
        rng = np.random.Generator(np.random.PCG64(seed))
        x = rng.integers(-1000000, 1000001, size=(self.n, 32, 32), dtype=np.int64)
        return x[self.row[:, None], self.good, self.options].sum(1)

    def structure(self, fixed):
        if fixed not in self.groups:
            delta = np.c_[self.delta, self.edits] if fixed else self.delta
            compact, ids = np.unique(
                np.c_[self.row, delta], axis=0, return_inverse=True
            )
            sel = compact[:, 0]
            base = csc_matrix(
                (np.ones(len(sel)), (sel, np.arange(len(sel)))),
                shape=(self.n, len(sel)),
            )
            mat = vstack([base, csc_matrix(compact[:, 1:].T)], format="csc")
            self.groups[fixed] = (ids.ravel(), mat)
        return self.groups[fixed]

    def assess(self, pick, cost, budget=None, rebuild=False):
        pick = np.asarray(pick)
        assert (
            pick.shape == (self.n,)
            and pick.dtype.kind in "iu"
            and (pick >= 0).all()
            and (pick < self.sizes).all()
        )
        at = pick + self.starts
        assert (self.ref[at].sum(0) == self.target).all()
        if rebuild:
            for i, u in enumerate(at):
                rec = check_vector(self.rows[i], tuple(self.options[u]))
                assert np.array_equal(rec, self.ref[u])
        counts = self.edits[at].sum(0).tolist()
        if budget is not None:
            assert counts == list(budget)
        return dict(budget=counts, value=int(cost[at].sum()))

    def solve(self, cost, budget=None):
        """Tie break locally by the lexicographically first legal vector."""
        fixed = budget is not None
        ids, a = self.structure(fixed)
        k = a.shape[1]
        assert cost.shape == ids.shape and cost.dtype.kind == "i"
        val = np.full(k, -5000001, dtype=np.int64)
        np.maximum.at(val, ids, cost)
        best = np.full(k, len(ids), dtype=np.int64)
        eligible = np.flatnonzero(val[ids] == cost)
        np.minimum.at(best, ids[eligible], eligible)
        assert np.array_equal(cost[best], val)
        rhs = np.r_[np.ones(self.n), np.zeros(13), list(budget or [])]
        meta = dict(status=[])
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="(Unknown solver options: threads|Unrecognized options detected.*)",
            )
            if not fixed:
                fit = linprog(
                    -val,
                    A_eq=a,
                    b_eq=rhs,
                    bounds=(0, None),
                    method="highs",
                    options=dict(threads=1),
                )
                assert fit.success
                y = np.rint(fit.eqlin.marginals[self.n :] * SCALE).astype(np.int64)
                meta.update(weights=y.tolist(), bound=self.bound(cost, y))
            for timeout in (18, 90) if fixed else (90, 360):
                out = milp(
                    -val,
                    integrality=1,
                    bounds=Bounds(0, 1),
                    constraints=LinearConstraint(a, rhs, rhs),
                    options=dict(
                        time_limit=float(timeout),
                        mip_rel_gap=0.001 if fixed else 0.0,
                        threads=1,
                    ),
                )
                meta["status"].append(int(out.status))
                if out.x is None:
                    continue
                binary = np.rint(out.x).astype(np.int64)
                assert np.max(abs(out.x - binary)) < 1e-4 and np.array_equal(
                    a @ binary, rhs
                )
                take = best[np.flatnonzero(binary)]
                assert np.array_equal(self.row[take], np.arange(self.n))
                pick = take - self.starts
                meta.update(self.assess(pick, cost, budget, rebuild=not fixed))
                if not fixed:
                    assert meta["value"] <= meta["bound"]
                return pick, meta
        raise RuntimeError("No feasible test in allowed search time")

    def bound(self, cost, y):
        assert y.shape == (13,) and abs(y).max() < 10**10 and abs(cost).max() <= 10
        relaxed = cost * SCALE + self.delta @ y
        return int(np.maximum.reduceat(relaxed, self.starts).sum()) // SCALE


def measure(data, credits, vectors):
    """Credit shape [row, correct, incorrect, display, model] in {0,1,2}."""
    assert credits.shape[:4] == (len(data["y"]), 5, 5, 2)
    assert credits.ndim == 5 and np.isin(credits, [0, 1, 2]).all()
    rows = prepare(data)
    maps = []
    for _, bad, _, d in rows:
        maps.append(np.array([[bad.index(t) for t in v] for v in sorted(d)]))
    choices = np.asarray(vectors)
    assert (
        choices.ndim == 2
        and choices.dtype.kind in "iu"
        and choices.shape[1] == len(rows)
    )
    out = np.zeros((len(choices), 2, credits.shape[-1]), np.int64)
    for i, idx in enumerate(maps):
        assert choices[:, i].min() >= 0 and choices[:, i].max() < len(idx)
        out += credits[i, np.arange(5), idx[choices[:, i]]].sum(1)
    return out
