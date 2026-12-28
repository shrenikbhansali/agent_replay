"""Additive random objectives with exact calibration and both edit counts fixed."""

import warnings
import numpy as np
from committee import RULES, TASKS, totals
from match import slots


class Trial:
    def __init__(self, task, data, rows, frozen):
        self.task = task
        self.rows = rows
        self.reference = totals(rows, [z["original"] for z in rows])
        self.edits = {}
        sizes = [len(z["ref"]) for z in rows]
        self.m = m = len(rows)
        self.row = np.repeat(np.arange(m), sizes)
        self.start = np.cumsum([0] + sizes[:-1])
        self.original = np.array([z["original"] for z in rows], int)
        self.idx = self.start + self.original
        self.delta = np.concatenate([z["ref"] - z["ref"][z["original"]] for z in rows])
        changes = np.concatenate([z["edits"] for z in rows])
        assert np.array_equal(np.where(changes == 0)[0], self.idx)
        self.columns = np.c_[self.delta, changes > 0, changes]
        for name in RULES:
            pick = frozen[name]
            assert totals(rows, pick)["ref"] == self.reference["ref"]
            b = self.columns[self.start + pick].sum(0)
            assert np.all(b[:-2] == 0)
            self.edits[name] = b
        good, wrong, _ = slots(data["y"], data["original"])
        self.correct = good[self.row]
        self.bad = np.concatenate([z["options"] for z in rows])
        assert np.array_equal(self.bad[self.idx], wrong)
        assert self.correct.shape == self.bad.shape == (sum(sizes), 5)
        assert self.correct.min() >= 0 and self.correct.max() < 32
        assert self.bad.min() >= 0 and self.bad.max() < 32
        # First, collapse decisions with identical constraints within each row.
        vals, ids = np.unique(
            np.c_[self.row, self.columns], axis=0, return_inverse=True
        )
        self.ids = ids.ravel()
        self.k = len(vals)
        self.groups = vals[:, 0].astype(int)
        from scipy.sparse import vstack, csc_matrix

        blocks = csc_matrix(
            (np.ones(self.k), (self.groups, np.arange(self.k))), shape=(m, self.k)
        )
        self.sparse = vstack([blocks, csc_matrix(vals[:, 1:].T)], format="csc")

    def objective(self, rule, number):
        assert 0 <= number < 199
        rng = np.random.Generator(
            np.random.PCG64(
                np.random.SeedSequence(
                    [180401, TASKS.index(self.task), RULES.index(rule), number]
                )
            )
        )
        coeff = rng.integers(-1000000, 1000001, size=(self.m, 32, 32), dtype=np.int64)
        return coeff[self.row[:, None], self.correct, self.bad].sum(1)

    def collapse(self, z):
        vmax = np.full(self.k, -5000001, dtype=np.int64)
        np.maximum.at(vmax, self.ids, z)
        assert vmax.min() >= -5000000
        best = np.full(self.k, len(z), dtype=np.int64)
        candidates = np.flatnonzero(z == vmax[self.ids])
        np.minimum.at(best, self.ids[candidates], candidates)
        assert np.array_equal(z[best], vmax)
        return best, vmax

    def solve(self, rule, number, limits=(18, 90)):
        from scipy.optimize import milp, Bounds, LinearConstraint

        v = self.objective(rule, number)
        take, c = self.collapse(v)
        rhs = np.r_[np.ones(self.m), self.edits[rule]]
        status = []
        ans = dict(rule=rule, number=number, pick=None, status=status)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
            for limit in limits:
                fit = milp(
                    -c,
                    integrality=np.ones(self.k),
                    bounds=Bounds(0, 1),
                    constraints=LinearConstraint(self.sparse, rhs, rhs),
                    options=dict(threads=1, time_limit=float(limit), mip_rel_gap=0.001),
                )
                status.append(int(fit.status))
                if fit.x is None:
                    continue
                ix = np.rint(fit.x).astype(np.int64)
                assert np.max(abs(fit.x - ix)) < 1e-4
                assert np.array_equal(self.sparse @ ix, rhs)
                sel = take[np.flatnonzero(ix)]
                assert np.array_equal(self.row[sel], np.arange(self.m))
                ans.update(
                    pick=(sel - self.start).tolist(),
                    value=int(v[sel].sum()),
                    relative_gap=float(fit.mip_gap)
                    if np.isfinite(fit.mip_gap)
                    else None,
                )
                return ans
        return ans

    def verify(self, out):
        rule, number = out["rule"], out["number"]
        if out["pick"] is None:
            assert len(out["status"]) == 2 and not any(z == 0 for z in out["status"])
            return None
        pick = out["pick"]
        info = totals(self.rows, pick)
        assert info["ref"] == self.reference["ref"]
        assert [info["labels"], info["edits"]] == self.edits[rule][-2:].tolist()
        sel = self.start + pick
        assert np.array_equal(self.columns[sel].sum(0), self.edits[rule])
        v = self.objective(rule, number)
        take, _ = self.collapse(v)
        assert np.array_equal(sel, take[self.ids[sel]])
        assert int(v[sel].sum()) == out["value"]
        assert (self.bad[sel] != self.bad[self.idx]).sum() == info["edits"]
        return info
