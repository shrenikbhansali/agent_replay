"""Retrospective score perturbations shared by rendered input (HELM NQ).

Only main() reads authenticated experiment inputs. Numerical helpers use
columns in historical priority order and no archive routines. All comparisons
of real interval endpoints use exact dyadic arithmetic on the supplied floats.

For a fixed judge perturb each distinct rendered token sequence once, adding
any real value in [-r,r] to its scalar. Both widths use this one score and
fixed historical tie priority. The target is D = grade(all) - grade(short),
or D(CE) - D(CQ), on closed-book answers with the frozen order. Judges are
distinct functions even if their internal reference indices happen to agree.
The historical fit stays fixed. Other suites and history impose no constraints
on the objective. A common input in CE and CQ gets the smaller of the two caps.

The outer range enforces duplicate consistency within a row and condition,
then lets different rows or conditions vary a shared token independently.
The inner range fixes any such token at its nominal score. Its endpoints are
attainable together across rows for each individual objective. Equality of
corresponding inner and outer endpoints certifies sharpness, also under any
positive reweighting. Different objectives need not have a common optimizer.

Additional comparators are independent slots with historical tie priority,
and the same within-row token collapse allowing any priority among *distinct*
tokens on a row, consistent across widths. The legacy calculation permits
both independent slots and arbitrary consistent priority. None of these is
a model of random scoring noise or a refit of a historical decision.
"""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


ARMS = ("cq", "ce")
MODES = ("outer", "inner", "slot_fixed", "token_free_ties", "slot_free_ties")


def _limits(lower, upper, grades, cut, *, fixed):
    """Exact nested D extrema for independent intervals in priority order.

    At a width with maximum lower endpoint L, a slot is reachable if its
    upper endpoint exceeds L, or equals L and no earlier slot has lower
    endpoint L. Without fixed priorities every equality is allowed.

    Every reachable outside winner j combines with every reachable shortlist
    winner i. Raise j to its upper endpoint, leave other outsiders low. Under
    fixed priority j must strictly exceed the shortlist's maximum lower
    endpoint. Set i at that lower maximum, or just above it when i must beat
    earlier ties, still below j. All other shortlist scores can be low.
    With arbitrary priority, choose the order j, i, others and allow equality.
    An attainable full winner inside the shortlist yields zero.
    """
    def winners(size):
        top = max(lower[:size])
        first = lower.index(top) if fixed else size
        return [j for j in range(size) if upper[j] > top or
                (upper[j] == top and j <= first)]

    short = [grades[j] for j in winners(cut)]
    long = winners(len(grades))
    entrants = [grades[j] for j in long if j >= cut]
    if not entrants:
        return 0., 0.
    low = min(entrants) - max(short)
    high = max(entrants) - min(short)
    if long[0] < cut:
        low, high = min(low, 0.), max(high, 0.)
    return low, high


def _summary(ids, first, y, x, width):
    n, t = y.shape
    flat = ids.reshape(-1)
    size = int(flat.max()) + 1
    cells = np.bincount(ids[first], minlength=size)
    shared = cells > 1
    both = np.bincount(ids[:n].ravel(), minlength=size) > 0
    both &= np.bincount(ids[n:].ravel(), minlength=size) > 0
    # Count question indices separately from question x condition cells.
    questions = np.tile(np.arange(n), 2)
    seen = np.unique(ids.astype(np.int64)*n + questions[:, None])
    across = np.bincount(seen//n, minlength=size) > 1
    assert np.array_equal(shared, both | across)
    stats = dict(unique_tokens=size, cross_cell_tokens=int(shared.sum()),
                 cross_question_tokens=int(across.sum()),
                 cross_condition_tokens=int(both.sum()),
                 cross_cells=int(shared[ids].any(1).sum()),
                 cross_questions=int(shared[ids].reshape(2, n, t).any((0, 2)).sum()))
    for j, arm in enumerate(ARMS):
        a = slice(j*n, (j+1)*n)
        z, unique, raw = ids[a], first[a], x[a]
        old = (z[:, width:, None] == z[:, None, :width]).any(2)
        mixed = (z[:, :, None] == z[:, None, :]) & (y[:, :, None] != y[:, None, :])
        r = dict(questions=n, slots=n*t, distinct=int(len(np.unique(z))),
                 repeated_slots=int((~unique).sum()),
                 rows_with_duplicates=int((~unique).any(1).sum()),
                 duplicate_entrant_slots_matching_short=int(old.sum()),
                 rows_with_duplicate_entrant_matching_short=int(old.any(1).sum()),
                 rows_with_inconsistent_duplicate_grades=int(mixed.any((1, 2)).sum()),
                 cross_rows=int(shared[z].any(1).sum()))
        for name, k in (("short", width), ("all", t)):
            tied = raw[:, :k] == raw[:, :k].max(1, keepdims=True)
            r[name+"_top_slot_ties"] = int((tied.sum(1) > 1).sum())
            r[name+"_top_distinct_token_ties"] = int(((tied & unique[:, :k]).sum(1) > 1).sum())
        stats[arm] = r
    return shared, both, stats


def _rows(intervals):
    """Return endpoint vectors by arm and by signed passage interaction."""
    q, e = np.split(np.asarray(intervals, dtype=float), 2, axis=0)
    return dict(cq_lo=q[:, 0], cq_hi=q[:, 1], ce_lo=e[:, 0], ce_hi=e[:, 1],
                **{"ce-cq_lo": e[:, 0] - q[:, 1], "ce-cq_hi": e[:, 1] - q[:, 0]})


class Shared:
    """One judge's two aligned n x t arrays of scores and integer token IDs.

    scores and refs are dictionaries keyed by cq and ce. y is the shared
    grade matrix. All three inputs already use the same historical priority.
    Repeated IDs must have identical scores. If their grades differ, only
    the earliest historical slot with this ID can ever win.
    """

    def __init__(self, scores, refs, y, width=4):
        y = np.asarray(y, dtype=float)
        if (y.ndim != 2 or y.shape[0] == 0 or not 0 < width < y.shape[1]
                or not isinstance(width, (int, np.integer)) or isinstance(width, bool)
                or not np.isfinite(y).all() or not ((y >= 0) & (y <= 1)).all()):
            raise ValueError("expected a nonempty bounded grade matrix and nested widths")
        if set(scores) != set(ARMS) or set(refs) != set(ARMS):
            raise ValueError("expected the cq and ce arms")
        if any(np.shape(x) != y.shape for x in [*scores.values(), *refs.values()]):
            raise ValueError("scores, references and grades must align")
        x = np.vstack([scores[k] for k in ARMS]).astype(float)
        keys = np.vstack([refs[k] for k in ARMS])
        if not np.isfinite(x).all() or keys.dtype.kind not in "iu" or (keys < 0).any():
            raise ValueError("expected finite scores and nonnegative integer token references")
        _, first_ix, inv = np.unique(keys.ravel(), return_index=True, return_inverse=True)
        ids = inv.reshape(x.shape)
        unique_x = x.ravel()[first_ix]
        if not np.array_equal(unique_x[ids], x):
            raise ValueError("a rendered token input has inconsistent scores")
        n, t = y.shape
        positions = np.arange(t)
        same = ids[:, :, None] == ids[:, None, :]
        first = ~(same & (positions[:, None] > positions[None, :])).any(axis=2)
        shared, both, self.diagnostics = _summary(ids, first, y, x, width)
        self.shared = shared.tolist()
        self.arms = np.where(both, 2, first_ix // (n*t)).tolist()
        self.width = int(width)
        self.sites = []
        for i, row in enumerate(ids):
            pick = np.flatnonzero(first[i])
            self.sites.append((int(i >= n), row.tolist(), y[i % n].tolist(),
                               pick.tolist(), int((pick < width).sum())))
        self.center = [float(v).as_integer_ratio() for v in unique_x]
        self.scale = max(d for _, d in self.center)

    def solve(self, radius):
        """Return mode -> endpoint -> n-vector in grade units, inclusive boxes.

        radius is a nonnegative scalar or mapping with cq and ce caps.
        """
        r = [float(radius[k] if isinstance(radius, Mapping) else radius) for k in ARMS]
        if not np.isfinite(r).all() or min(r) < 0:
            raise ValueError("need finite nonnegative radii")
        fractions = [v.as_integer_ratio() for v in r]
        scale = max(self.scale, *(d for _, d in fractions))
        # Denominators of binary floating point values are powers of two.
        # Score +/- radius never gets rounded before an equality comparison.
        cap = [v*(scale//d) for v, d in fractions]
        cap.append(min(cap))
        center = [v*(scale//d) for v, d in self.center]
        radius_id = [cap[j] for j in self.arms]
        lower = [v - c for v, c in zip(center, radius_id)]
        upper = [v + c for v, c in zip(center, radius_id)]
        endpoints = {k: [] for k in MODES}
        for arm, row, grades, first, cut in self.sites:
            slotlo = [center[j]-cap[arm] for j in row]
            slothi = [center[j]+cap[arm] for j in row]
            for mode in ("slot_fixed", "slot_free_ties"):
                endpoints[mode].append(_limits(slotlo, slothi, grades, self.width,
                                               fixed=mode == "slot_fixed"))
            # Collapse exactly those later slots with the same token sequence.
            # This includes entrants duplicating a member of the shortlist.
            ids = [row[p] for p in first]
            g = [grades[p] for p in first]
            a, b = [lower[j] for j in ids], [upper[j] for j in ids]
            outer = _limits(a, b, g, cut, fixed=True)
            endpoints["outer"].append(outer)
            endpoints["token_free_ties"].append(_limits(a, b, g, cut, fixed=False))
            if any(self.shared[j] for j in ids):
                for p, j in enumerate(ids):
                    if self.shared[j]:
                        a[p] = b[p] = center[j]
                inner = _limits(a, b, g, cut, fixed=True)
            else:
                inner = outer
            endpoints["inner"].append(inner)
        result = {m: _rows(v) for m, v in endpoints.items()}
        for narrow, wide in (("inner", "outer"), ("outer", "slot_fixed"),
                             ("outer", "token_free_ties"), ("slot_fixed", "slot_free_ties"),
                             ("token_free_ties", "slot_free_ties")):
            for key, v in result[narrow].items():
                z = result[wide][key]
                assert np.all(v >= z if key.endswith("_lo") else v <= z)
        return result


def _references(p, f, b, lock, seq, selected, tag):
    """Use the authenticated post-truncation, per-judge cache references."""
    bank, report = p.enc.read(tag)
    n = len(selected)
    assert report["rows"] == n and bank["ref"].shape == (len(p.SUITES)*n, len(seq))
    offsets = bank["offset"]
    assert (offsets[0] == 0 and offsets[-1] == len(bank["tokens"])
            and (np.diff(offsets) > 0).all())
    assert np.array_equal(np.unique(bank["ref"]), np.arange(len(offsets)-1))
    # Verify that identical physical token sequences cannot have different
    # references. A digest collision would conservatively abort this audit.
    unique = {sha256(memoryview(bank["tokens"][i:j])).digest()
              for i, j in zip(offsets, offsets[1:])}
    assert len(unique) == len(offsets)-1 == report["token"]["unique"]
    rows = p.enc.rows(bank, n)
    assert list(rows) == report["order"]
    scores, refs, train = {}, {}, []
    for k in ARMS:
        mapped = bank["ref"][rows[k]]
        refs[k] = mapped[~selected][:, seq]
        train.append(mapped[selected].ravel())
        x = b.scores[k][tag]
        ids = f.winners(seq, x)
        assert f.token(ids) == lock["actions"][k]["actions"][tag]
        scores[k] = x[:, seq]
        for width in (4, len(seq)):
            assert np.array_equal(ids[:, width-1], seq[scores[k][:, :width].argmax(1)])
    test = np.unique(np.concatenate([v.ravel() for v in refs.values()]))
    other = np.concatenate([bank["ref"][rows[k]].ravel() for k in p.SUITES if k not in ARMS])
    extra = dict(authenticated_sequences=len(unique),
                 shared_with_cq_ce_history=int(len(np.intersect1d(test, np.concatenate(train)))),
                 shared_with_other_suites=int(len(np.intersect1d(test, other))))
    return scores, refs, extra


def _mean(results):
    return {m: {k: np.mean([r[m][k] for r in results], axis=0)
                for k in results[0][m]} for m in MODES}


def _status(solutions):
    """Count row and judge endpoints, preserving exactness separately by target."""
    status = {}
    for name in solutions[0]["outer"]:
        inner = np.stack([s["inner"][name] for s in solutions])
        outer = np.stack([s["outer"][name] for s in solutions])
        slot = np.stack([s["slot_fixed"][name] for s in solutions])
        old = np.stack([s["slot_free_ties"][name] for s in solutions])
        status[name] = dict(
            certified_sharp=bool(np.array_equal(inner, outer)),
            unsettled_judge_rows=int((inner != outer).sum()),
            tightened_vs_independent_fixed=int((outer != slot).sum()),
            tightened_vs_original=int((outer != old).sum()))
    return status


def _diff(a, b):
    return max(abs(a[k] - b[k]) for k in ("point", "lower", "upper"))


def main():
    if not __debug__:
        raise RuntimeError("authentication needs enabled assertions")
    from rank2 import helm_panel as p, helm_assess as h, helm_fit as f, nq_sensitivity as old
    from rank2.acquire import ROOT, sha
    from rank2.decision import save

    paths = {name: ROOT/"rank2/evidence"/(name+".json")
             for name in ("helm_agree", "helm_assessment", "nq_sensitivity")}
    pins = {k: sha(v) for k, v in paths.items()}
    auth, study, reference = (json.loads(v.read_bytes()) for v in paths.values())
    assert reference["assessment"] == auth["assessment"] == pins["helm_assessment"]
    assert sha(p.LOCK) == auth["forecast"] == reference["forecast"] == study["forecast"]
    assert sha(Path(old.__file__)) == reference["code"]
    assert h.SEED == reference["seed"] and h.DRAWS == reference["draws"]
    _, b, digest, lock = p.assess()
    assert digest == auth["forecast"] and study["assessment"] == b.signature()
    enrollment, metadata = p.e.enrollment()
    selected = np.asarray(metadata["select"])
    assert selected.dtype.kind == "b"
    assert np.array_equal(np.asarray(metadata["indices"])[~selected], b.index)
    assert enrollment["suites"]["cq"]["rows"] == len(selected)
    seq = np.array(lock["selection"]["c"]["order"])
    assert sorted(seq) == list(range(31)) and len(p.DIRECT) == 3
    y = b.y["c"][:, seq]
    banks, scores, caps = {}, {}, {}
    for tag in p.DIRECT:
        x, ids, meta = _references(p, f, b, lock, seq, selected, tag)
        banks[tag] = Shared(x, ids, y)
        banks[tag].diagnostics.update(meta)
        scores[tag] = x
        facts = json.loads(p.s.report(tag).read_bytes())["cells"]
        caps[tag] = {k: facts[k]["parity"]["max_abs"] for k in ARMS}
        assert all(caps[tag][k] == reference["caps"][tag][k] for k in ARMS)
    w, draws = h.weights(b.groups)
    estimates = {m: {} for m in MODES}
    status = {}
    radius_list = [(str(r), r) for r in old.RADII] + [("native_max", caps)]
    assert set(dict(radius_list)) == set(reference["ranges"])
    max_error = 0.
    for name, radius in radius_list:
        models = []
        for tag, bank in banks.items():
            rad = radius[tag] if isinstance(radius, dict) else radius
            rows = bank.solve(rad)
            for k in ARMS:
                cap = rad[k] if isinstance(rad, dict) else rad
                original = old.range_d(scores[tag][k], y, cap)
                for key, values in zip(("_lo", "_hi"), original):
                    assert np.array_equal(rows["slot_free_ties"][k+key], values)
            models.append(rows)
        status[name] = _status(models)
        for mode, endpoints in _mean(models).items():
            estimates[mode][name] = h.columns(endpoints, w, draws)
        for key, estimate in estimates["slot_free_ties"][name].items():
            max_error = max(max_error, _diff(estimate, reference["ranges"][name][key]))
    assert max_error < 1.e-9
    evaluated = study["metrics"][p.METRIC]
    nominal = {"cq": evaluated["all"]["cq/direct/D"], "ce": evaluated["all"]["ce/direct/D"],
               "ce-cq": evaluated["primary"]["lm_interaction"]}
    base_error = max(_diff(nominal[arm], estimates["outer"]["0.0"][arm+suffix])
                     for arm in nominal for suffix in ("_lo", "_hi"))
    assert base_error < 1.e-9
    assert all(sha(pth) == pins[k] for k, pth in paths.items())
    assert sha(p.LOCK) == digest and p.pins() == lock["pins"]
    report = dict(job=os.environ["SLURM_JOB_ID"], code=sha(Path(__file__)), pins=pins,
                  original_code=reference["code"], forecast=digest, seed=h.SEED, draws=h.DRAWS,
                  rows=len(y), groups=len(set(b.groups)), caps=caps,
                  baseline=nominal, baseline_max_error=base_error, original_max_error=max_error,
                  diagnostics={t: v.diagnostics for t, v in banks.items()}, status=status,
                  all_endpoints_certified_sharp=all(z["certified_sharp"] for d in status.values()
                                                     for z in d.values()),
                  ranges=estimates["outer"], feasible=estimates["inner"],
                  independent_fixed=estimates["slot_fixed"],
                  token_free_ties=estimates["token_free_ties"],
                  original=estimates["slot_free_ties"],
                  scope="Closed CQ/CE direct-judge mean, A minus S in percentage points. "
                        "Fixed priority. One real perturbation per judge and rendered token sequence. "
                        "Ranges relax links across question-condition cells. Feasible freezes those "
                        "links. Equality certifies sharpness per endpoint. Free ties are comparators. "
                        "Native maxima are diagnostics, not guaranteed score-error bounds. "
                        "Intervals are paired reweighting summaries for each endpoint separately.")
    save(Path(os.environ["RANK_PRIVATE"])/"nq_shared.json", report)
    print("PASS NQ shared score audit", len(radius_list), "radii, all sharp:",
          report["all_endpoints_certified_sharp"])


if __name__ == "__main__":
    main()
