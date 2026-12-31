"""Heights attainable on a single HotpotQA EM item, conditional on frozen actions.

values(actions, y) returns question vectors. price(actions, y) decomposes
aggregate widths by successively requiring a common assignment. No IO.

All internal item endpoints count units of 1/36. Actions must come from
hotpot_law.fit. The caller authenticates the sealed actions before grading.
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from rank2 import hotpot_coord as co, hotpot_joint as joint, hotpot_law as law


MODULES = ("hotpot_envelope", *law.MODULES)
_TRIPLE = np.stack([joint._triple(pi).ravel() for pi in joint.PERMS])
_TERMS = ("low", "high", "span", "product", "high-product", "product-low")


def _upper(h):
    """3*T(D) in reading_general.md, m=3. Sorted lengths on last axis."""
    h = np.column_stack([h, np.zeros(len(h), dtype=int)])
    i = np.arange(4)
    return np.minimum(9, 2 * ((2 * i + h).min(1) + (i + 2 * h).min(1)))


def _pair(left, a, b, ya, yb, selected):
    """Recover an oriented binary Ferrers shape without opening raw scores.

    left[i,k,l] says incumbent mask k beats entrant mask l. a and b hold
    standalone winner slot IDs, ya and yb their EM outcomes, selected the
    observed grade grid. Flatten judge and question into the row dimension.
    """
    # Put the globally stronger cohort on the rows. It has at least three
    # rows beating every column, including the copies of its highest slot.
    swap = ~left.all(2).any(1)
    wins = np.where(swap[:, None, None], ~left.transpose(0, 2, 1), left)
    y = np.where(swap[:, None, None], selected.transpose(0, 2, 1), selected)
    fixed = wins.all(2)
    co._check((fixed.sum(1) >= 3).all(), "missing strongest slot")

    # The other side's strongest slot wins all three masks containing
    # it and maximizes cross wins. If two slots qualify they have identical
    # external comparisons by nesting, so either orientation convention works.
    slots = np.where(swap[:, None], a, b)
    marks = np.where(swap[:, None], ya, yb)
    copies = (slots[:, :, None] == slots[:, None, :]).sum(2)
    score = (~wins).sum(1)
    top = (copies == 3) & (score == score.max(1, keepdims=True))
    co._check(top.any(1).all(), "missing opposite top copies")
    idx = top.argmax(1)
    rows = np.arange(len(slots))
    anchor = slots == slots[rows, idx][:, None]
    co._check((anchor != anchor[:, co.COMPLEMENT]).all(), "invalid orientation")
    flip = marks[rows, idx].astype(bool)
    transformed = np.where(flip[:, None, None], 1 - y, y)
    # Opposite-top columns are zero in nonfixed rows. Zero fixed rows,
    # dropping three such rows and those columns, leaving a 3 x 3 shape.
    shape = transformed * ~fixed[:, :, None]
    co._check(not (shape * anchor[:, None, :]).any(), "opposite top did not cancel")
    h = np.sort(shape.sum(2), axis=1)[:, ::-1][:, :3]
    cols = np.sort(shape.sum(1), axis=1)[:, ::-1][:, :3]
    co._check(np.array_equal(cols, (h[:, :, None] > np.arange(3)).sum(1)),
              "success table is not Ferrers")
    constant = 6 * (transformed[:, :, 0] * fixed).sum(1)
    co._check(np.array_equal(constant + h.sum(1), transformed.sum((1, 2))),
              "wrong invariant contribution")
    low = constant + 9 - _upper(3 - h[:, ::-1])
    high = constant + _upper(h)
    return np.where(flip, 36 - high, low), np.where(flip, 36 - low, high)


def _cohort(left, ya, yb):
    """The twelve-copy prefix condition, using only cross-comparison ranks."""
    def positions(wins):
        # Earlier copies in this cohort plus opposite winners ranked higher.
        within = np.argsort(np.argsort(-wins, axis=1, kind="stable"), axis=1)
        return within + 6 - wins
    ra, rb = positions(left.sum(2)), positions((~left).sum(1))
    co._check(np.array_equal(ra[:, :, None] < rb[:, None, :], left),
              "not a common score order")
    ranks = np.column_stack([ra, rb])
    co._check((np.sort(ranks, axis=1) == np.arange(12)).all(), "inconsistent score ranks")
    order = np.argsort(ranks, axis=1)
    successes = np.take_along_axis(np.column_stack([ya, yb]), order, axis=1).cumsum(1)
    counts = (order < 6).cumsum(1)
    r = np.arange(1, 13)
    h = np.maximum(counts, r - counts)
    lo = np.maximum(0, (h + successes - r).max(1))
    hi = 6 - np.maximum(0, (h - successes).max(1))
    return 6 * lo, 6 * hi


def _validate(bounds, product):
    for k, previous, gap, span in (("pair", "cohort", 5, 9), ("triple", "pair", 3, 6)):
        lo, hi = bounds[k]
        a, b = bounds[previous]
        co._check(((0 <= a) & (a <= lo) & (lo <= product) & (product <= hi)
                   & (hi <= b) & (b <= 36) & (hi - lo <= span)
                   & (np.maximum(product - lo, hi - product) <= gap)).all(),
                  "inconsistent assignment bounds")


def _item(actions, grade, arm):
    n, j = len(grade), len(actions.tags)
    a = actions.inc[arm].reshape(-1, 6)
    b = actions.ent[arm].reshape(-1, 6)
    rows = np.tile(np.arange(n), j)[:, None]
    ya, yb = grade[rows, a], grade[rows, b]
    slots = actions.slots[arm].reshape(-1, 6, 6)
    left = slots < 8
    co._check(np.array_equal(slots, np.where(left, a[:, :, None], b[:, None, :])),
              "not a meeting of the isolated winners")
    cells = np.where(left, ya[:, :, None], yb[:, None, :])
    triple = cells.reshape(-1, 36) @ _TRIPLE.T
    bounds = dict(pair=_pair(left, a, b, ya, yb, cells),
                  cohort=_cohort(left, ya, yb), triple=(triple.min(1), triple.max(1)))
    _validate(bounds, cells.sum((1, 2)))
    return cells.reshape(j, n, 6, 6), {k: (lo.reshape(j, n), hi.reshape(j, n))
                                        for k, (lo, hi) in bounds.items()}


def _coverage(grade):
    """Absence of any correct slot in each cohort is a rectangle event."""
    n = len(grade)
    inc, ent, _ = co._winners(grade.reshape(n, 8, 2))
    ya, yb = co._get(grade, inc), co._get(grade, ent)
    cells = np.maximum(ya[:, :, None], yb[:, None, :])
    a, b = (1 - ya).sum(1), (1 - yb).sum(1)
    fixed = (a == 6) | (b == 6)
    co._check((fixed | ((a <= 3) & (b <= 3))).all(), "invalid failure event")
    product = 36 - a * b
    s = a + b
    upper = np.minimum(np.minimum(9, 6 * np.minimum(a, b)), 2 * s)
    intervals = dict(pair=(36 - upper, 36 - np.maximum(0, 6 * s - 27)),
                     triple=(36 - 3 * np.minimum(a, b), 36 - 3 * np.maximum(0, s - 3)),
                     cohort=(36 - 6 * np.minimum(a, b), 36 - 6 * np.maximum(0, s - 6)))
    bounds = {k: (np.where(fixed, product, x), np.where(fixed, product, z))
              for k, (x, z) in intervals.items()}
    _validate(bounds, product)
    return cells[None], {k: (x[None], z[None]) for k, (x, z) in bounds.items()}


def _blocks(actions, y):
    grade = law._rows(actions, y)
    for arm in law.ARMS:
        yield arm, *_item(actions, grade, arm)
    yield "coverage", *_coverage(grade)


def values(actions, y):
    """Per-item hindsight bounds, allowing separate assignments per judge.

    Keys family/arm/term, with optional /judge for q, r and e. Terms are low,
    high, span, product, high-product, product-low. Coverage is judge-free.
    Endpoints use per-item grades and are never achievable policy estimates
    without that information. Grade units in [0,1].
    """
    out = {}
    for arm, cells, bounds in _blocks(actions, y):
        ref = cells.sum((2, 3))
        for family, (lo, hi) in bounds.items():
            for key, v in zip(_TERMS, (lo, hi, hi - lo, ref, hi - ref, ref - lo)):
                name = f"{family}/{arm}/{key}"
                out[name] = v.sum(0) / (36 * len(cells))
                if arm != "coverage":
                    for tag, row in zip(actions.tags, v):
                        out[f"{name}/{tag}"] = row / 36.
    return out


def _means(cells):
    """Exact optimal levels for one table pooled over questions and judges."""
    j, n = cells.shape[:2]
    _, info = law._solve(cells.sum((0, 1)), n, j)
    d = info["objective_denominator"]
    return {family: tuple(Fraction(v[k], d) for k in ("low", "high"))
            for family, v in info["objective"].items()}


def price(actions, y):
    """Exact opportunity costs along a nested sequence, returned as JSON.

    item_judge: separate law per item and judge. judge: one per judge over
    all items. common: one law shared across both axes. history: actual
    low and high assignments fit on history R EM. History spans are signed.
    Keys of output are family/arm. Equal weight per question and judge.
    On Q, E and coverage, the final cost also includes transfer from R.
    This ordering isolates the value of distinct laws across questions
    first. It does not solve a pooled-judge LP separately on each question.
    """
    result = {}
    for arm, cells, bounds in _blocks(actions, y):
        j, n = cells.shape[:2]
        common = _means(cells)
        separate = [common] if j == 1 else [_means(cells[t:t + 1]) for t in range(j)]
        ref = Fraction(int(cells.sum()), 36 * j * n)
        counts = cells.sum((0, 1))
        hd = j * n * actions.receipt["fit"]["law_denominator"]
        for family, endpoints in bounds.items():
            levels = dict(
                item_judge=tuple(Fraction(int(x.sum()), 36 * j * n) for x in endpoints),
                judge=tuple(sum(z[family][k] for z in separate) / j for k in range(2)),
                common=common[family],
                history=tuple(Fraction(int((counts * actions.laws[family][k]).sum()), hd)
                              for k in ("low", "high")))
            costs = {}
            for key, before, after in (("share_questions", "item_judge", "judge"),
                                       ("share_judges", "judge", "common"),
                                       ("historical_fit", "common", "history")):
                a, b = levels[before], levels[after]
                low_cost, high_cost = b[0] - a[0], a[1] - b[1]
                co._check(min(low_cost, high_cost) >= 0, "nonnested price decomposition")
                costs[key] = dict(low=float(low_cost), high=float(high_cost),
                                  span=float(low_cost + high_cost))
            d = math.lcm(ref.denominator, *(v.denominator for row in levels.values() for v in row))
            result[family + "/" + arm] = dict(
                product=float(ref), costs=costs,
                levels={k: dict(low=float(a), high=float(b), span=float(b - a))
                        for k, (a, b) in levels.items()},
                denominator=str(d), product_numerator=str(int(d * ref)),
                numerators={k: [str(int(a * d)), str(int(b * d))] for k, (a, b) in levels.items()})
    return result
