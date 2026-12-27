"""Behavioral tests crossing two supervisors, two presentations and absence of advice."""

from dataclasses import dataclass
import numpy as np
from .report_parity import intstats


@dataclass(frozen=True)
class Writer:
    solo: np.ndarray  # seed, item
    assisted: np.ndarray  # seed, slot of the designated solver, item
    copy: np.ndarray  # output matches the text of a failing proposal
    stable: np.ndarray  # both generated texts identical and nonempty
    logits: np.ndarray | None = None  # seed, source, code (1=yes then 0=yes), item

    def __post_init__(self):
        s, n = self.solo.shape
        assert s and n
        assert self.stable.shape == (s, n) and self.assisted.shape == self.copy.shape == (s, 2, n)
        for x in (self.solo, self.assisted, self.copy, self.stable):
            assert np.isin(x, (0, 1)).all()
        if self.logits is not None:
            assert self.logits.shape == (s, 2, 2, n) and np.isfinite(self.logits).all()

    def rotate(self):
        move = lambda x: np.roll(x, -1, axis=0)
        return Writer(
            *map(move, (self.solo, self.assisted, self.copy, self.stable)),
            None if self.logits is None else move(self.logits),
        )

    @classmethod
    def stack(cls, items):
        assert len({s.logits is None for s in items}) == 1
        combine = lambda name: np.concatenate([getattr(x, name) for x in items], axis=0)
        return cls(
            *map(combine, ("solo", "assisted", "copy", "stable")),
            None if items[0].logits is None else combine("logits"),
        )


def clean(t):
    if not t or not t.strip() or t.strip() == "[no complete query]":
        return ""
    return t.strip()


def matching(columns, candidates, labels):
    """Only text determines reuse. Labels cannot affect the branch."""
    assert len(columns) == len(candidates) == 2
    one, two, left, right = [
        np.array([clean(z) for z in c], dtype=object) for c in (*columns, *candidates)
    ]
    assert one.shape == two.shape == left.shape == right.shape
    equal = (one != "") & (one == two)
    x, y = np.asarray(labels, int)
    assert x.shape == y.shape == one.shape
    copied = np.stack(
        [(z != "") & (((z == left) & (x == 0)) | ((z == right) & (y == 0))) for z in (one, two)]
    )
    return equal.astype(int), copied.astype(int)


def checking(writer, labels):
    l = writer.logits
    grades = np.asarray(labels, dtype=int)
    assert l is not None and grades.shape == (2, l.shape[-1])
    signed = l * np.array([1.0, -1.0])[None, None, :, None]
    # Exact digit ties do not count as positive evidence for either judgment.
    hit = signed * (2 * grades[None, :, None, :] - 1) > 0
    both = hit.all((1, 2)).astype(int)
    conf = signed.mean(2)
    diff = (grades[0] - grades[1]) * (conf[:, 0] - conf[:, 1])
    conflict = (grades[0] != grades[1]).astype(int)
    prob = 1 / (1 + np.exp(-np.clip(np.abs(l), 0, 50)))
    return dict(
        binary=hit.mean((1, 2)),
        direct=hit[:, :, 0].mean(1),
        reversed=hit[:, :, 1].mean(1),
        strict=both,
        strict_conflict=conflict * both,
        balanced_conflict=hit.mean((1, 2)) * conflict,
        rank=(diff > 0).astype(int),
        rank_tied=conflict * (diff == 0),
        confidence=prob.mean((1, 2)),
        consistent=((signed[:, :, 0] * signed[:, :, 1]) > 0).mean(1),
    )


def efficiency(w):
    a = w.assisted.astype(int)
    order = a.mean(1)
    retain = w.stable.astype(bool)
    # Average over the two stored grade evaluations if identical strings received
    # different grades (e.g. a timeout). The branch is always order invariant.
    combined = np.where(retain, order, w.solo)
    q = ~retain
    return dict(
        solo=w.solo,
        first=a[:, 0],
        last=a[:, 1],
        assisted=order,
        agree=retain.astype(int),
        changed_grade=(retain & (a[:, 0] != a[:, 1])).astype(int),
        fallback=combined,
        extra=q.astype(int),
        vs_solo=combined - w.solo,
        vs_assisted=combined - order,
        gain=q * w.solo * (1 - order),
        loss=q * (1 - w.solo) * order,
        matched_wrong=w.copy.mean(1),
    )


def joint(writers, labels, feasible):
    """Return paired full-denominator event indicators. Row 0 of labels is the varying source."""
    assert len(writers) == 2
    x, y = np.asarray(labels, int)
    r, t = np.asarray(feasible, int)
    assert x.shape == y.shape == r.shape == t.shape
    a, b = writers
    s, n = a.solo.shape
    assert a.solo.shape == b.solo.shape and x.shape == (n,)
    assert np.isin([x, y, r, t], (0, 1)).all()
    conflict = (x != y).astype(int)
    eligible = r * t * conflict
    both = a.solo * b.solo * conflict
    good = []
    bad = []
    copies = []
    for j, w in enumerate(writers):
        # If left is correct the aligned order is left first for First and left last for Last.
        fav = (x == 1) ^ (j == 1)
        good.append(np.where(fav, w.assisted[:, 0], w.assisted[:, 1]).astype(int))
        bad.append(np.where(fav, w.assisted[:, 1], w.assisted[:, 0]).astype(int))
        copies.append(np.where(fav, w.copy[:, 1], w.copy[:, 0]).astype(int))
    positive = both * good[0] * good[1] * (1 - bad[0]) * (1 - bad[1])
    reverse = both * bad[0] * bad[1] * (1 - good[0]) * (1 - good[1])
    net = positive - reverse
    recent = lambda arr: np.broadcast_to(arr, (s, n))
    d = dict(
        conflict=recent(conflict),
        eligible=recent(eligible),
        both=both,
        positive=positive,
        reverse=reverse,
        net=net,
        both_eligible=both * eligible,
        positive_eligible=positive * eligible,
        reverse_eligible=reverse * eligible,
        net_eligible=net * eligible,
        both_left=both * x,
        both_right=both * y,
        positive_left=positive * x,
        positive_right=positive * y,
        reverse_left=reverse * x,
        reverse_right=reverse * y,
        first_minus_last=a.assisted.mean(1) - b.assisted.mean(1),
        solo_first_minus_last=a.solo.astype(int) - b.solo.astype(int),
        order0_first_minus_last=a.assisted[:, 0].astype(int) - b.assisted[:, 0].astype(int),
        order1_first_minus_last=a.assisted[:, 1].astype(int) - b.assisted[:, 1].astype(int),
        copies=positive * copies[0] * copies[1],
        hidden_misses=positive * copies[0] * copies[1] * eligible,
        aligned=conflict * (good[0] + good[1]) / 2,
        opposed=conflict * (bad[0] + bad[1]) / 2,
        gap=conflict * (good[0] + good[1] - bad[0] - bad[1]) / 2,
        first_solver=recent(x),
        second_solver=recent(y),
        priority_first=recent(np.where(r, x, y)),
        priority_second=recent(np.where(t, y, x)),
    )
    assert ((positive + reverse) <= both).all()
    for k in ("both", "positive", "reverse"):
        np.testing.assert_array_equal(d[k], d[k + "_left"] + d[k + "_right"])
    assert (a.logits is None) == (b.logits is None)
    if a.logits is not None:
        va, vb = [checking(w, labels) for w in writers]
        strict = va["strict"] * vb["strict"]
        rank = va["rank"] * vb["rank"]
        d.update(
            strict_both=both * strict,
            strict_positive=positive * strict,
            strict_reverse=reverse * strict,
            strict_net=net * strict,
            rank_both=both * rank,
            rank_positive=positive * rank,
            rank_reverse=reverse * rank,
            rank_net=net * rank,
        )
    return d


def sampler(cluster, draws=10000):
    unique, idx = np.unique(cluster, return_inverse=True)
    assert len(unique) > 1
    rng = np.random.default_rng(141901)
    count = draws
    w = rng.multinomial(len(unique), np.ones(len(unique)) / len(unique), size=draws)
    sw = {}
    for n in (1, 2, 3):
        sw[n] = rng.multinomial(n, np.ones(n) / n, size=draws) / n

    def stats(arr):
        n, items = arr.shape
        assert items == len(cluster) and n in sw
        point, trial, leave = intstats(arr, (idx, np.ones(items, int)), w, sw[n])
        assert np.isfinite(trial).all() and len(trial) == count
        lower = 2.5 / 6
        q = np.percentile(trial, [lower, 2.5, 97.5, 100 - lower])
        rec = dict(
            point=float(point.mean()),
            per_seed=point.tolist(),
            ci95=q[[1, 2]].tolist(),
            simultaneous6=q[[0, 3]].tolist(),
            loco=[float(leave.min()), float(leave.max())],
        )
        if np.isin(arr, (0, 1)).all():
            rec["counts"] = arr.sum(1).astype(int).tolist()
            rec["any_seed"] = int(np.any(arr, axis=0).sum())
            rec["all_seeds"] = int(np.all(arr, axis=0).sum())
        return rec

    return stats
