"""Sharp attainable accuracy for common and personalized proposal order.

All calculations concern the recorded deterministic grades per writer. The
preference rule cannot see those grades, the reference or the other history.
"""

import numpy as np
from . import ROOT

PLAN = ROOT / "prereg/v4_shared_order.md"
DEFAULT = {
    ("qwen3", "o37"): 0,
    ("ms24", "o37"): 0,
    ("gemma412", "o37"): 0,
    ("phi14", "gr8"): 0,
    ("o37", "phi14"): 1,
    ("o332", "phi14"): 0,
}


def prefer(pair, signals):
    x, y = np.asarray(signals, int)
    assert x.shape == y.shape and x.ndim == 1 and np.isin([x, y], (0, 1)).all()
    prior = np.full(len(x), DEFAULT[tuple(pair)])
    flags = np.where(x > y, 0, np.where(y > x, 1, 0.5))
    return np.where(x == y, prior, flags).astype(int), prior, flags


def position(writer, order):
    y = writer.assisted.astype(int)
    assert y.shape[-1] == len(order) and np.isin(order, (0, 0.5, 1)).all()
    return y[:, 0] * (1 - order) + y[:, 1] * order


def ceilings(a, b):
    """Use the two assisted outcomes for a and b, without assuming pure selection."""
    x, y = a.assisted.astype(int), b.assisted.astype(int)
    assert x.shape == y.shape
    same = (x + y) / 2
    blind = same.max(1)
    adapt = (x.max(1) + y.max(1)) / 2
    opp = (x[:, 0] - x[:, 1]) * (y[:, 0] - y[:, 1]) == -1
    np.testing.assert_array_equal(adapt - blind, 0.5 * opp)
    return blind, adapt, opp


def compare(pair, support, labels, writers, sample):
    r, prior, flags = prefer(pair, support)
    f, l = writers["first"], writers["last"]
    left, right = np.asarray(labels, int)
    x, y = f.assisted.astype(int), l.assisted.astype(int)
    blind, adapt, opp = ceilings(f, l)
    prior_aware = lambda idx: (position(f, idx) + position(l, 1 - idx)) / 2
    h = prior_aware(r)
    preferred = position(f, r) + position(l, r)
    unpreferred = position(f, 1 - r) + position(l, 1 - r)
    fast = np.where(r, right, left)
    uniform = (x + y).mean(1) / 2
    d = dict(
        common=blind,
        personal=adapt,
        opposite=opp.astype(int),
        gap=adapt - blind,
        mixed=uniform,
        fixed_first=(x[:, 0] + y[:, 0]) / 2,
        fixed_last=(x[:, 1] + y[:, 1]) / 2,
        preferred_first=preferred / 2,
        preferred_last=unpreferred / 2,
        policy=h,
        policy_without_check=prior_aware(prior),
        check_only=prior_aware(flags),
        policy_mirror=prior_aware(1 - r),
        direct=np.broadcast_to(fast, h.shape),
        policy_vs_direct=h - fast,
        policy_vs_mixed=h - uniform,
        policy_vs_common=h - blind,
        policy_vs_personal=h - adapt,
        gain=np.maximum(h - blind, 0),
        loss=np.maximum(blind - h, 0),
        check_only_vs_common=prior_aware(flags) - blind,
        unscreened_vs_common=prior_aware(prior) - blind,
        vs_unaided=h - (f.solo.astype(int) + l.solo.astype(int)) / 2,
        history_first=position(f, r),
        history_last=position(l, 1 - r),
        stronger_wrong=np.broadcast_to((left != right) * (fast == 0), h.shape).astype(int),
        different_flags=np.broadcast_to(flags != 0.5, h.shape).astype(int),
    )
    for arm in ("base", "equal"):
        if arm not in writers:
            continue
        w = writers[arm]
        for key, z in [
            ("preferred_first", position(w, r)),
            ("preferred_last", position(w, 1 - r)),
            ("mixed", w.assisted.mean(1)),
        ]:
            d[arm + "_" + key] = np.broadcast_to(z, h.shape)
        d["vs_" + arm] = h - w.assisted.mean(1)
    np.testing.assert_array_equal(np.maximum(d["preferred_first"], d["preferred_last"]), blind)
    np.testing.assert_array_equal(h + d["policy_mirror"], 2 * uniform)
    np.testing.assert_array_equal(d["policy_vs_common"], d["gain"] - d["loss"])
    assert np.all(h <= adapt) and np.all(d["gain"] <= d["gap"])
    assert np.all((d["gain"] > 0) <= opp)
    z = f.solo.astype(int) * l.solo.astype(int)
    conflict = left != right
    for cat, mask in [("00", (left + right) == 0), ("11", (left + right) == 2), ("conflict", conflict)]:
        d["opposite_" + cat] = (opp * mask).astype(int)
        d["solo_opposite_" + cat] = d["opposite_" + cat] * z
        d["net_" + cat] = (h - blind) * mask
    for suffix, condition in [("aligned", x[:, 0] == left), ("opposed", x[:, 0] != left)]:
        d["opposite_" + suffix] = (opp * conflict * condition).astype(int)
        expected = sample["positive" if suffix == "aligned" else "reverse"]
        np.testing.assert_array_equal(d["opposite_" + suffix] * z, expected)
    np.testing.assert_array_equal(d["solo_opposite_conflict"], sample["positive"] + sample["reverse"])
    for k, ref in [("opposite", "opposite"), ("net", "policy_vs_common")]:
        np.testing.assert_array_equal(sum(d[k + "_" + s] for s in ("00", "11", "conflict")), d[ref])
    return d
