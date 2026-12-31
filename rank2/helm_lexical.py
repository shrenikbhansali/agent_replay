"""Exploratory HELM checks for one fixed judge and answer bank.

Rows are questions, columns are original generators. All returned vectors
have one entry per row. No fitting, text processing, aggregation or I/O.
See prereg/rank2_helm_lexical.md for notation and the sharpness argument.
"""
from __future__ import annotations

import hashlib

import numpy as np


def actions(order, q, e, support, width=4) -> dict[str, np.ndarray]:
    """Commit winners as original column indices, without any assessment grades.

    order is a highest-first permutation. q and e are finite real [n,t] scores
    (higher wins), support is a boolean [n,t] array, e.g. helm_controls.flags
    with the true passages. 1 <= width < t. S is the first width systems,
    T the remainder and A the full field. For qe_a, Q nominates each side's
    winner and E picks between them. Exact ties go to historical priority.

    supported_q_* and unsupported_q_* choose Q's best in the indicated class,
    falling back to the same menu's unconstrained Q winner for an empty class.
    Thus the pair of returned indices always covers exactly the class leaders,
    possibly with a duplicate.
    """
    order, q, e, support = map(np.asarray, (order, q, e, support))
    if q.ndim != 2 or not q.shape[0] or e.shape != q.shape:
        raise ValueError("q and e must have the same nonempty n by t shape")
    if any(z.dtype.kind not in "iuf" or not np.isfinite(z).all() for z in (q, e)):
        raise ValueError("q and e must be finite real scores")
    n, t = q.shape
    if (order.shape != (t,) or order.dtype.kind not in "iu" or
            not np.array_equal(np.sort(order), np.arange(t))):
        raise ValueError("order must permute original column indices")
    if (isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer))
            or not 1 <= width < t):
        raise ValueError("width must be an integer leaving both S and T nonempty")
    if support.shape != q.shape or support.dtype.kind != "b":
        raise ValueError("support must be a boolean array aligned with q")

    order = order.astype(np.intp, copy=False)
    rows = np.arange(n)
    s, tail = order[:width], order[width:]
    a = {}
    for nom, z in (("q", q), ("e", e)):
        head = a[nom + "_s"] = s[z[:, s].argmax(axis=1)]
        challenger = a[nom + "_t"] = tail[z[:, tail].argmax(axis=1)]
        for judge, score in (("q", q), ("e", e)):
            key = nom + "_a" if nom == judge else nom + judge + "_a"
            wins = score[rows, challenger] > score[rows, head]
            a[key] = np.where(wins, challenger, head)

    # Stable ascending sort on reversed priority, then reverse both orders.
    # This preserves exact ties and avoids negating unsigned integers.
    for menu, group in (("s", s), ("a", order)):
        rev = group[::-1]
        ranked = rev[np.argsort(q[:, rev], axis=1, kind="stable")[:, ::-1]]
        mask = support[rows[:, None], ranked]
        for tag, keep in (("supported", mask), ("unsupported", ~mask)):
            # argmax on an all-False row is zero, the ordinary Q winner.
            a[f"{tag}_q_{menu}"] = ranked[rows, keep.argmax(axis=1)]
    return a


def fingerprints(order, q, e, support, width=4) -> dict[str, str]:
    """SHA-256 per grade-free action vector, in input row order as little-endian int64.

    Record row order, generator identities and width alongside these digests.
    """
    return {key: hashlib.sha256(choice.astype("<i8", copy=False).tobytes()).hexdigest()
            for key, choice in actions(order, q, e, support, width).items()}


def diagnostics(order, q, e, support, y, width=4) -> dict[str, np.ndarray]:
    """Return unweighted row outcomes, indicators and signed differences as floats.

    y is a binary [n,t] array in the same original column order. Each action
    key now gives its realized grade. d_rj uses r's shortlist winner as the
    comparator when j chooses between r's two finalists. contest_r varies
    the deciding judge input at fixed nominations, finalists_j varies the
    nominations at fixed deciding input. opportunity_* are joint contributions
    on the original denominator. The sharp bounds allow any row-specific
    interleaving preserving Q's within-class total orders.
    """
    a = actions(order, q, e, support, width)
    order, y = np.asarray(order), np.asarray(y)
    if (y.shape != np.shape(q) or y.dtype.kind not in "biuf"
            or not ((y == 0) | (y == 1)).all()):
        raise ValueError("y must contain binary grades aligned with q")
    y = y.astype(float, copy=False)
    rows = np.arange(len(y))
    out = {key: y[rows, choice] for key, choice in a.items()}
    for rj, winner in (("qq", "q_a"), ("qe", "qe_a"), ("eq", "eq_a"), ("ee", "e_a")):
        head = rj[0] + "_s"
        out["d_" + rj] = out[winner] - out[head]
        out["outsider_" + rj] = (a[winner] != a[head]).astype(float)

    qq, qe, eq, ee = (out["d_" + pair] for pair in ("qq", "qe", "eq", "ee"))
    supported = out["supported_q_a"] - out["supported_q_s"]
    out.update(
        interaction=ee - qq,
        contest_q=qe - qq, contest_e=ee - eq,
        finalists_q=eq - qq, finalists_e=ee - qe,
        a_e_minus_q=out["e_a"] - out["q_a"],
        s_e_minus_q=out["e_s"] - out["q_s"],
        e_a_minus_q_s=out["e_a"] - out["q_s"],
        e_a_minus_h=out["e_a"] - y[:, order[0]],
        d_supported_q=supported,
        d_e_minus_supported_q=ee - supported,
        e_a_minus_supported_q=out["e_a"] - out["supported_q_a"],
    )

    in_s = np.zeros(len(order), dtype=bool)
    in_s[order[:width]] = True
    possible = (~y[:, in_s].any(axis=1) & y[:, ~in_s].any(axis=1)).astype(float)
    out.update(opportunity=possible, opportunity_q=possible * qq,
               opportunity_e=possible * ee, opportunity_delta=possible * (ee - qq))

    # Each A leader that belongs to S forces no switch. Each outside A
    # leader can be paired with either S leader in a single interleaving.
    for menu in ("s", "a"):
        u, v = "supported_q_" + menu, "unsupported_q_" + menu
        out["outside_leaders_" + menu] = (
            (a["e_" + menu] != a[u]) & (a["e_" + menu] != a[v])
        ).astype(float)
        out["ceiling_" + menu] = np.maximum(out[u], out[v])
        out["floor_" + menu] = np.minimum(out[u], out[v])
    delta = out["e_a"] - out["ceiling_a"]
    out.update(e_a_minus_ceiling=delta, beyond_a=np.maximum(delta, 0),
               missed_a=np.maximum(-delta, 0))
    leaders = ("supported_q_a", "unsupported_q_a")
    lo = np.minimum.reduce([np.where(in_s[a[k]], 0., out[k] - out["ceiling_s"]) for k in leaders])
    hi = np.maximum.reduce([np.where(in_s[a[k]], 0., out[k] - out["floor_s"]) for k in leaders])
    out.update(d_lo=lo, d_hi=hi, interaction_lo=lo - qq, interaction_hi=hi - qq,
               d_e_minus_hi=ee - hi)
    return out
