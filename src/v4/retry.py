"""Measure monotone solver improvements and the outcomes of composing them.

Only feasibility flags are observable at inference. A held-out test or
comparison against a reference enters this file as a final outcome only.
"""

import argparse
from itertools import permutations
import numpy as np
from tiebench import save_json
from . import REPORT
from .published import panel, MODELS
from .banks import load_panel

CORE = ("gr8", "qwen3", "o37", "ms24", "phi14", "o332")


def compare(p, r, b, vp, vr, vb):
    # Columns are ground truth for P,R,B then their cheap feasibility flags.
    for ok, flag in ((p, vp), (r, vr), (b, vb)):
        assert np.isin(flag, [0, 1]).all() and np.isin(ok, [0, 1]).all() and np.all(ok <= flag)
    changed = (1 - vp) * vr
    pre = np.where(vp, p, b)
    solo = p + changed * r
    post = np.where(changed, r, pre)
    keep = np.where((1 - vp) * (1 - vb), r, pre)
    gained = changed * r * (1 - b)
    lost = changed * b * (1 - r)
    assert np.array_equal(post - pre, gained - lost)
    assert np.all(solo >= p) and np.all(keep >= pre)
    # Direct full-system calls count a final backup call after an invalid retry.
    return dict(
        p=p,
        r=r,
        b=b,
        valid=vp,
        changed=changed,
        solved=solo,
        solo=solo - p,
        pre=pre,
        hidden=post,
        exposed=keep,
        benefit=gained,
        cost=lost,
        delta=post - pre,
        safe=keep - pre,
        already=changed * r * b,
        calls_old=2 - vp,
        calls_hidden=2 - vp + (1 - vp) * (1 - vr),
        calls_exposed=2 - vp + (1 - vp) * (1 - vb),
    )


def summarize(d, cluster):
    m = {k: int(v.sum()) for k, v in d.items()}
    groups, index = np.unique(cluster, return_inverse=True)
    n = len(cluster)
    leave = (m["delta"] - np.bincount(index, d["delta"])) / (n - np.bincount(index))
    m["leave_one_out_pp"] = (100 * np.array([min(leave), max(leave)])).tolist()
    m["competitive"] = int(m["pre"] > max(m["p"], m["r"], m["b"]))
    m["outrank"] = int(m["b"] <= min(m["p"], m["r"]))
    assert len(groups) >= 2
    return m


def fitted(p, names):
    # Cross-fitted priority ranks and an audit trail of the assignments.
    old = np.stack([p.ok[m] for m in names])
    valid = np.stack([p.signal[m] for m in names])
    n = len(p.rows)
    rank = np.zeros((3, n), int)
    audit = {}
    for j, g in enumerate(np.unique(p.cluster)):
        mask = p.cluster == g
        top = np.argsort(-old[:, ~mask].sum(1), kind="stable")[:3]
        rank[:, mask] = top[:, None]
        audit[j] = dict(n=int(mask.sum()), rank=[names[i] for i in top])
    result = {}
    for order in [(0, 2, 1), (0, 1, 2)]:
        data = [np.take_along_axis(row, rank[list(order)], axis=0) for row in (old, valid)]
        result["".join(map(str, order))] = summarize(compare(*data[0], *data[1]), p.cluster)
    return dict(folds=audit, order=result)


def distribution(rows):
    def stats(q):
        return dict(
            n=len(q),
            improved=sum(v["solo"] > 0 for v in q),
            harms=sum(v["delta"] < 0 for v in q),
            gains=sum(v["delta"] > 0 for v in q),
            unchanged=sum(v["delta"] == 0 for v in q),
            stricter=sum(v["delta"] < 0 and v["solo"] > 0 for v in q),
            robust=sum(v["leave_one_out_pp"][1] < 0 and v["solo"] > 0 for v in q),
            bounds=[min((v[k] for v in q), default=None) for k in ("solo", "delta")]
            + [max((v[k] for v in q), default=None) for k in ("solo", "delta")],
        )

    return {
        k: stats([v for v in rows if k == "all" or v[k]]) for k in ("all", "outrank", "competitive")
    }


def study(tag, p, names=None):
    names = sorted(p.ok if names is None else names)
    runs = {}
    for role in permutations(names, 3):
        arrays = [src[m] for src in (p.ok, p.signal) for m in role]
        runs["-".join(role)] = summarize(compare(*arrays), p.cluster)
    detail = distribution(list(runs.values()))
    cv = fitted(p, names)
    print(
        tag,
        len(p.rows),
        [(k, v["n"], v["stricter"], v["robust"]) for k, v in detail.items()],
        [(v["solo"], v["delta"], v["safe"]) for v in cv["order"].values()],
    )
    return dict(n=len(p.rows), models=names, hashes=p.hashes, stats=detail, cv=cv, table=runs)


def main(mode):
    out = {}
    if mode == "screen":
        for t in ("bird", "lcb"):
            p = load_panel(t)
            out[t] = study(t, p)
            if set(p.ok) != set(CORE):
                out[t + "_core"] = study(t + "_core", p, CORE)
            else:
                out[t + "_core"] = out[t]
    else:
        names = (
            list(MODELS)
            if mode == "public"
            else list(MODELS) + ["gr8", "phi14", "ms24", "o332", "q314"]
        )
        for t in ("spider", "bird"):
            for grade in ("success", "strict"):
                tag = f"{t}_{grade}"
                out[tag] = study(tag, panel(t, names, grade))
    save_json(REPORT / "retry" / f"{mode}.json", out, overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["screen", "public", "expanded"])
    main(parser.parse_args().mode)
