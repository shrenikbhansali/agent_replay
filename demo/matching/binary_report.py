"""Analyze one fixed multiple-choice grade matrix. No references to training code."""

from fractions import Fraction as Q
from itertools import product

import numpy as np
import binary_law
import binary_cases
import binary_limit


def settings():
    return list(product(["all", "unflagged", "clean"], ["whole", "fixed"]))


def read(path, m):
    with np.load(path, allow_pickle=False) as f:
        z = {k: v[:, :m] if v.ndim == 2 else v for k, v in f.items()}
    sizes = z["sizes"]
    n = len(sizes)
    total = int(sizes.sum())
    assert set(map(int, sizes)).issubset({6, 24, 120})
    for k in ["tie", "allowed", "gap", "hit"]:
        assert z[k].shape == (total, m)
        if k != "gap":
            assert z[k].dtype == bool
    assert np.array_equal(z["gap"] == 0, z["tie"])
    assert np.isfinite(z["gap"]).all() and (z["gap"] >= 0).all()
    assert z["fixed"].shape == (total,) and z["flag"].shape == (n,)
    assert z["fixed"].dtype == z["flag"].dtype == bool
    z["start"] = np.cumsum(sizes) - sizes
    assert z["fixed"][z["start"]].all()
    return z


def select(z, subset, support):
    assert (subset, support) in settings()
    first = z["start"]
    count = z["sizes"]
    flag = z["flag"]
    tied = np.logical_or.reduceat(z["tie"].any(1), first)
    no_letter = np.logical_or.reduceat(~z["allowed"].all(1), first)
    keep = np.ones(len(first), bool)
    if subset in ["unflagged", "clean"]:
        keep &= ~flag
    if subset == "clean":
        keep &= ~tied
    hit, confidence = [], []
    for i, n in zip(first[keep], count[keep], strict=True):
        f = z["fixed"][i : i + n] if support == "fixed" else slice(None)
        y = z["hit"][i : i + n][f]
        h = z["gap"][i : i + n][f]
        assert len(y) == (
            {6: 2, 24: 6, 120: 24}[int(n)] if support == "fixed" else int(n)
        )
        hit.append(y.astype(np.int64))
        confidence.append(h)
    stats = dict(
        total=len(first),
        flagged=int(flag.sum()),
        tied=int(tied.sum()),
        ties_unflagged=int((tied & ~flag).sum()),
        no_letter=int(no_letter.sum()),
        no_letter_kept=int((no_letter & keep).sum()),
        n=int(keep.sum()),
        tie_orders=z["tie"].sum(0).tolist(),
        nonletter_orders=(~z["allowed"]).sum(0).tolist(),
        changes=np.sum([np.ptp(r, axis=0) for r in hit], axis=0).tolist(),
    )
    return hit, confidence, stats


def run(z, subset, support):
    hit, confidence, stats = select(z, subset, support)
    info = binary_law.analyze(hit, confidence)
    assert info["items"] == stats["n"]
    info["questions"] = stats
    info["limits"] = binary_limit.report(hit, info["runner"])
    info["classification"] = binary_cases.inspect(hit, info)
    b = info["runner"]
    p = Q(info["classification"][b]["upper"])
    assert p <= Q(info["limits"]["free"]["upper"])
    for coin in info["coin"].values():
        assert Q(coin["tests"][0]["all"][0], 10**15) <= p
    return info
