"""Reply, forced-header and literal-copy measurements on paired conflicts."""

import numpy as np
from .cross_metrics import sampler


def components(scores, tags, copied, right):
    """Outcome arrays are seed by view by conflict. A tag indexes its proposal, -1 means missing."""
    assert scores.shape == tags.shape == copied.shape
    n, m, q = scores.shape
    assert m == 6 and right.shape == (q,) and np.isin(right, (0, 1)).all()
    assert np.isin(scores, (0, 1)).all() and np.isin(tags, (-1, 0, 1)).all()
    assert np.isin(copied, (-1, 0, 1)).all()
    assert (tags[:, 2:] == np.array([0, 1, 1, 0])[None, :, None]).all()
    r = right[None, None, :]

    def align(x):
        return np.where(r == 1, x[:, ::-1], x)

    free = align(scores[:, :2])
    first, last = scores[:, 2:4], scores[:, 4:]
    favorable = np.where(tags[:, 2:4] == r, first, last)
    unfavorable = np.where(tags[:, 2:4] == r, last, first)
    hit = align((tags[:, :2] == r).astype(float))
    has = tags[:, :2] != -1
    same = (tags[:, :2] == copied[:, :2]) & has
    right_copy = align((copied[:, :2] == r).astype(float))
    wrong_copy = align((copied[:, :2] == 1 - r).astype(float))
    values = dict(
        free=free.mean(1),
        passing_front=free[:, 0],
        passing_last=free[:, 1],
        gap=free[:, 0] - free[:, 1],
        tag_gap=hit[:, 0] - hit[:, 1],
        tagged=has.mean(1),
        tag_first=(tags[:, :2] == np.arange(2)[None, :, None]).mean(1),
        agree=same.mean(1),
        copies=(copied[:, :2] >= 0).mean(1),
        copies_correct=right_copy.mean(1),
        copies_error=wrong_copy.mean(1),
        copy_gap=right_copy[:, 0] - right_copy[:, 1],
        forced_pass=favorable.mean(1),
        forced_fail=unfavorable.mean(1),
        force_effect=(favorable - unfavorable).mean(1),
        forced_first=align(first)[:, 0] - align(first)[:, 1],
        forced_last=align(last)[:, 0] - align(last)[:, 1],
        force_copies=(tags[:, 2:] == copied[:, 2:]).mean(1),
    )
    assert all(a.shape == (n, q) for a in values.values())
    return values


def assigned(a, b):
    assert a.keys() == b.keys()
    results = {
        x: (a[x] - b[x]) / 2
        for x in ("gap", "tag_gap", "forced_first", "forced_last", "copy_gap")
    }
    results.update(
        {
            name: (a[name] + b[name]) / 2
            for name in (
                "free",
                "tagged",
                "agree",
                "force_effect",
                "copies",
                "force_copies",
            )
        }
    )
    results["tag_follow"] = (a["tag_first"] + b["tagged"] - b["tag_first"]) / 2
    results["controlled"] = (results["forced_first"] + results["forced_last"]) / 2
    results["uncontrolled_minus_controlled"] = results["gap"] - results["controlled"]
    return results


def interactions(series):
    lo, hi = series["4"], series["8"]
    results = {k: hi[k] - lo[k] for k in hi}
    results.update(
        independent=lo["gap"],
        linked=hi["gap"],
        tag_independent=lo["tag_gap"],
        tag_linked=hi["tag_gap"],
    )
    keys = sorted(series)
    for a, b in zip(keys, keys[1:]):
        results["change_" + a + b] = series[b]["gap"] - series[a]["gap"]
    return results


def pack(data, right, cluster, draws=10000):
    assert len(right) == len(cluster) and len(set(cluster)) >= 2
    metric = sampler(cluster, draws)
    grid = sorted(set(k[1] for k in data))
    by = {k: components(*inputs, right) for k, inputs in data.items()}
    pairs = {k: assigned(by["F" + k], by["L" + k]) for k in grid}
    diff = interactions(pairs)
    outcomes = {k: metric(v) for k, v in diff.items()}
    fits = {}
    for k, d in by.items():
        recall = {}
        for slot in (0, 1):
            mask = right == slot
            if mask.any():
                recall[str(slot)] = {
                    h: float(np.mean(d[h][:, mask]) * 100)
                    for h in (
                        "free",
                        "gap",
                        "forced_pass",
                        "forced_fail",
                        "copies_error",
                    )
                }
        fits[k] = dict(
            values={key: metric(vals) for key, vals in d.items()}, by_solver=recall
        )
    table = {
        k: {h: metric(v) for h, v in values.items()} for k, values in pairs.items()
    }

    def positive(tag):
        return (
            min(outcomes[tag]["per_seed"]) > 0 and outcomes[tag]["simultaneous6"][0] > 0
        )

    def negative(tag):
        return (
            max(outcomes[tag]["per_seed"]) < 0 and outcomes[tag]["simultaneous6"][1] < 0
        )

    n = len(outcomes["gap"]["per_seed"])
    primary = n == 3 and positive("gap")
    return dict(
        by_arm=fits,
        levels=table,
        changes=outcomes,
        size=len(right),
        seeds=n,
        passing=np.bincount(right, minlength=2).tolist(),
        clusters=len(np.unique(cluster)),
        primary=primary,
        reversal=primary and positive("linked") and negative("independent"),
        both_tags=n == 3 and positive("tag_independent") and positive("tag_linked"),
        shifts=n == 3 and positive("force_effect"),
        monotone=all(
            x["point"] >= 0 for k, x in outcomes.items() if k.startswith("change_")
        )
        if len(grid) == 5
        else None,
    )
