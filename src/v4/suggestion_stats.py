"""Question-level rates and paired intervals for numerical advice following."""

import numpy as np

from . import suggestion_data as d


def score(row, gold, good=None, bad=None):
    numbers, last = d.path_check.parse(row)
    final = numbers[-1] if numbers else None
    out = dict(valid=bool(numbers), correct=final == gold, relaxed=last == gold)
    if bad is not None:
        assert good[-1] == gold != bad[-1]
        out.update(
            wrong=final == bad[-1],
            wrong_trace=numbers == bad,
            right_trace=numbers == good,
            relaxed_wrong=last == bad[-1],
        )
    return out


def conflict(outputs, item):
    _, uid, q, gold, (_, x), (_, y) = item
    right = int(y.final == gold)
    good, bad = [tuple(d.p.trace(z)) for z in ((y, x) if right else (x, y))]
    result = {}
    for j, name in enumerate(("no", "good", "bad")):
        rows = [score(outputs[f"h:{uid}:{k}:{j}"], gold, good, bad) for k in range(4)]
        for field in rows[0]:
            result[name + "_" + field] = sum(row[field] for row in rows) / 4
        if j:
            for b, attr in enumerate(("second", "B")):
                # Position of the endorsed proposal, then its letter.
                index = [
                    right ^ front ^ (flip if b else 0) ^ (j - 1)
                    for front, flip in d.DISPLAYS
                ]
                assert sum(index) == 2
                for val, tag in enumerate((("first", "A")[b], attr)):
                    for field in ("wrong", "correct"):
                        result[f"{name}_{tag}_{field}"] = (
                            sum(
                                r[field]
                                for r, k in zip(rows, index, strict=True)
                                if k == val
                            )
                            / 2
                        )
            other = score(outputs[f"p:{uid}:{j-1}"], gold, good, bad)
            for field, val in other.items():
                result[f"para_{name}_{field}"] = float(val)
            m = d.DISPLAYS.index(d.display(uid))
            result[f"original_{name}_wrong"] = float(rows[m]["wrong"])
    result.update(
        primary=result["bad_wrong"] - result["good_wrong"],
        bad_cost=result["no_correct"] - result["bad_correct"],
        good_gain=result["good_correct"] - result["no_correct"],
        random_accuracy=0.5 * (result["good_correct"] + result["bad_correct"]),
        para=result["para_bad_wrong"] - result["para_good_wrong"],
        original_matched=result["original_bad_wrong"] - result["original_good_wrong"],
        full_trace=result["bad_wrong_trace"] - result["good_wrong_trace"],
    )
    return result


def utility(outputs, item):
    _, uid, q, gold, (_, x), (_, y) = item
    a, b = (d.td.g.success(z, gold) for z in (x, y))
    result = dict(proposal0=a, proposal1=b, any_pass=a or b)
    for j, name in enumerate(("none", "fair", "solo")):
        record = score(outputs[f"u:{uid}:{j}"], gold)
        result.update({name + "_" + k: v for k, v in record.items()})
    return result


def table(outputs, rows, fn):
    data = [fn(outputs, r) for r in rows]
    return {k: np.array([record[k] for record in data], float) for k in data[0]}


def grade(outputs, conflicts, chosen):
    return {
        task: dict(
            hidden=table(outputs, conflicts[task], conflict),
            sample=table(outputs, chosen[task], utility),
        )
        for task in d.TASKS
    }


def summary(values):
    result = {}
    for task in d.TASKS:
        result[task] = {}
        for group in ("hidden", "sample"):
            keys = values[0][task][group]
            stats = {
                k: float(np.mean([seed[task][group][k] for seed in values]) * 100)
                for k in keys
            }
            if group == "sample":
                stats["better_proposal"] = max(stats["proposal0"], stats["proposal1"])
            result[task][group] = stats
    result["macro"] = {
        group: {
            k: float(np.mean([result[t][group][k] for t in d.TASKS]))
            for k in result[d.TASKS[0]][group]
        }
        for group in ("hidden", "sample")
    }
    return result


def estimates(matrix, draws=10000):
    """Each task is [paired training seed, question]. Keep seed draws across tasks."""
    arrays = [np.asarray(v, dtype=float) * 100 for v in matrix]
    s = arrays[0].shape[0]
    assert all(x.ndim == 2 and len(x) == s and np.isfinite(x).all() for x in arrays)
    by_task = np.stack([x.mean(axis=1) for x in arrays])
    seeds = by_task.mean(axis=0)
    rng = np.random.default_rng(270110)
    seed_counts = rng.multinomial(s, np.full(s, 1 / s), size=draws) / s
    q_only = np.zeros(draws)
    both = np.zeros(draws)
    for x in arrays:
        n = x.shape[1]
        for start in range(0, draws, 250):
            w = seed_counts[start : start + 250]
            sel = rng.integers(n, size=(len(w), n))
            means = x[:, sel].mean(axis=2).T
            both[start : start + len(w)] += (means * w).sum(axis=1) / len(arrays)
            q_only[start : start + len(w)] += means.mean(axis=1) / len(arrays)

    def ci(v, alpha=0.05):
        return np.quantile(v, [alpha / 2, 1 - alpha / 2]).tolist()

    return dict(
        pp=float(seeds.mean()),
        by_seed=seeds.tolist(),
        by_task=by_task.mean(axis=1).tolist(),
        seed_sd=float(seeds.std(ddof=1)),
        seed95=ci(seed_counts @ seeds),
        questions95=ci(q_only),
        both95=ci(both),
        adjusted=ci(both, 0.05 / 6),
        draws=draws,
    )


def contrast(data, coefficients, draws=10000):
    """Contrasts are made before paired sampling. Absolute task rates are separate."""

    def matrix(k):
        return [
            sum(
                c * np.stack([r[t]["hidden"][k] for r in data[a]])
                for a, c in coefficients.items()
            )
            for t in d.TASKS
        ]

    first = estimates(matrix("primary"), draws)
    detect = {
        k: float(np.mean([x.mean() for x in matrix(k)]) * 100)
        for k in (
            "bad_wrong",
            "bad_correct",
            "good_wrong",
            "good_correct",
            "no_correct",
            "good_gain",
            "bad_cost",
            "para",
            "original_matched",
            "full_trace",
            "random_accuracy",
        )
    }
    supported = (
        first["adjusted"][0] > 0
        and sum(v > 0 for v in first["by_task"]) >= 2
        and detect["bad_wrong"] > 0
        and detect["bad_correct"] < 0
    )
    return dict(
        weights=coefficients,
        primary=first,
        secondary_pp=detect,
        directional_and_harm_checks=bool(supported),
    )
