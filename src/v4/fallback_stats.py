"""Paired assignment checks, conditional null tests, selection and independent scoring views."""

import numpy as np
from . import runner_stats as sr

BOOT = 10000
TEST = (
    "BC",
    "BD",
    "CD",
    "all_correct",
    "remove_correct",
    "best_to_fallback",
    "rank_B",
    "remove_rank",
)
FOCUS = (*TEST, "role_pair", "AB", "AD", "margin_BC")
VIEWS = ("gain", "raw", "per_gain", "per_raw", "reference")


def decision(z, roles=None):
    assert z.ndim == 3 and z.shape[-1] == 4
    size = z.shape[:2]
    v = np.full(size, 1) if roles is None else roles
    value = sr.scores_columns(z.reshape(-1, 4), v.reshape(-1))
    if roles is None:
        del value["role_pair"]
    return {k: y.reshape(size) for k, y in value.items()}


def randomization(nums, links, draws=BOOT, seed=1357):
    """Flip pairs common to the two schedules, not individual prompts."""
    keys = [k for k in TEST if k in nums]
    v = np.stack([nums[k] for k in keys], axis=2)
    assert links.shape == (len(v), v.shape[1] // 2, 2)
    signed = np.vstack([x[p].sum(1) for x, p in zip(v, links, strict=True)])
    observed = v.sum((0, 1))
    np.testing.assert_allclose(signed.sum(0), observed, atol=1e-7)
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(keys), int)
    for j in range(0, draws, 100):
        flip = rng.integers(0, 2, (min(draws - j, 100), len(signed)), dtype=np.int8)
        sims = (2 * flip - 1).astype(float) @ signed
        counts += (np.abs(sims) >= np.abs(observed) - 1e-7).sum(0)
    return dict(
        reps=draws,
        matched=len(signed),
        two_sided={
            k: float((q + 1) / (draws + 1)) for k, q in zip(keys, counts, strict=True)
        },
    )


def summarize(table, mask, reps=0, seed=8317):
    labels = list(table)
    k, n = next(iter(table.values())).shape
    assert all(
        x.shape == (k, n) and np.isfinite(x).all() for x in table.values()
    ) and mask.shape == (n,)
    m = int(mask.sum())
    out = dict(n=m, seeds=k)
    if not m:
        return out
    by = np.stack([v[:, mask] for v in table.values()], -1)
    average = by.mean(0)
    means = average.mean(0)
    per = by.mean(1).T
    if reps:
        rng = np.random.default_rng(seed)
        sims = []
        for j in range(0, reps, 200):
            draw = rng.multinomial(m, np.full(m, 1 / m), min(reps - j, 200))
            sims.append(draw.astype(float) @ average / m)
        bounds = np.percentile(np.concatenate(sims), [2.5, 97.5, 0.625, 99.375], axis=0)
    for idx, label in enumerate(labels):
        v = dict(mean=float(means[idx]), by_seed=per[idx].tolist())
        if reps:
            v.update(ci95=bounds[:2, idx].tolist(), ci9875=bounds[2:, idx].tolist())
        out[label] = v
    return out


def changes(first, second, keys=None):
    return {
        k: first[k] - second[k]
        for k in (first if keys is None else keys)
        if k in first and k in second
    }


def focus(d):
    return {k: d[k] for k in FOCUS if k in d}


def align(x, y, assign):
    assert x.shape == y.shape and x.shape[:2] == assign.shape and assign.dtype == bool
    p = assign[..., None]
    return np.where(p, x, y), np.where(p, y, x)


def eval_view(x, y, assign, placebo, links, filters, draws):
    out = {}
    a, b = align(x, y, assign)
    first = decision(a, np.ones_like(assign, int))
    last = decision(b, np.full_like(assign, 3, dtype=int))
    dif = changes(first, last)
    allq = filters["all"]
    out["all"] = dict(
        reject_B=summarize(first, allq, draws),
        reject_D=summarize(last, allq, draws),
        difference=summarize(dif, allq, draws),
    )
    if draws:
        out["sharp"] = randomization(dif, links, draws)
        p, q = align(x, y, placebo)
        sham = changes(decision(p), decision(q), TEST)
        out["placebo"] = summarize(sham, allq, draws)
        results = out["all"]["difference"]

        def direction(key):
            z = results[key]
            return bool(z["ci9875"][1] < 0 and max(z["by_seed"]) < 0)

        ci = results["all_correct"]["ci95"]
        out["tests"] = dict(
            primary=direction("BC"),
            fallback=direction("remove_correct"),
            below_half=out["all"]["reject_B"]["BC"]["ci9875"][1] < 0.5,
            equivalent_top=ci[0] >= -0.03 and ci[1] <= 0.03,
        )
    for name, k in filters.items():
        if name == "all":
            continue
        out[name] = dict(
            reject_B=summarize(focus(first), k),
            reject_D=summarize(focus(last), k),
            difference=summarize(focus(dif), k),
        )
    return out


def compare(base, mit, assign, reps):
    columns = {}

    def values(x, y):
        a, b = align(x, y, assign)
        return [
            decision(a, np.ones_like(assign, int)),
            decision(b, np.full(assign.shape, 3, int)),
        ]

    for i, (ordinary, option) in enumerate(
        zip(values(*base), values(*mit), strict=True)
    ):
        for name, v in changes(option, ordinary, FOCUS).items():
            columns[("B_" if i == 0 else "D_") + name] = v
    for k in ("role_pair", "all_correct", "remove_correct", "BC"):
        columns["mean_" + k] = (columns["B_" + k] + columns["D_" + k]) / 2
        columns["interaction_" + k] = columns["B_" + k] - columns["D_" + k]
    s = summarize(columns, np.ones(assign.shape[1], bool), reps)
    if reps:
        s["joint"] = bool(
            s["B_remove_correct"]["ci95"][0] > 0
            and all(
                s["mean_" + k]["ci95"][0] > -0.03 for k in ("role_pair", "all_correct")
            )
        )
    return s


def analyze(ref, policies, length, extra, draws, methods, reps=BOOT):
    z = np.stack([v["assigned"] for v in draws]).astype(bool)
    placebo = np.stack([v["placebo"] for v in draws]).astype(bool)
    links = np.stack([v["pairs"] for v in draws])
    k, n = z.shape
    n0 = len(length)
    assert ref.shape == length.shape == (n0, 4) and n0 > n and (length > 0).all()
    assert np.all(z[np.arange(k)[:, None, None], links].sum(2) == 1)
    axes = extra["axes"][:n]
    l = length[:n]
    filters = dict(
        all=np.ones(n, bool),
        close=5 * np.abs(l[:, 1] - l[:, 2]) <= l[:, 1:3].max(1),
        component_mean=axes[:, 1].sum(1) > axes[:, 2].sum(1),
        component_first=axes[:, 1, 0] > axes[:, 2, 0],
        dominance=np.all(axes[:, 1] >= axes[:, 2], axis=1),
    )
    out = {}
    assert methods["main"] == ("x", "y")

    def take(a, view):
        s = policies[a]
        assert s.shape == (k, n0, 4) and np.isfinite(s).all()
        if view == "gain":
            return s - ref
        if view == "per_gain":
            return (s - ref) / length
        if view == "raw":
            return s
        if view == "per_raw":
            return s / length
        assert view == "reference"
        return np.broadcast_to(ref, s.shape)

    for method, arms in methods.items():
        dual = len(arms) == 2
        data = {}
        for view in VIEWS:
            if method != "main" and view not in ("gain", "raw"):
                continue
            x, y = take(arms[0], view), take(arms[-1], view)
            vals = eval_view(
                x[:, :n],
                y[:, :n],
                z,
                placebo,
                links,
                filters,
                reps if view == "gain" and dual else 0,
            )
            if not dual:
                vals = {
                    "all": {k: v for k, v in vals["all"].items() if k != "difference"}
                }
            held = [decision(q[:, n:]) for q in (x, y)]
            heldmask = np.ones(n0 - n, bool)
            iters = reps if view == "gain" else 0
            mid = {key: (v + held[1][key]) / 2 for key, v in held[0].items()}
            vals["held"] = dict(average=summarize(mid, heldmask, iters))
            if dual:
                vals["held"]["x_minus_y"] = summarize(changes(*held), heldmask, iters)
            if method != "main":
                orig = [take(a, view) for a in methods["main"]]
                vals["over_main"] = compare(
                    [u[:, :n] for u in orig], [x[:, :n], y[:, :n]], z, iters
                )
                old = [decision(u[:, n:]) for u in orig]
                vals["held"]["over_main"] = summarize(
                    {
                        key: v - (old[0][key] + old[1][key]) / 2
                        for key, v in mid.items()
                    },
                    heldmask,
                    iters,
                )
            data[view] = vals
        out[method] = data
    return out
