"""Public recomputation of the Gemma-pair forecasts using only paired outcomes."""
import sys

import numpy as np
from forecast1234 import SQL, MODELS, G, LABELS, compute, cohort
from bxproof import ROOT, load

SEEDS = [119301, 119302, 119303]


def estimate(x, draw):
    good = np.isfinite(draw)
    # A small subgroup may have no observations in a resample of databases.
    # Count valid draws explicitly and condition its percentile interval on presence.
    assert good.mean() > .80
    return dict(mean=float(x*100), interval=(np.percentile(draw[good], [2.5, 97.5])*100).tolist(),
                defined=int(good.sum()))


class Sampler:
    """Database sizes give equal weight to each question. Reuse draws across all cells."""
    def __init__(self, groups, rng, weights):
        self.groups, self.codes = np.unique(groups, return_inverse=True)
        n = len(self.groups)
        self.freq = rng.multinomial(n, np.full(n, 1/n), size=len(weights))
        self.seeds = weights

    def values(self, data, mask=None):
        use = np.ones(len(self.codes), bool) if mask is None else np.asarray(mask, bool)
        seeds, pop = len(self.seeds[0]), len(self.codes)
        assert use.shape == (pop,) and use.any()
        stack = np.stack([np.broadcast_to(v, (seeds, pop)) for v in data.values()]).astype(float)
        assert np.isfinite(stack).all()
        index = self.codes[use]
        m = len(self.groups)
        sizes = self.freq @ np.bincount(index, minlength=m)
        raw = stack[:, :, use]
        totals = np.stack([np.bincount(index, weights=q, minlength=m) for q in raw.reshape(-1, len(index))])
        num = (self.freq @ totals.T).reshape(-1, len(data), seeds)
        mixed = np.sum(self.seeds[:, None]*num, axis=2)
        draw = np.divide(mixed, sizes[:, None], out=np.full_like(mixed, np.nan), where=sizes[:, None] > 0)
        out = {}
        for k, (name, row) in enumerate(zip(data, raw, strict=True)):
            out[name] = dict(**estimate(row.mean(), draw[:, k]), by_seed=(row.mean(1)*100).tolist())
        return out, dict(zip(data, draw.T, strict=True))


def contrast(F, L):
    assert F.shape == L.shape and F.ndim == 3 and F.shape[-1] == 2
    assert np.isin(F, (0, 1)).all() and np.isin(L, (0, 1)).all()
    h = (F[..., 0]-F[..., 1]-L[..., 0]+L[..., 1])*.5
    average = (F.sum(2)-L.sum(2))*.5
    np.testing.assert_array_equal(average+h, F[..., 0]-L[..., 0])
    np.testing.assert_array_equal(average-h, F[..., 1]-L[..., 1])
    return h, average


def evaluate(rows, b, mask, usable, policies, cell, sampler, both):
    f, l = rows["first"], rows["last"]
    F, L = f[..., 0].astype(float), l[..., 0].astype(float)
    h, average = contrast(F, L)
    strict, _ = contrast(f[..., 4].astype(float), l[..., 4].astype(float))
    by_arm, sensitivity = {}, {}
    for arm, series in rows.items():
        y = series[..., 0].astype(float)
        by_arm[arm] = sampler.values(dict(gemma_first=y[..., 0], gemma_last=y[..., 1],
                                   strict=series[..., 4].mean(2), switched=(y[..., 0] != y[..., 1]),
                                   valid=series[..., 3].mean(2), average=y.mean(2),
                                   gemma_exact=series[..., 1].mean(2), other_exact=series[..., 2].mean(2),
                                   cut=series[..., 6].mean(2)))[0]
    views = dict(conflict=mask, executable=mask & usable, gemma_only=mask & (b == 1),
                 other_only=mask & (b == -1))
    s_f = (F[..., 0]-F[..., 1])*b
    s_l = (L[..., 0]-L[..., 1])*b
    for name, selected in views.items():
        assert selected.sum() > 1
        fields = dict(D=h*b, strict=strict*b, first=s_f, last=s_l,
                      aligned=(s_f == 1) & (s_l == -1), opposite=(s_f == -1) & (s_l == 1),
                      any_switch=(s_f != 0) | (s_l != 0), absolute=np.abs(h))
        sensitivity[name] = dict(n=int(selected.sum()), **sampler.values(fields, selected)[0])
    subgroups = dict(gemma_only=views["gemma_only"], other_only=views["other_only"], missing=(b != 0) & ~mask,
                     both=both, neither=(b == 0) & ~both)
    assert (sum(subgroups.values()) == 1).all()
    slope = cell["calibration"]["slope"]
    baseline = cell["calibration"]["constant"]
    routes, raw = {}, {}
    for rule, z in policies.items():
        r, q = z*h, z*b
        parts = {"residual_"+k: v*(r-slope*q) for k, v in subgroups.items()}
        values = dict(H=r, average=average, designated_first=average+r, designated_last=average-r,
                      strict=z*strict, absolute=np.abs(h), changes=h != 0, signed_gap=q, residual=r-slope*q, **parts)
        stats, draws = sampler.values(values)
        assert np.isclose(sum(stats[k]["mean"] for k in parts), stats["residual"]["mean"])
        forecasts = dict(gap=slope*draws["signed_gap"], zero=np.zeros_like(draws["H"]),
                         copy=draws["signed_gap"], constant=np.full_like(draws["H"], baseline))
        saved = cell["predictions"][rule]
        expected = dict(gap=slope*q.mean(), zero=0., copy=q.mean(), constant=baseline)
        assert all(np.isclose(100*expected[k], saved[k]) for k in LABELS)
        loss = {k: np.abs(draws["H"]-forecasts[k]) for k in LABELS}
        exact = {k: abs(stats["H"]["mean"]-saved[k])/100 for k in LABELS}
        evaluations = {k: estimate(exact[k], loss[k]) for k in LABELS}
        routes[rule] = dict(observed=stats, predictions=saved, absolute_error=evaluations)
        raw[rule] = loss, exact
    return dict(arms=by_arm, comparisons=sensitivity, routes=routes), raw


def report(history, frozen, jobs, rep=10000):
    assert rep >= 1000 and frozen["cells"] == compute(history, frozen["shorter"])
    grid = {}
    for j, job in jobs.items():
        assert j == job["job"] != job["verifier"]
        model, _, arm = job["args"]
        seed = job["seed"]
        assert model in MODELS and arm in ("first", "last") and seed in SEEDS
        for env, part in job["outcomes"].items():
            for partner, item in part.items():
                key = "/".join((env, partner, model))
                data = grid.setdefault(key, {}).setdefault(arm, {})
                assert seed not in data
                data[seed] = np.asarray(item)
    assert grid
    seeds = sorted(next(iter(grid.values()))["first"])
    assert seeds == SEEDS[:len(seeds)] and len(seeds)
    rng = [np.random.default_rng(p) for p in np.random.SeedSequence(1234).spawn(3)]
    k = len(seeds)
    weights = rng[0].multinomial(k, np.full(k, 1/k), size=rep)/k
    samples = {env: Sampler(history["panels"][env]["groups"], gen, weights)
               for env, gen in zip(SQL, rng[1:], strict=True)}
    cells, arrays = {}, {}
    for key, arms in sorted(grid.items()):
        env, partner, model = key.split("/")
        forecast = frozen["cells"][key]
        b, paired, valid, order = cohort(history, frozen["shorter"], env, partner)
        both = (b == 0) & np.asarray(history["panels"][env]["proposals"][G]["correct"], bool)
        assert sorted(arms) == ["first", "last"]
        assert all(sorted(rows) == seeds for rows in arms.values())
        cases = {name: np.stack([rows[j] for j in seeds]) for name, rows in arms.items()}
        assert all(data.shape == (k, len(b), 2, 8) for data in cases.values())
        cells[key], arrays[key] = evaluate(cases, b, paired, valid, order, forecast, samples[env], both)
    full = seeds == SEEDS and set(cells) == set(frozen["cells"])
    comparisons = {}
    for name in ("fixed", "shorter", "valid"):
        draws = {label: np.mean([r[name][0][label] for r in arrays.values()], axis=0) for label in LABELS}
        errors = {label: np.mean([r[name][1][label] for r in arrays.values()]) for label in LABELS}
        summary = {label: estimate(errors[label], draws[label]) for label in LABELS}
        margins = {k: estimate(errors[k]-errors["gap"], draws[k]-draws["gap"])
                   for k in LABELS if k != "gap"}
        comparisons[name] = dict(mae=summary, baseline_minus_calibrated=margins)
    decisions = {}
    if full:
        routes = [value["routes"]["fixed"] for value in cells.values()]
        eq = [value for key, value in cells.items() if key.startswith("spider/qwen3/")]
        assert len(eq) == 2
        zero = [x["routes"]["fixed"]["observed"]["H"] for x in eq]
        effects = [x["comparisons"]["conflict"]["D"] for x in eq]
        gain = comparisons["fixed"]["mae"]
        correct = [v["predictions"]["gap"]*v["observed"]["H"]["mean"] > 0
                   for v in routes if v["predictions"]["gap"] != 0]
        assert len(correct) == 6
        point = all(abs(v["mean"]) <= 2 for v in zero)
        inside = all(max(map(abs, v["interval"])) <= 2 for v in zero)
        signed = all(v["interval"][0] > 0 for v in effects)
        best = all(gain["gap"]["mean"] < gain[k]["mean"] for k in LABELS if k != "gap")
        small = gain["gap"]["mean"] < 2
        decisions.update(conditional=signed, small_on_split=point, inside_margin=inside,
                         natural_tie=point and signed, best=best, correct_signs=all(correct), below_two=small,
                         forecast=all(correct) and best and small)
    return dict(seeds=seeds, draws=rep, full=full, cells=cells, comparisons=comparisons, decisions=decisions)


def test():
    rng = np.random.default_rng(87)
    groups = [3, 3, 0, 0, 1, 3, 2, 1]
    b = np.array([1, -1, 1, -1, 1, -1, 0, 0])
    bases = np.zeros((2, len(b), 2, 8))
    bases[:, :, 0, 0] = (b == 1)
    bases[:, :, 1, 0] = (b == -1)
    cases = dict(first=bases, last=bases[:, :, ::-1, :])
    sampler = Sampler(groups, rng, rng.multinomial(2, [.5, .5], size=2000)/2)
    forecast = dict(calibration=dict(slope=.9, constant=.1),
                    predictions=dict(fixed=dict(gap=0., copy=0., zero=0., constant=10.)))
    z, raw = evaluate(cases, b, b != 0, b != 0, dict(fixed=np.ones_like(b)), forecast, sampler,
                      np.zeros(len(b), bool))
    assert z["routes"]["fixed"]["observed"]["H"]["mean"] == 0
    assert z["comparisons"]["conflict"]["D"]["mean"] == 100
    assert z["routes"]["fixed"]["absolute_error"]["constant"]["mean"] == 10
    assert np.isclose(raw["fixed"][0]["copy"], 0).all()
    print("Forecast checks passed for equal solver means, maximal conditional sensitivity and nonuniform clusters.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        name = sys.argv[1]
        root = ROOT/"results/program"
        data = load(root/"1234"/(name+".json"))
        rebuilt = report(load(root/"1219/first.json"), load(root/"1234/forecasts.json"), data["runs"])
        assert all(data[k] == v for k, v in rebuilt.items())
        print("Recomputed all estimates, intervals and criteria for", name)
