"""Exploratory audit of top ties and human rating scales on frozen WMT26/MIST25 actions.

See identity_raters.md. Only --self-test runs on synthetic data. The actual
audit requires the three verified primary locks and the published summaries.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from rank2.mt_inference import interval

RADII = (0., .05, .10, 1/6, 1.)


def bounds(y, c, radius):
    """Sharp columnwise bounds on sum_j c_j f(y_j), fixed endpoint monotone f.

    Group by unique grades first. At each integration height v, the possible
    first grade with f(y) >= v ranges from i to j inclusive. Both endpoints
    move right as v increases. The leftmost extremizing cut also moves right,
    so these pointwise extrema really are attained by monotone maps.
    """
    assert 0 <= radius <= 1 and y.ndim == 1 and c.ndim == 2 and len(c) == len(y)
    assert y.min() >= 0 and y.max() <= 1
    levels, ix = np.unique(np.r_[y, 0., 1.], return_inverse=True)
    mass = np.zeros((len(levels), c.shape[1]))
    np.add.at(mass, ix[:-2], c)
    tails = np.cumsum(mass[::-1], axis=0)[::-1]
    lo, hi = np.maximum(0., levels-radius), np.minimum(1., levels+radius)
    hi[0] = 0.
    lo[-1] = 1.
    v = np.unique(np.r_[lo, hi])
    i, j = [np.searchsorted(b, v[1:]) for b in (hi, lo)]
    assert np.all((1 <= i) & (i <= j) & (j < len(levels)))
    # Range minima and maxima using two overlapping power-of-two blocks.
    t = np.stack([tails, -tails], axis=2)
    width = j-i+1
    z = np.empty((len(i), c.shape[1], 2))
    k = 1
    while k <= width.max():
        use = (k <= width) & (width < 2*k)
        z[use] = np.minimum(t[i[use]], t[j[use]-k+1])
        t = np.minimum(t[:-k], t[k:])
        k *= 2
    return np.einsum("n,njk->jk", np.diff(v), z) * [1., -1.]


def scales(y, rater, c, radii=RADII):
    """One common transformation per panel or one per panel-rater pair."""
    assert y.shape == rater.shape == (len(c),)
    assert np.max(abs(c.sum(0))) < 1.e-9
    point = y @ c
    fixed = np.stack([bounds(y, c, r) for r in radii])
    free = np.zeros_like(fixed)
    shifts = np.zeros(c.shape[1])
    for name in np.unique(rater):
        mask = rater == name
        a, b = y[mask], c[mask]
        free += np.stack([bounds(a, b, r) for r in radii])
        shifts += abs(b.sum(0))
    assert radii[0] == 0
    for block in (fixed, free):
        assert np.max(abs(block[0]-point[:, None])) < 1.e-8
        assert np.max(np.diff(block, axis=0)*[1., -1.]) < 1.e-8
    assert np.max((free-fixed)*[1., -1.]) < 1.e-8
    return fixed, free, shifts/100.


def align(table, ratings):
    """Unpack repeated judgments without changing the mean within a slot."""
    slot = {s: j for j, s in enumerate(table.systems)}
    assert set(table.ids) == set(ratings)
    row, col, grade, people = [], [], [], []
    for i, item in enumerate(table.ids):
        for s, value, name in ratings[item]:
            assert s in slot and 0 <= value <= 1 and name
            row.append(i)
            col.append(slot[s])
            grade.append(value)
            people.append(name)
    i, j, y, r = map(np.asarray, (row, col, grade, people))
    counts = np.zeros_like(table.y, dtype=int)
    total = np.zeros_like(table.y, dtype=float)
    np.add.at(counts, (i, j), 1)
    np.add.at(total, (i, j), y)
    assert counts.min() >= 1 and np.max(abs(total/counts-table.y)) < 1.e-12
    if table.task != "w26":
        assert counts.max() == 1 and len(set(people)) <= 3
        assert all(len(set(r[i == k])) == 1 for k in range(len(table.ids)))
    return i, j, y, r, counts[i, j]


def events(pairs, source):
    """Return only linked assessment annotations. Never serialize rater or item keys."""
    from rank2.identity_verify import proof
    proof()
    out = {k: defaultdict(list) for k in pairs}
    if source == "w26":
        from rank2.identity_screens import extract
        from rank2.w26_stage import good
        lookup = extract(pairs)
        for key, (_, b) in pairs.items():
            for item, screens in lookup[key, 1].items():
                for screen in screens:
                    for system, value in screen["task2_pred"].items():
                        if system in b.systems and good(value):
                            sid = screen["annotator_id"]
                            assert sid is not None
                            out[key][item].append((system, float(value)/100, str(sid)))
    else:
        assert source == "mist"
        from rank2.mist_enroll import CACHE, PRIMARY, sources
        from rank2.mist_stage import ALIASES
        from rank2.identity_data import hid
        _, _, index = sources()
        keep = {k: set(b.ids) for k, (_, b) in pairs.items()}
        for task, rubric in PRIMARY.items():
            rows = json.loads((CACHE/f"data/humeval/{task}.json").read_bytes(),
                              parse_int=str, parse_float=str, parse_constant=str)
            assert len(rows) == len(index[task])
            for raw, item in zip(rows, index[task]):
                lang, system = raw["language"], item["system"]
                assert lang == item["language"]
                panel = f"mist/{task}/{lang}"
                key = hid(item["item_id"])
                if key not in keep[panel]:
                    continue
                if task == "oeg":
                    assert raw["doc_id"] == item["group"] and raw["system"] == system
                    system = ALIASES.get(system, system)
                    annotation = raw
                else:
                    assert raw["taskid"] == item["item_id"] and raw["model"] == system
                    annotation = raw["rating"]
                assert annotation["rater"] is not None
                out[panel][key].append((system, (float(annotation[rubric])-1)/6,
                                        str(annotation["rater"])))
    return out


def contrasts(hscore, pscore, oscore, mist):
    """E keeps H whenever H maximizes the raw judge, T uses full history order."""
    from rank2.mt_eval import top
    h, p, o = (top(z) for z in (hscore, pscore, oscore))
    assert (h > 0).sum() == len(h)
    best = p > 0
    inc = (best & (h > 0)).any(1)
    e = np.where(inc[:, None], h, p)
    t = top(np.where(best, hscore, -np.inf))
    assert (t > 0).sum() == len(t) and np.array_equal(t[inc], h[inc])
    ties = best.sum(1)
    switch = 1-(p*h).sum(1)
    avoidable = switch*inc
    assert np.allclose(switch, avoidable + (~inc))
    rates = dict(top_size=ties, tied=ties > 1, switch=switch, forced=~inc,
                 avoidable=avoidable, replacement_tied=(~inc) & (ties > 1))
    effect = {"H-P": h-p, "O-P": o-p, "O-H": o-h, "E-P": e-p, "H-E": h-e,
              "T-E": t-e, "T-P": t-p, "T-H": t-h, "O-E": o-e, "O-T": o-t}
    assert np.allclose(effect["H-P"], effect["E-P"]+effect["H-E"])
    assert np.allclose(effect["T-P"], effect["E-P"]+effect["T-E"])
    if mist:
        assert np.isin(pscore, np.arange(1, 8)).all()
        cap = pscore.max(1) == 7
        rates.update(max_seven=cap, avoidable_at_seven=avoidable*cap)
        effect["E-P_at_seven"] = (e-p)*cap[:, None]
    return effect, rates, {"P": p, "E": e, "T": t}


def analysis(table, annotations, view, hscore, pscore, oscore):
    w, y = table.w, table.y
    fx, rates, policies = contrasts(hscore, pscore, oscore, table.task != "w26")
    # A signed win against a deterministic incumbent is unchanged by any
    # strictly increasing recoding within a single-rater MIST menu.
    h = hscore.argmax(axis=1)
    gap = np.sign(y[np.arange(len(w)), h, None]-y)
    for k in ("P", "E", "T", "O"):
        diff = -fx["T-H"] if k == "T" else -fx["O-H"] if k == "O" else fx["H-"+k]
        rates["net_H_win_"+k] = -(gap*diff).sum(1)
    direct = np.stack(list(fx.values()), axis=2)
    actions = np.stack(list(policies.values()), axis=2)
    payoff = np.einsum("ntk,nt->nk", direct, 100*y)
    obs = np.column_stack([payoff, np.column_stack(list(rates.values()))])
    values = view.reduce(obs)
    means = view.reduce(100*y)
    props = view.reduce(actions.reshape(len(w), -1))
    served = view.reduce(np.einsum("ntk,nt->nk", actions, 100*y))

    def targeting(v, p, u):
        q = p.reshape(p.shape[:-1]+actions.shape[1:])
        x = v-np.einsum("...tk,...t->...k", q, u)
        return np.concatenate([x, (x[..., 0]-x[..., 1])[..., None]], axis=-1)
    target = targeting(served.value, props.value, means.value)
    boot = targeting(served.draw, props.draw, means.draw)
    names = list(fx)+list(rates)+["target_P", "target_E", "target_T", "target_P-E"]
    value = np.r_[values.value, target]
    draws = np.column_stack([values.draw, boot])
    delta = actions-(w @ actions.reshape(len(w), -1)).reshape(actions.shape[1:])
    coef = np.concatenate([direct, delta, delta[:, :, :1]-delta[:, :, 1:2]], axis=2)
    idx = list(range(len(fx)))+list(range(len(value)-4, len(value)))
    assert np.max(abs(coef.sum(1))) < 1.e-10
    i, j, grade, rater, m = align(table, annotations)
    c = coef[i, j, :]*(100*w[i]/m)[:, None]
    assert np.max(abs(grade@c-value[idx])) < 1.e-9
    fixed, free, sensitivity = scales(grade, rater, c)
    if table.task != "w26":
        assert np.max(sensitivity) < 1.e-10
    return dict(names=names, effects=[names[k] for k in idx], value=value, draws=draws,
                panel=fixed, rater=free, shift=sensitivity, raters=len(set(rater)),
                items=len(w), groups=len(set(table.groups)), ratings=len(grade))


def summary(parts, weights):
    ref = parts[0]
    assert len(parts) == len(weights) and abs(sum(weights)-1) < 1.e-10
    # WMT has no declared score ceiling, so omit MIST-only rates in the
    # two-source human average. No panel or component is dropped.
    names = [k for k in ref["names"] if all(k in p["names"] for p in parts)]
    effects = [k for k in ref["effects"] if all(k in p["effects"] for p in parts)]
    def avg(k):
        labels, columns = ("names", names) if k in ("value", "draws") else ("effects", effects)
        axis = 0 if k in ("value", "shift") else 1
        return sum(w*np.take(p[k], [p[labels].index(j) for j in columns], axis=axis)
                   for p, w in zip(parts, weights))
    point, draws = avg("value"), avg("draws")
    intervals = np.array(interval(draws))
    estimates = {k: dict(estimate=float(point[j]), ci=intervals[:, j].tolist())
                 for j, k in enumerate(names)}
    shift = avg("shift")
    fixed, free = avg("panel"), avg("rater")
    bounds_by_effect = {name: dict(panel=fixed[:, j].tolist(), rater=free[:, j].tolist(),
                                   additive_slope=float(shift[j]))
                        for j, name in enumerate(effects)}
    return dict(estimates=estimates, sensitivity=bounds_by_effect)


def run():
    if not __debug__:
        raise RuntimeError("Use assertions")
    from rank2.identity_verify import proof, Shared, TARGET, DRAWS, SEED
    proof()
    from rank2.identity_data import DIR, LOCK, read, sha
    from rank2.identity_fit import order_digest
    from rank2.menu import primary
    from rank2.decision import save
    main, control = [json.loads((DIR/f"identity_{s}.json").read_text()) for s in ("assess", "controls")]
    assert main["proof"] == control["proof"] == sha(TARGET)
    base = Shared()
    panels, tables = {}, defaultdict(list)
    for source in ("mist", "w26"):
        lock = json.loads(LOCK[source].read_text())["panels"]
        pairs = read(source, assess=True)
        annotations = events(pairs, source)
        for key, (a, b) in sorted(pairs.items()):
            z, ref = lock[key], main["panels"][key]
            assert z["history"] == a.desc() and b.desc() == ref["assessment"]
            assert z["future"] == dict(b.desc(), labels=None)
            assert z["systems"] == b.systems and z["judges"] == b.judges
            scores, _ = primary(a.scores, a.y, b.scores, a.w, z["choices"], extra=False)
            rules = ("History", "Pair", "PairOffset")
            assert all(order_digest(scores[k]) == z["orders"][k] for k in rules)
            p = analysis(b, annotations[key], base.view(b, b.w), *(scores[k] for k in rules))
            tables[b.task].append(p)
            result = summary([p], [1.])
            result["support"] = {k: p[k] for k in ("items", "groups", "raters", "ratings")}
            panels[key] = result
            print("checked", key, flush=True)
    assert {k: len(v) for k, v in tables.items()} == {"w26": 4, "oeg": 10, "xlsum": 14}
    total = {k: summary(v, [1/len(v)]*len(v)) for k, v in tables.items()}
    total["mist"] = summary(tables["oeg"]+tables["xlsum"], [1/20]*10+[1/28]*14)
    for level, records in (("panels", panels), ("summary", total)):
        for name, result in records.items():
            ref, tie = main[level][name]["effects"], control[level][name]["HistoricalTies"]
            bench = main[level][name]
            counts = (bench["counts"][bench["rules"].index("Pair")] if level == "panels"
                      else bench["expected_counts"][1])
            assert abs(result["estimates"]["net_H_win_P"]["estimate"]-(counts[2]-counts[1])) < 1.e-9
            for k, prior in (("H-P", ref["H-P"]), ("target_P", ref["target"]),
                             ("O-P", ref["O-P"]), ("T-P", tie["Pair vs Primary"])):
                estimate = result["estimates"][k]
                assert abs(estimate["estimate"]-prior.get("estimate", prior.get("grade"))) < 1.e-8
                assert np.max(abs(np.subtract(estimate["ci"], prior["ci"]))) < 1.e-8
    total["human"] = summary(tables["w26"]+tables["oeg"]+tables["xlsum"],
                             [1/8]*4+[1/40]*10+[1/56]*14)
    expected = main["delete"]["rbench"]["effects"]["H-P"]
    actual = total["human"]["estimates"]["H-P"]
    assert abs(actual["estimate"]-expected["estimate"]) < 1.e-8
    assert np.max(abs(np.subtract(actual["ci"], expected["ci"]))) < 1.e-8
    proof()
    out = dict(job=os.environ["SLURM_JOB_ID"], code=sha(Path(__file__)), proof=sha(TARGET),
               draws=DRAWS, seed=SEED, radii=list(RADII), summary=total, panels=panels,
               scope="Exploratory assessment rescoring only. Sharp empirical bounds per contrast. "
                     "Intervals only for ordinary nominal effects. See rank2/identity_raters.md.")
    save(Path(os.environ["RANK_PRIVATE"])/"identity_raters.json", out)


def synthetic():
    from itertools import combinations_with_replacement
    from types import SimpleNamespace
    from rank2.mt_eval import group_weights
    from rank2.mt_inference import Resampling
    rng = np.random.default_rng(808445)
    # Every vertex can be represented on the grid of original bound values.
    # Check against brute-force ordered recodings over that grid.
    for _ in range(8):
        y = np.r_[0., rng.choice([.2, .5, .8], 6), 1.]
        c = rng.normal(size=(len(y), 6))
        x, j = np.unique(y, return_inverse=True)
        for r in RADII:
            z = np.unique(np.clip(np.r_[0., x-r, x+r, 1.], 0., 1.))
            choices = []
            for mid in combinations_with_replacement(z, len(x)-2):
                f = np.r_[0., mid, 1.]
                if np.all(abs(f-x) <= r+1.e-14):
                    choices.append(f[j]@c)
            truth = np.stack((np.min(choices, axis=0), np.max(choices, axis=0)), axis=1)
            np.testing.assert_allclose(bounds(y, c, r), truth, atol=1.e-12)
    systems = list("ABC")
    ids = np.array(list("pqrs"))
    groups = np.array(list("abbc"))
    human = np.array([[7, 4, 1], [1, 4, 7], [1, 7, 4], [4, 7, 1]], dtype=float)
    b = SimpleNamespace(task="oeg", systems=systems, ids=ids, groups=groups,
                        w=group_weights(groups), y=(human-1)/6)
    annotations = {k: [(s, b.y[i, j], str(i % 2)) for j, s in enumerate(systems)]
                   for i, k in enumerate(ids)}
    base = Resampling({"x": b}, draws=32, seed=19)
    h = np.tile([3., 1., 2.], (4, 1))
    p = np.array([[7, 7, 2], [2, 7, 7], [3, 7, 1], [3, 3, 3]], dtype=float)
    view = base.view(b, b.w)
    raw = analysis(b, annotations, view, h, p, h)
    summary0 = summary([raw], [1.])
    assert max(raw["shift"]) < 1.e-13
    x = {k: v["estimate"] for k, v in summary0["estimates"].items()}
    np.testing.assert_allclose([x["forced"], x["E-P"], x["H-E"], x["T-E"], x["E-P_at_seven"]],
                               [1/3, 25/3, -175/6, 25/6, 25/3], atol=1.e-12)
    assert np.isclose(x["net_H_win_E"], -1/3)
    assert np.isclose(x["T-P"], x["E-P"]+x["T-E"])
    assert np.isclose(x["H-P"], x["E-P"]+x["H-E"])
    assert np.isclose(x["target_P-E"], x["target_P"]-x["target_E"])
    # Distinct raters and a split repeated score must recover the slot mean.
    b.task = "w26"
    switched = {k: [(s, v, s) for s, v, _ in vals] for k, vals in annotations.items()}
    switched["p"][1] = ("B", .25, "B")
    switched["p"].append(("B", .75, "C"))
    trial = analysis(b, switched, view, h, p, h)
    assert trial["shift"].max() > .1
    pooled = summary([raw, trial], [.5, .5])
    assert "max_seven" not in pooled["estimates"] and "E-P_at_seven" not in pooled["sensitivity"]
    assert np.isclose(pooled["estimates"]["T-P"]["estimate"], x["T-P"])
    switched["p"].pop()
    try:
        align(b, switched)
    except AssertionError:
        pass
    else:
        raise AssertionError("Misaligned screen grades must fail")
    print("PASS synthetic exact envelope, top ties, repeated ratings and shared bootstrap")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        synthetic()
    else:
        run()
