"""Compare two matched DPO treatments on unseen populations of anonymous responses."""

import argparse
from itertools import combinations
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import REPORT
from . import uf_external_data as e
from . import uf_score as us
from . import hidden_preference as h

DRAWS = 10000


def response_values(sums, ref, length, side, ids):
    """Column 0 is the higher-exposure source after reindexing. Give equality half credit."""
    assert sums.ndim == 2 and ref.shape == length.shape == (sums.shape[1],)
    assert len(side) == len(ids) and (length > 0).all()
    coords = ids[np.arange(len(ids))[:, None], np.stack((side, 1 - side), 1)]

    def advantage(data):
        x = data[:, coords]
        return x[:, :, 0] - x[:, :, 1]

    def sign(v):
        return 50 * (1 + np.sign(v))

    r = sums - ref
    score = advantage(r)
    return dict(
        reward=sign(score),
        norm=sign(advantage(r / length)),
        raw=sign(advantage(sums)),
        probability=100 * np.exp(-np.logaddexp(0, -h.BETA * score)),
        logit=h.BETA * score,
        numeric_tie=100 * (score == 0),
    )


def prompt_bootstrap(groups, measures, draws=DRAWS):
    """Shared cluster resamples for all contrasts. A whole prompt is one draw."""
    levels, idx = np.unique(groups, return_inverse=True)
    n = next(iter(measures.values()))[0].shape[0]
    rng = np.random.default_rng(142972)
    assert n in (1, 2, 3)
    sw = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    masks = np.column_stack([mask for v, mask in measures.values()])
    assert masks.dtype == bool and masks.all(0).any() and (masks.sum(0) > 0).all()
    num = np.zeros((len(levels), n, len(measures)))
    den = np.zeros((len(levels), len(measures)))
    for j, (v, mask) in enumerate(measures.values()):
        assert v.shape == (n, len(groups)) and np.isfinite(v).all()
        np.add.at(num[:, :, j], idx[mask], v[:, mask].T)
        np.add.at(den[:, j], idx[mask], 1)
    full = num.sum(0) / den.sum(0)[None]
    samples = np.empty((draws, len(measures)))
    cache = num.reshape(len(levels), -1)
    g = len(levels)
    for i in range(0, draws, 128):
        w = sw[i : i + 128]
        m = rng.multinomial(g, np.full(g, 1 / g), size=len(w)).astype(float)
        trials = (m @ cache).reshape(len(w), n, -1)
        size = m @ den
        with np.errstate(divide="ignore", invalid="ignore"):
            samples[i : i + len(w)] = (w[:, :, None] * trials).sum(1) / size
    stats = {}
    for j, name in enumerate(measures):
        keep = np.isfinite(samples[:, j])
        assert keep.any()
        q = np.percentile(samples[keep, j], [1.25, 2.5, 5, 95, 97.5, 98.75])
        stats[name] = dict(
            n=int(masks[:, j].sum()),
            groups=int((den[:, j] > 0).sum()),
            point=float(full[:, j].mean()),
            per_seed=full[:, j].tolist(),
            resamples=int(keep.sum()),
            ci975=q[[0, 5]].tolist(),
            ci95=q[[1, 4]].tolist(),
            ci90=q[[2, 3]].tolist(),
        )
    return stats


def source_summary(arms, hi, lo, exposure, draws=DRAWS):
    """Wins by source, omission sensitivity and descriptive permutations of model ranks."""
    names = sorted(set(hi) | set(lo))
    gap = arms["released"]["reward"] - arms["reversed"]["reward"]
    omit = {}
    row = {}
    for model in names:
        hit = (hi == model) | (lo == model)
        omit[model] = float(gap[:, ~hit].mean()) if (~hit).any() else None
        rec = {}
        for label, u in arms.items():
            wins = np.where((hi == model)[None, :], u["reward"], 100 - u["reward"])[:, hit]
            rec[label] = float(wins.mean())
        row[model] = dict(
            exposure=float(exposure[model]),
            n=int(hit.sum()),
            win_rate=rec,
            shift=rec["released"] - rec["reversed"],
            crossed_half=bool((rec["released"] - 50) * (rec["reversed"] - 50) < 0),
        )
    rankings = {a: sorted(names, key=lambda k: -row[k]["win_rate"][a]) for a in arms}
    transitions = {}
    pairs = []
    mass = []
    for i, j in combinations(range(len(names)), 2):
        a, b = names[i], names[j]
        high, low = (a, b) if exposure[a] > exposure[b] else (b, a)
        mask = (hi == high) & (lo == low)
        if not mask.any():
            continue
        rec = {a: float(u["reward"][:, mask].mean()) for a, u in arms.items()}
        transitions[high + "/" + low] = dict(
            n=int(mask.sum()),
            means=rec,
            high_wins_change=rec["released"] - rec["reversed"],
            changed=bool((rec["released"] - 50) * (rec["reversed"] - 50) < 0),
        )
        pairs.append((names.index(high), names.index(low)))
        mass.append(gap[:, mask].mean())
    weight = np.array([z["n"] for z in transitions.values()]) / len(hi)
    np.testing.assert_allclose(np.dot(weight, mass), gap.mean(), atol=1e-9)
    rng = np.random.default_rng(146001)
    # A single shuffled rank per generator across all occurrences, no claim of random assignment.
    ranks = rng.random((draws, len(names))).argsort(axis=1)
    i, j = np.array(pairs).T
    sim = np.sign(ranks[:, i] - ranks[:, j]) @ (np.array(mass) * weight)
    return dict(
        by_source=row,
        omitting=omit,
        rankings=rankings,
        source_pairs=transitions,
        macro_pp=float(np.mean(mass)),
        permutations=draws,
        at_least=int(np.sum(sim >= gap.mean() - 1e-9)),
        shuffled=np.percentile(sim, [2.5, 50, 97.5]).tolist(),
    )


def analyze(task, records, exposure, ref, length, clipped, values, draws=DRAWS):
    ids = np.array([v["which"] for v in records], int)
    side = np.array([v["high"] for v in records], int)
    assert (ids >= 0).all() and (ids < len(ref)).all()
    assert np.isin(side, [0, 1]).all()
    hi, lo = (np.array([v["models"][v["high"] ^ j] for v in records]) for j in (0, 1))
    diff = np.array([exposure[a] - exposure[b] for a, b in zip(hi, lo, strict=True)])
    assert (diff > 0).all()
    np.testing.assert_allclose(diff, [r["gap"] for r in records])
    groups = np.array([v["group"] for v in records])
    x, y = length[ids].T
    flag = lambda key: np.array([z[key] for z in records], bool)
    masks = dict(
        all=np.ones(len(records), bool),
        outside_h4=~flag("h4"),
        anonymous=~flag("mention"),
        comparable=4 * np.maximum(x, y) <= 5 * np.minimum(x, y),
        unclipped=~np.any(clipped[ids], 1),
        high_gap=diff >= 1,
        low_gap=diff < 1,
    )
    masks["conservative"] = masks["unclipped"] & masks["comparable"] & masks["anonymous"]
    arms = {a: response_values(v, ref, length, side, ids) for a, v in values.items()}
    n = len(values["released"])
    change = {k: v - arms["reversed"][k] for k, v in arms["released"].items()}
    if task == "arena":
        gold = np.array([r["vote"] for r in records])
        assert np.isin(gold, [0, 1, 2]).all()
        masks.update(
            exact=flag("exact"),
            new_prompts=~flag("prior"),
            human_tie=gold == 2,
            strict=gold != 2,
            user_high=gold == side,
            user_low=gold == 1 - side,
        )
        for a, vals in arms.items():
            vals["agreement"] = np.where(
                gold[None, :] == side[None, :], vals["reward"], 100 - vals["reward"]
            )
        change["agreement"] = arms["released"]["agreement"] - arms["reversed"]["agreement"]
    else:
        assert task == "alpaca" and all(r["vote"] == -1 for r in records)
        counts = np.unique(groups, return_counts=True)[1]
        assert np.all(counts == counts[0])
    diffs = {"higher_" + k: (change["reward"], m) for k, m in masks.items() if m.any()}
    for name in ("probability", "norm", "raw", "logit", "numeric_tie"):
        diffs[name] = (change[name], masks["all"])
    for a in ("random", "tie_aware"):
        if a in arms:
            r = arms[a]["reward"]
            diffs["released_minus_" + a] = (arms["released"]["reward"] - r, masks["all"])
            diffs[a + "_minus_reversed"] = (r - arms["reversed"]["reward"], masks["all"])
    if task == "arena":
        for pop in ("strict", "user_high", "user_low"):
            if masks[pop].any():
                diffs["human_" + pop] = (change["agreement"], masks[pop])
    observed = {}
    for key, m in masks.items():
        if not m.any():
            continue
        observed[key] = {
            a: {
                k: float(v[:, m].mean())
                for k, v in data.items()
                if k != "agreement" or key in ("strict", "user_high", "user_low")
            }
            for a, data in arms.items()
        }
    results = prompt_bootstrap(groups, diffs, draws)
    gap = results["higher_all"]
    primary = (
        dict(positive=gap["ci975"][0] > 0 and min(gap["per_seed"]) > 0, material=gap["point"] >= 2)
        if n == 3
        else None
    )
    return dict(
        point=observed,
        differences=results,
        decision=primary,
        summary=source_summary(arms, hi, lo, exposure, draws),
    )


def run(n=3, controls=False, check=False):
    assert n in (1, 3)
    names = h.ARMS if controls else h.ARMS[:2]
    cases = [("zs_base", 0)] + [(name, s) for s in h.SEEDS[:n] for name in names]
    inputs = {}
    links = {}
    frames = {}
    base = None
    for a, s in cases:
        scores, receipt = us.read(a, s, validate=check)
        if a == "zs_base":
            base = scores
        for t in (*e.FRAMES, "anchor"):
            v, l, c = scores[t]
            assert np.array_equal(l, base[t][1]) and np.array_equal(c, base[t][2])
            assert np.isfinite(v).all()
        inputs[a, s] = scores
        links[e.destination(a, s).name] = receipt
    # Agreement against E1.5 measured on the same pairs after subtracting the reference.
    anchor = {}
    for a, s in cases:
        raw = load_json(e.destination(a, s) / "scores.json")[h.PANELS["ties"][0]]
        prev = np.array([z["sum_lp_c"] - z["sum_lp_r"] for z in raw])
        current = inputs[a, s]["anchor"][0].reshape(2, -1)
        margin = current[0] - current[1]
        if not s:
            old0, new0 = prev, margin
            continue
        d1, d2 = prev - old0, margin - new0
        anchor[e.destination(a, s).name] = dict(
            different=int(np.sum(np.sign(d1) != np.sign(d2))),
            mae=float(abs(d1 - d2).mean()),
            old=float((d1 > 0).mean()),
            new=float((d2 > 0).mean()),
        )
    for t in e.FRAMES:
        records = e.load_frame(t, "pairs")
        ref, length, clip = base[t]
        data = {a: np.stack([inputs[a, s][t][0] for s in h.SEEDS[:n]]) for a in names}
        rec = analyze(t, records, e.u.exposure(), ref, length, clip, data)
        frames[t] = rec
        print(t, rec["differences"]["higher_all"], rec["decision"], flush=True)
        if t == "arena":
            for k in ("strict", "user_high", "user_low"):
                print(k, rec["differences"]["human_" + k], flush=True)
    rec = dict(
        lock=sha256_file(e.LOCK),
        arms=names,
        seeds=h.SEEDS[:n],
        frames=frames,
        anchor=anchor,
        files=links,
        draws=DRAWS,
        decision=(
            dict(
                positive=all(r["decision"]["positive"] for r in frames.values()),
                material=all(r["decision"]["material"] for r in frames.values()),
            )
            if n == 3
            else None
        ),
    )
    title = f"external_{n}s" + ("_controls" if controls else "")
    save_json(REPORT / "hidden" / (title + ".json"), rec, overwrite=True)
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, choices=(1, 3), default=3)
    p.add_argument("--controls", action="store_true")
    p.add_argument(
        "--check", action="store_true", help="Grade and certify first, in a separate Slurm CPU job."
    )
    run(**vars(p.parse_args()))
