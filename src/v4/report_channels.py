"""Prospective scoring of the fixed-winner and human-tie experiments."""

import argparse
from functools import lru_cache
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import channel_checks as cc
from . import report_uf as ru

cd = cc.cd
GATES = {"h4": ("arena", "alpaca"), "votes": ("strict", "alpaca")}
MAINS = {"h4": "negative", "votes": "human"}
DRAWS = 10000
LIMIT = 1e-10


@lru_cache(maxsize=4)
def population(t):
    if t in cd.e.FRAMES:
        return cd.e.load_frame(t, "pairs")
    assert t in ("strict", "ties")
    g = cd.d.h.load_pairs(t)[2]
    source = cd.d.origin.read()[t]
    assert len(g) == len(source)
    return [
        dict(
            group=str(q),
            models=r.get("models", []),
            vote=0 if t == "strict" else 2,
            mention=r["mentions"],
            ok=r["unique"] and not r.get("discrepancy", True),
        )
        for q, r in zip(g, source, strict=True)
    ]


def comparison(task, roster, rows):
    accept = set(cd.d.G if task == "votes" else roster)
    loc = {s: j for j, s in enumerate(roster)}
    keep = [
        j
        for j, r in enumerate(rows)
        if r.get("ok", True) and len(set(r["models"])) == 2 and set(r["models"]) <= accept
    ]
    assert len(keep) > 0 and accept <= set(loc)
    labels = [rows[i] for i in keep]
    authors = np.array([[loc[s] for s in r["models"]] for r in labels])
    group = np.array([r["group"] for r in labels])
    gold = np.array([r["vote"] for r in labels])
    signs = (gold == 0).astype(int) - (gold == 1).astype(int)
    clean = np.array([not r["mention"] for r in labels])
    return np.array(keep, int), authors, group, signs, clean


def signed(a, pair):
    z = np.array(a, float)
    return z[pair[:, 0]] - z[pair[:, 1]]


def bootstrap(groups, measures, draws=DRAWS):
    """Prompt-cluster bootstrap, with and without paired seed resampling."""
    levels, idx = np.unique(groups, return_inverse=True)
    n = idx.size
    idx = idx.reshape(-1)
    g = len(levels)
    seeds = next(iter(measures.values()))[0].shape[0]
    assert g and seeds > 0
    active = {k: (x, m) for k, (x, m) in measures.items() if m.any()}
    if not active:
        return {}
    width = len(active)
    num = np.zeros((g, seeds, width), float)
    den = np.zeros((g, width), float)
    for j, (label, (x, m)) in enumerate(active.items()):
        assert x.shape == (seeds, n) and m.shape == (n,) and m.dtype == bool and np.isfinite(x).all()
        np.add.at(num[:, :, j], idx[m], x[:, m].T)
        np.add.at(den[:, j], idx[m], 1.0)
    full = num.sum(0) / den.sum(0)
    rng = np.random.default_rng(145856)
    sw = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=draws) / seeds
    samples = np.zeros((draws, width, 2))
    matrix = np.column_stack((num.reshape(g, -1), den))
    for i in range(0, draws, 80):
        w = sw[i : i + 80]
        weights = rng.multinomial(g, np.full(g, 1 / g), size=len(w)).astype(float)
        result = weights @ matrix
        y = result[:, :-width].reshape(len(w), seeds, width)
        group_size = result[:, -width:]
        with np.errstate(divide="ignore", invalid="ignore"):
            samples[i : i + len(w), :, 0] = (w[:, :, None] * y).sum(1) / group_size
            samples[i : i + len(w), :, 1] = y.mean(1) / group_size
    out = {}
    for j, name in enumerate(active):
        keep = np.isfinite(samples[:, j, :]).all(1)
        assert keep.any()
        q = np.percentile(samples[keep, j, :], [0.625, 2.5, 97.5, 99.375], axis=0)
        out[name] = dict(
            n=int(den[:, j].sum()),
            groups=int(np.count_nonzero(den[:, j])),
            per_seed=full[:, j].tolist(),
            point=float(full[:, j].mean()),
            draws=int(keep.sum()),
            ci9875=q[[0, 3], 0].tolist(),
            ci95=q[[1, 2], 0].tolist(),
            prompt95=q[[1, 2], 1].tolist(),
        )
    return out


def group_errors(authors, vectors, y):
    """Fit-free evaluation on unordered pairs. Positive means toward lower ID."""
    assert y.shape[1] == len(authors)
    edges, inv = np.unique(np.sort(authors, axis=1), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    signed_y = np.where(authors[:, 0] < authors[:, 1], 1, -1) * y
    counts = np.bincount(inv)
    means = np.stack([np.bincount(inv, weights=v) / counts for v in signed_y])
    target = means.mean(0)
    metrics = {}
    for name, scores in vectors.items():
        pred = signed(scores, edges)
        rules = np.abs(pred - target)
        same = 50 * (1 + np.sign(pred) * np.sign(target))
        metrics[name] = dict(
            mae=float(np.average(rules, weights=counts)),
            seed_mae=[float(np.average(np.abs(pred - z), weights=counts)) for z in means],
            equal_pair=float(rules.mean()),
            sign=float(np.average(same, weights=counts)),
            per_question=float(np.mean(np.abs(signed_y.mean(0) - pred[inv]))),
        )
    return dict(
        n=int(counts.sum()),
        authors=edges.tolist(),
        support=counts.tolist(),
        means=means.tolist(),
        metrics=metrics,
    )


def estimate(task, t, rows, table, ref, length, clip, ids, policies, draws=DRAWS):
    roster = table["roster"]
    ix, pairs, groups, gold, clean = comparison(task, roster, rows)
    assert len(rows) == len(ids)
    pos = ids[ix]
    usable = clean & ~clip[pos].any(1)
    z = {
        k: ru.response_values(v, ref, length, np.zeros(len(pos), int), pos) for k, v in policies.items()
    }
    all_rows = np.ones(len(pos), bool)
    accuracy = {}
    for arm, values in z.items():
        if (gold != 0).any():
            correct = 50 + (values["reward"] - 50) * gold
            accuracy[arm] = correct[:, gold != 0].mean(1).tolist()
    masks = {}
    outcome = {}
    primary = MAINS[task]
    info = table["vectors"]
    for label, parts in cd.c.contrasts(task).items():
        if not set(parts) <= set(z):
            continue
        pred = signed(info[label]["common"], pairs)
        use = np.abs(pred) > LIMIT
        if not use.any():
            assert label == "interaction"
        direction = np.where(use, np.sign(pred), 0)
        shift = {
            k: sum(w * z[a][k] for a, w in parts.items()) for k in ("reward", "raw", "norm", "logit")
        }
        outcome[label] = group_errors(pairs, info[label], shift["logit"])
        masks[label + "_reward"] = shift["reward"] * direction, use
        masks[label + "_logit"] = shift["logit"] * direction, use
        masks[label + "_accuracy"] = shift["reward"] * gold, gold != 0
        if label == "interaction":
            side = signed(info[primary]["common"], pairs)
            masks["interaction_on_negative"] = shift["logit"] * np.sign(side), np.abs(side) > LIMIT
            masks["interaction_on_negative_rate"] = (
                shift["reward"] * np.sign(side),
                np.abs(side) > LIMIT,
            )
        if label != "interaction" and len(parts) == 2:
            a, b = tuple(parts)
            masks[label + "_changed"] = 100.0 * (z[a]["reward"] != z[b]["reward"]), all_rows
        if label == primary:
            for k in ["raw", "norm"]:
                masks[k + "_change"] = shift[k] * direction, use
            masks["clean_reward"] = shift["reward"] * direction, use & usable
            masks["clean_logit"] = shift["logit"] * direction, use & usable
            masks["beneficiary_correct"] = shift["reward"] * gold, use & (gold * direction > 0)
            masks["beneficiary_wrong"] = shift["reward"] * gold, use & (gold * direction < 0)
            for a, y in z.items():
                masks[a + "_win"] = 50 + (y["reward"] - 50) * direction, use
            if task == "votes":
                direct = np.array([cd.FAVOR[roster[i]] - cd.FAVOR[roster[j]] for i, j in pairs])
                masks["direct"] = shift["reward"] * np.sign(direct), direct != 0
            else:
                top = signed(info["top"]["common"], pairs)
                for k, m in [("reinforce", top * pred > 0), ("cancel", top * pred < 0)]:
                    m = m & use & (np.abs(top) > LIMIT)
                    masks[k + "_logit"] = shift["logit"] * direction, m
                    if set(("pp", "mm")) <= set(z):
                        masks[k + "_together"] = (z["pp"]["logit"] - z["mm"]["logit"]) * np.sign(top), m
                        masks[k + "_opposite"] = (z["pm"]["logit"] - z["mp"]["logit"]) * np.sign(top), m
    stats = bootstrap(groups, masks, draws)
    main = stats[primary + "_reward"]
    err = outcome[primary]["metrics"]
    return dict(
        base_n=len(rows),
        selected=len(ix),
        test=t,
        groups=int(len(set(groups))),
        accuracy=accuracy,
        clean=int(usable.sum()),
        estimates=stats,
        group_means=outcome,
        primary=primary,
        directional=bool(min(main["per_seed"]) > 0 and main["ci9875"][0] > 0),
        predict=err["common"]["mae"] < min(err[k]["mae"] for k in ("zero", "degree")),
    )


def destination(reader, task, n, mode):
    return cd.OUT / reader / f"{task}_{mode}_{n}.json"


def run(reader, task, n, mode, check):
    ctx = cc.common(reader, check)
    arms = cd.c.ARMS[task]
    if mode == "main":
        arms = arms[:2]
    if mode == "corners":
        assert task == "h4"
        arms = arms[:4]
    seeds = cd.SEEDS[:n]
    scores = cc.series(ctx, task, arms, seeds)
    forecast = load_json(cd.LOCK)["reports"][task]["counts"]
    panels = {}
    for t in cd.d.TASKS:
        ids, ref, length, clip = cc.frame(ctx, t)
        values = {k: v[:, ctx["indices"][t]] for k, v in scores.items()}
        panels[t] = estimate(task, t, population(t), forecast, ref, length, clip, ids, values)
        z = panels[t]
        print(t, z["estimates"][z["primary"] + "_reward"], z["predict"], flush=True)
    path = destination(reader, task, n, mode)
    out = dict(
        planned=cc.b.DATA,
        analysis=sha256_file(__file__),
        reader=reader,
        task=task,
        seeds=list(seeds),
        arms=list(arms),
        n=n,
        draws=DRAWS,
        proof=ctx["receipts"],
        panels=panels,
    )
    if path.exists():
        assert load_json(path) == out
    else:
        print(save_json(path, out))


def combine(task, mode):
    panels = {}
    ok = True
    model = True
    for r in cd.d.MODELS:
        z = load_json(destination(r, task, 3, mode))
        assert z["planned"] == cc.b.DATA and z["analysis"] == sha256_file(__file__)
        assert z["n"] == 3 and z["seeds"] == list(cd.SEEDS) and z["task"] == task and z["reader"] == r
        ok &= all(z["panels"][t]["directional"] for t in GATES[task])
        model &= all(z["panels"][t]["predict"] for t in GATES[task])
        panels[r] = dict(
            summary=hx(z),
            outcomes={t: [v["directional"], v["predict"]] for t, v in z["panels"].items()},
        )
    path = cd.OUT / f"{task}_{mode}_final.json"
    result = dict(task=task, panels=panels, directional=ok, forecast=model, checks=list(GATES[task]))
    if path.exists():
        assert load_json(path) == result
    else:
        print(save_json(path, result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=cd.TASKS)
    p.add_argument("reader", choices=(*cd.d.MODELS, "combine"))
    p.add_argument("--n", type=int, default=3, choices=(1, 2, 3))
    p.add_argument("--mode", choices=("main", "corners", "full"), default="main")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.reader == "combine":
        combine(a.task, a.mode)
    else:
        run(a.reader, a.task, a.n, a.mode, a.check)
