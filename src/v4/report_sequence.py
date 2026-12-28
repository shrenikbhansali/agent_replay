"""Paired history contrasts with shared prompt and training-seed resampling."""

import argparse
import os
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import sequence_fit as f, report_channels as channels, report_uf as uf

GATES = {"natural": ("arena", "alpaca"), "votes": ("strict", "alpaca")}
CONTRASTS = {
    "first": ("P", "N"),
    "recent": ("NP", "PN"),
    "common": ("NPE", "PNE"),
    "neutral": ("PE", "NE"),
    "repeat": ("PP", "NN"),
}
LEVELS = {
    "recent": ("first", "recent"),
    "common": ("first", "recent", "common"),
    "control": ("first", "recent", "neutral", "repeat"),
    "all": tuple(CONTRASTS),
}


def read(ctx, seed, level):
    sched = f.schedules(ctx, seed)
    scores = {}
    evidence = {}
    for key in LEVELS[level]:
        for chain in CONTRASTS[key]:
            parent = evidence.get(chain[:-1])
            scores[chain], proof = f.read(ctx, sched, chain, parent)
            assert os.environ["SLURM_JOB_ID"] not in proof["jobs"]
            evidence[chain] = proof
    assert evidence["P"]["initial"] == evidence["N"]["initial"]
    return scores, dict(seed=seed, agreement=sched["proof"], sources=evidence)


def estimate(samples, groups, draws=10000):
    levels, unit = np.unique(groups, return_inverse=True)
    g = len(levels)
    data = np.stack(list(samples.values()), axis=-1)
    n, size, m = data.shape
    assert len(groups) == size and np.isfinite(data).all()
    index = unit.reshape(-1)
    denom = np.bincount(index)
    totals = np.zeros((g, n, m))
    np.add.at(totals, index, data.transpose(1, 0, 2))
    rng = np.random.default_rng(146923)
    seed = rng.multinomial(n, [1 / n] * n, size=draws) / n
    full = []
    prompt = []
    for j in range(0, draws, 128):
        sub = seed[j : j + 128]
        w = rng.multinomial(g, np.full(g, 1 / g), size=len(sub)).astype(float)
        means = ((w @ totals.reshape(g, n * m)) / (w @ denom)[:, None]).reshape(len(sub), n, m)
        full.append(np.einsum("ji,jik->jk", sub, means))
        prompt.append(means.mean(axis=1))
    tails = [0.05 / 16, 0.025, 0.975, 1 - 0.05 / 16]
    q = np.quantile(np.concatenate(full), tails, axis=0)
    y = np.quantile(np.concatenate(prompt), tails, axis=0)
    return {
        k: dict(
            pairs=size,
            prompts=g,
            point=float(v.mean()),
            by_seed=v.mean(1).tolist(),
            ci95=q[1:3, i].tolist(),
            ci8=q[[0, 3], i].tolist(),
            prompt95=y[1:3, i].tolist(),
            prompt8=y[[0, 3], i].tolist(),
        )
        for i, (k, v) in enumerate(samples.items())
    }


def design(task, t):
    rows = channels.population(t)
    if task == "votes":
        table = load_json(channels.cd.LOCK)["reports"][task]["counts"]
        ix, g, labels, gold, _ = channels.comparison(task, table["roster"], rows)
        signal = channels.signed(table["vectors"]["human"]["common"], g)
        use = abs(signal) > channels.LIMIT
        return ix[use], labels[use], (signal[use] < 0).astype(int), gold[use]
    if t in ("arena", "alpaca"):
        ix = np.arange(len(rows))
        groups = np.array([r["group"] for r in rows])
        sign = np.array([r["high"] for r in rows])
        vote = np.array([r["vote"] for r in rows]) if t == "arena" else np.full(len(ix), 2)
        return ix, groups, sign, (vote == 0).astype(int) - (vote == 1).astype(int)
    original = f.h.d.origin.read()[t]
    ix = np.flatnonzero([r["unique"] for r in original])
    signs = np.array([int(original[i]["slot"][0] > original[i]["slot"][1]) for i in ix])
    return ix, np.array([rows[i]["group"] for i in ix]), signs, np.full(len(ix), int(t == "strict"))


def score_panel(ctx, blocks, t, level, draws=10000):
    ix, groups, side, gold = design(ctx["task"], t)
    sl = ctx["indices"][t]
    ids, ref, length, clip = f.h.frame(ctx, t)
    ids = ids[ix]
    assert len(gold) == len(side) == len(groups) == len(ids)
    arms = {
        k: uf.response_values(np.stack([q[k][sl] for q in blocks]), ref, length, side, ids)
        for k in blocks[0]
    }
    terms = {}
    accuracy = {}
    for key in LEVELS[level]:
        a, b = CONTRASTS[key]
        for var in ("reward", "raw", "norm", "logit"):
            terms[key + "_" + var] = arms[a][var] - arms[b][var]
        terms[key + "_disagree"] = 100.0 * (arms[a]["reward"] != arms[b]["reward"])
        keep = gold != 0
        if keep.any():
            accuracy[key] = terms[key + "_reward"][:, keep] * (gold * (1 - 2 * side))[keep]
    effects = estimate(terms, groups, draws)
    rates = {}
    for k, r in arms.items():
        win = r["reward"]
        stats = dict(
            preference=float(win.mean()),
            zero_rate=float(r["numeric_tie"].mean()),
            raw=float(r["raw"].mean()),
            norm=float(r["norm"].mean()),
        )
        if keep.any():
            stats["accuracy"] = float((50 + (win[:, keep] - 50) * (gold * (1 - 2 * side))[keep]).mean())
        rates[k] = stats
    correct = estimate(accuracy, groups[keep], draws) if accuracy else None
    if correct:
        for k, z in correct.items():
            a, b = CONTRASTS[k]
            assert np.isclose(z["point"], rates[a]["accuracy"] - rates[b]["accuracy"])
    prior = effects["recent_reward"]
    remains = None
    if (
        "common" in LEVELS[level]
        and len(blocks) == 3
        and prior["ci8"][0] > 0
        and min(prior["by_seed"]) > 0
    ):
        remains = effects["common_reward"]["point"] / prior["point"]
    return dict(
        groups=hx(groups.tolist()),
        truncated=int(clip[ids].any(1).sum()),
        rates=rates,
        changes=effects,
        accuracy=correct,
        fraction_remaining=remains,
    )


def location(reader, task, n, mode):
    return f.OUT / f"{reader}_{task}_{mode}_{n}.json"


def run(reader, task, n, level):
    ctx = f.initialize(reader, task)
    seeds = f.SEEDS[task][:n]
    blocks, proof = zip(*(read(ctx, s, level) for s in seeds), strict=True)
    panels = {}
    for t in f.h.d.TASKS:
        p = score_panel(ctx, blocks, t, level)
        print(
            t, [(k, round(p["changes"][k + "_reward"]["point"], 3)) for k in LEVELS[level]], flush=True
        )
        panels[t] = p
    dst = location(reader, task, n, level)
    report = dict(
        reader=reader,
        task=task,
        level=level,
        n=n,
        seeds=list(seeds),
        draws=10000,
        blocks=list(proof),
        panels=panels,
        lock=f.LOCK,
        program_sha256=[sha256_file(t.__file__) for t in (f, channels, uf)] + [sha256_file(__file__)],
        reference=ctx["receipts"]["reference"],
        primary=list(GATES[task]),
    )
    if dst.exists():
        assert load_json(dst) == report
    else:
        save_json(dst, report)


def combine(level):
    assert level in ("common", "recent", "all")
    records = {}
    effects = {}
    for reader in f.h.d.MODELS:
        for task, gates in GATES.items():
            path = location(reader, task, 3, level)
            z = load_json(path)
            assert z["lock"] == f.LOCK and list(gates) == z["primary"]
            assert (z["reader"], z["task"], z["n"], z["level"]) == (reader, task, 3, level)
            records[path.name] = sha256_file(path)
            for t in gates:
                for k in LEVELS[level]:
                    v = z["panels"][t]["changes"][k + "_reward"]
                    effects.setdefault(k, {})[reader + "_" + task + "_" + t] = v
    assert all(len(x) == 8 for x in effects.values())
    ok = {
        k: all(v["ci8"][0] > 0 and min(v["by_seed"]) > 0 for v in x.values())
        for k, x in effects.items()
    }
    report = dict(lock=f.LOCK, level=level, receipts=records, changes=effects, gates=ok)
    path = f.OUT / ("joint_" + level + ".json")
    if path.exists():
        assert load_json(path) == report
    else:
        save_json(path, report)
    print(ok)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("level", choices=LEVELS)
    cli.add_argument("reader", choices=(*f.h.d.MODELS, "combine"))
    cli.add_argument("task", nargs="?", choices=GATES)
    cli.add_argument("--n", choices=(1, 2, 3), type=int, default=3)
    a = cli.parse_args()
    if a.reader == "combine":
        combine(a.level)
    else:
        run(a.reader, a.task, a.n, a.level)
