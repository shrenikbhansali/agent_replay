"""Independent CPU verification and estimation of the two-service choice."""

from collections import defaultdict
from itertools import product
import numpy as np
from tiebench import load_json, sha256_file, hx

from .audit import fixed_choices
from .crosswork import (
    TASKS,
    TARGET,
    LOCK,
    ORIG,
    FIXED,
    FOLDER,
    SUB,
    label,
    views,
    train_path,
    training,
    load,
    recipes,
)


def choices(rows, p, model, slot):
    """Regrade every pick by solver identity. Return choice in displayed position."""
    assert [r["id"] for r in rows] == [str(v["id"]) for v in p.rows]
    prob = np.array([r["probs"] for r in rows])
    selected = np.array([r["pick"] for r in rows], int)
    n = len(rows)
    assert all(r["k"] == 2 for r in rows) and prob.shape == (n, 2)
    assert (prob >= 0).all() and np.isin(selected, [0, 1]).all()
    np.testing.assert_allclose(prob.sum(1), 1, atol=1.0e-6)
    idx = np.arange(n)
    assert np.all(prob.max(1) - prob[idx, selected] <= 1.0e-6)
    names = [FIXED, FIXED]
    names[slot] = model
    valid = np.stack([p.ok[m] for m in names], axis=1)
    assert [np.flatnonzero(r).tolist() for r in valid] == [r["passed"] for r in rows]
    assert np.array_equal(valid[idx, selected], [v["correct"] for v in rows])
    return selected, prob[:, slot]


def all_orders(reader, arm, seed, mode, digest, banks):
    key = label(reader, arm, seed)
    path = FOLDER / mode / key
    src = train_path(reader, arm, seed)
    _, fit, ref = training(reader, arm, seed, digest)
    saved = load_json(path / "complete.json")
    expected = dict(mode=mode, reader=reader, arm=arm, seed=seed, digest=digest)
    assert saved["config"] == dict(source=ref, args=expected)
    if mode == "source":
        old = load_json(src / "scores.json")
    tasks = TASKS if mode == "source" else TARGET
    assert set(saved["files"]) == {f"{t}_{m}_{s}" for t in tasks for m in views(t) for s in range(2)}
    scores = {}
    bill = {}
    proof = {}
    for t in tasks:
        p = banks[t]
        scores[t] = {}
        if mode == "source":
            assert all(p.hashes[k] == v for k, v in fit["eval"][t]["hashes"].items())
            for m, s in product(SUB[t][:2], range(2)):
                name = f"{m}_{s}"
                scores[t][m, s] = choices(old[t][name], p, m, s)
                proof[f"{t}_{name}"] = fit["eval"][t][name]["prompt_digest"]
        for m, s in product(views(t), range(2)):
            name = f"{t}_{m}_{s}"
            file = path / (name + ".json")
            assert sha256_file(file) == saved["files"][name]
            data = load_json(file)
            meta = data["meta"]
            assert meta["name"] == name and meta["task"] == t
            assert meta["order"][s] == m and meta["order"][1 - s] == FIXED
            assert meta["cfg"] == saved["config"] and meta["bank"] == p.hashes
            scores[t][m, s] = choices(data["scores"], p, m, s)
            proof[name] = meta["prompt_digest"]
            bill[name] = [meta["tokens"], data["seconds"], data["job"]]
    return (
        scores,
        proof,
        dict(sha=sha256_file(path / "complete.json"), input_digest=hx(proof), cost=bill),
    )


def panel(reader, arms, seeds, mode):
    tasks = TASKS if mode == "source" else TARGET
    digest = sha256_file(LOCK)
    banks = {k: load(k) for k in tasks}
    raw = defaultdict(dict)
    fixed = None
    records = {}
    for a, j in product(arms, seeds):
        scores, views_digest, link = all_orders(reader, a, j, mode, digest, banks)
        if fixed is None:
            fixed = views_digest
        assert fixed == views_digest
        raw[a][j] = scores
        records[label(reader, a, j)] = link
    return banks, raw, records


def get_pair(p, data, m):
    chosen = np.stack([data[m, s][0] for s in [0, 1]])
    pr = np.stack([data[m, s][1] for s in [0, 1]])
    use = (chosen == np.arange(2)[:, None]).astype(int)
    x = p.ok[m]
    y = p.ok[FIXED]
    flags = p.signal[m]
    partner = p.signal[FIXED]
    front = np.where(flags, x, y)
    back = np.where(partner, y, x)
    raw = np.where(use, x, y)
    masked = np.where(flags == partner, raw, np.where(flags, x, y))
    mixed = pr.mean(0)
    # Pool two calls after restoring the original solver identities.
    joint = np.where(mixed >= 0.5, x, y)
    guarded = np.where(flags == partner, joint, np.where(flags, x, y))
    conf = np.maximum(pr, 1 - pr)
    d = dict(
        solo=x,
        base=y,
        coverage=np.maximum(x, y),
        fallback=front,
        reverse=back,
        pooled=joint,
        masked_pool=guarded,
        first=raw[0],
        second=raw[1],
        random=raw.mean(0),
        mask_first=masked[0],
        mask_second=masked[1],
        mask_random=masked.mean(0),
        first_choice=1 - chosen.mean(0),
        consistency=(use[0] == use[1]).astype(int),
        annotated=np.maximum(flags, partner),
        confidence=conf.mean(0),
        weak_order=raw[0] - raw[1],
        hard_pick_slot0=use[0],
        hard_pick_slot1=use[1],
        conflict_gap=(raw[0] - raw[1]) * (x - y),
        conflict_acc=raw.mean(0),
        winner_first=np.where(x, raw[0], raw[1]),
        winner_last=np.where(x, raw[1], raw[0]),
    )
    return d, raw, chosen, use


def metrics(p, data, new):
    old, r, c, before = get_pair(p, data, ORIG)
    after, y, _, selected = get_pair(p, data, new)
    x, partner, z = (p.ok[k] for k in [ORIG, FIXED, new])
    retained, switches = fixed_choices(x, partner, z, before, selected)
    np.testing.assert_array_equal(y - r, retained + switches)
    out = {"old_" + k: v for k, v in old.items()}
    out.update({"new_" + k: v for k, v in after.items()})
    for k in [
        "solo",
        "coverage",
        "first",
        "second",
        "random",
        "masked_pool",
        "pooled",
        "fallback",
        "reverse",
        "mask_first",
        "mask_second",
        "mask_random",
    ]:
        out["gain_" + k] = after[k] - old[k]
    for s in range(2):
        out[f"change{s}"] = np.abs(selected[s] - before[s])
        out[f"inherit{s}"] = retained[s]
        out[f"switch{s}"] = switches[s]
        out[f"flip_same{s}"] = np.abs(y[s] - r[s]) * (x == z)
        out[f"net_same{s}"] = (y[s] - r[s]) * (x == z)
    return out, r, c


def conditional_masks(old, partner, new, keys):
    out = {}
    for k in keys:
        if k.startswith(("old_conflict", "old_winner")):
            out[k] = old != partner
        elif k.startswith(("new_conflict", "new_winner")):
            out[k] = new != partner
        else:
            out[k] = np.ones_like(old, bool)
    return out


def collect(banks, order, arms, seeds, names, replacement, lock, reader):
    # Names maps source task to measured task, specifying one evaluation mixture.
    scores = {t: defaultdict(list) for t in TASKS}
    metadata = {}
    predictions = defaultdict(list)
    for a, j in product(arms, seeds):
        old = {}
        choice = {}
        selected = {t: banks[names[t]] for t in TASKS}
        for t, bank in selected.items():
            d, old[t], choice[t] = metrics(bank, order[a][j][names[t]], replacement)
            for k, v in d.items():
                scores[t][a, k].append(v)
        here = recipes(selected, old, choice, replacement)
        past = lock["estimates"][label(reader, a, j)]["forecasts"][replacement]
        if all(t == names[t] for t in TASKS):
            assert here == past
        for prefix, calc in [("source", past), ("current", here)]:
            for method in calc["bird"]:
                predictions[a, prefix + "_" + method].append([calc[t][method] for t in TASKS])
    masks = {}
    for t, bank in selected.items():
        x, y, z = [bank.ok[m] for m in [ORIG, FIXED, replacement]]
        metadata[t] = dict(
            task=names[t],
            n=len(x),
            groups=len(set(bank.cluster)),
            solo=[int(v.sum()) for v in [x, y, z]],
            conflicts=[int((v != y).sum()) for v in [x, z]],
            changes=[int((x > z).sum()), int((x < z).sum())],
            identity=hx(bank.hashes),
        )
        masks[t] = conditional_masks(x, y, z, d.keys())
        for k in d:
            for a in arms:
                scores[t][a, k] = np.asarray(scores[t][a, k], float)
            if {"A", "B"} <= set(arms):
                scores[t]["A-B", k] = scores[t]["A", k] - scores[t]["B", k]
    return scores, selected, masks, metadata, {k: np.asarray(v) for k, v in predictions.items()}


def bootstrap_blocks(data, masks, p, rng, seed_weights):
    group, ix = np.unique(p.cluster, return_inverse=True)
    support = len(group)
    k = len(seed_weights)
    if all(ix == np.arange(len(ix))):  # In this case the design is the identity
        weights = None
    else:
        weights = np.eye(support)[ix]
    draws = rng.multinomial(support, np.full(support, 1.0 / support), size=k).astype(float)
    # Work with all measures at once. Reuse identical denominators.
    columns = list(data)
    values = np.stack([data[key] for key in columns])
    mask = np.stack([masks[key[1]] for key in columns]).astype(float)
    numer = values * mask[:, None, :]
    if weights is not None:
        if len(ix) == support:
            numer = numer[:, :, np.argsort(ix)]
        else:
            numer = numer @ weights
    total = numer.sum(-1)
    denom = mask.sum(-1)
    assert np.all(denom > 0)
    denom_by_key = {}
    for m in masks.values():
        key = m.tobytes()
        if key not in denom_by_key:
            by_group = np.bincount(ix, weights=m.astype(float))
            denom_by_key[key] = (draws @ by_group, by_group)
    sample = np.zeros((len(columns), k))
    for j in range(values.shape[1]):
        sample += (numer[:, j] @ draws.T) * seed_weights[:, j]
    result = {}
    for i, name in enumerate(columns):
        b, g = denom_by_key[masks[name[1]].tobytes()]
        drop = (total[i].sum() - numer[i].sum(0)) / values.shape[1]
        assert (denom[i] - g > 0).all()
        result[name] = (
            100 * total[i] / denom[i],
            100 * sample[i] / np.where(b > 0, b, np.nan),
            100 * drop / (denom[i] - g),
        )
    return result


def paired_estimates(scores, banks, masks, seeds, draws=10000):
    rng = np.random.default_rng(140712)
    s = len(seeds)
    seed_weights = rng.multinomial(s, np.ones(s) / s, size=draws) / s
    blocks = {t: bootstrap_blocks(scores[t], masks[t], banks[t], rng, seed_weights) for t in TASKS}

    def summarize(v):
        point, sim, omitted = v
        f = np.nanpercentile(sim, [0.625, 1.25, 2.5, 5, 95, 97.5, 98.75, 99.375])
        return dict(
            point=float(point.mean()),
            seeds=point.tolist(),
            ci9875=f[[0, 7]].tolist(),
            ci975=f[[1, 6]].tolist(),
            ci95=f[[2, 5]].tolist(),
            ci90=f[[3, 4]].tolist(),
            leave=[float(omitted.min()), float(omitted.max())],
            draws=int(np.isfinite(sim).sum()),
        )

    stats = {}

    def add(task, a, key, v):
        stats.setdefault(task, {}).setdefault(a, {})[key] = summarize(v)

    for (a, k), x in blocks["bird"].items():
        y = blocks["lcb"][a, k]
        add("sql", a, k, x)
        add("python", a, k, y)
        for sign in [1, -1] if k.startswith(("gain_", "inherit", "switch")) else [1]:
            endpoint = k if sign == 1 else "decision_" + k.removeprefix("gain_")
            drop = np.concatenate((x[2] + sign * y[0].mean(), x[0].mean() + sign * y[2]))
            add("overall", a, endpoint, ((x[0] + sign * y[0]) / 2, (x[1] + sign * y[1]) / 2, drop / 2))
    return stats
