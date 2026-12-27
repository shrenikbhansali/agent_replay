"""Check every list and independent verifier score and compare fixed deployment rules."""

from collections import Counter
import argparse
import itertools
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import REPORT
from .banks import load_panel, crossfit
from .competition import TEST, FIXED, ARMS, order_for, path
from .vote import keys as vote_keys


def load_run(tag, task, reader, arm, seed, p):
    root = path(tag, task, reader, arm, seed)
    stage = load_json(root / "training.json")
    finish = load_json(root / "complete.json")
    assert (
        stage["args"] == finish["args"] == dict(task=task, tag=tag, arm=arm, reader=reader, seed=seed)
    )
    assert finish["fit"] == sha256_file(root / "training.json")
    assert p.hashes == finish["proposals"]
    trained_root = root
    if tag.startswith("xfer-"):
        from .four_transfer import enrollment

        target = tag.removeprefix("xfer-")
        trained_root, control = enrollment(target, reader, arm, seed)
        assert stage == control
    if stage["stats"]:
        info = stage["stats"]
        assert info["adapter"] == sha256_file(trained_root / "adapter/adapter_model.safetensors")
        assert info["n"] == stage["fit"]["questions_kept"] * (4 if arm == "verify" else 2)
    verify = arm.startswith("verify")
    ids = [str(r["id"]) for r in p.rows]
    files = {}
    cache = {}
    times = {}
    calls = 0
    for name, digest in finish["scores"].items():
        f = root / (name + ".json")
        assert digest == sha256_file(f)
        record = load_json(f)
        rows = record["scores"]
        meta = record["meta"]
        assert [r["id"] for r in rows] == ids and meta["ids"] == hx(ids)
        assert meta["trained"] == finish["fit"]
        n = len(ids)
        calls += n
        choices = np.array([r["pick"] for r in rows], int)
        pr = np.array([r["probs"] for r in rows], float)
        nopt = 2 if verify else 4
        assert pr.shape == (n, nopt) and np.all(pr >= 0) and np.allclose(pr.sum(1), 1.0, atol=1e-6)
        assert (choices >= 0).all() and (choices < nopt).all()
        assert np.all(pr.max(1) - pr[np.arange(n), choices] < 1.0e-6)
        if verify:
            assert meta["order"] == hx([name] * n)
            valid = np.stack((1 - p.ok[name], p.ok[name]), axis=1)
            cache[name] = pr[:, 1]
        else:
            m, s = name.rsplit("_", 1)
            order = [order_for(task, r["id"], m, int(s)) for r in p.rows]
            assert meta["order"] == hx(order)
            names = [m, *FIXED]
            ix = np.array([[names.index(x) for x in v] for v in order])
            valid = np.take_along_axis(np.stack([p.ok[x] for x in names], axis=1), ix, axis=1)
            sorted_probs = np.zeros_like(pr)
            np.put_along_axis(sorted_probs, ix, pr, axis=1)
            # Keep the original argmax at native precision on rounded ties.
            winner = ix[np.arange(n), choices]
            sorted_probs[np.arange(n), winner] += 1.0e-9
            cache[name] = sorted_probs
        assert all(r["passed"] == np.flatnonzero(v).tolist() for r, v in zip(rows, valid, strict=True))
        assert np.array_equal([r["correct"] for r in rows], valid[np.arange(n), choices])
        files[name] = meta["prompt_digest"]
        times[name] = [meta["tokens"], record["seconds"]]
    assert len(cache) == (6 if verify else 12)
    out = {}
    for m in TEST[task]:
        if verify:
            # The tie rule for independent and averaged scores uses a fixed
            # lexicographic solver priority, independent of correctness.
            a = np.stack([cache[x] for x in [m, *FIXED]], axis=1)
            out[m] = np.broadcast_to(a, (4, *a.shape))
        else:
            out[m] = np.stack([cache[f"{m}_{s}"] for s in range(4)])
    link = dict(
        sha=sha256_file(root / "complete.json"),
        training=finish["fit"],
        calls=calls,
        times=times,
        fit=stage["fit"],
        stats=stage["stats"],
        prompts_digest=hx(files),
    )
    return out, link


def argmax(scores, names):
    idx = np.argsort(np.asarray(names))
    return idx[np.argmax(scores[..., idx], axis=-1)]


def evaluate(probabilities, valid, ok, names, mask):
    # Four slots x items x candidate identities.
    feasible = valid.astype(bool)
    eligible = (
        np.where(feasible.any(axis=1, keepdims=True), feasible, True)
        if mask
        else np.ones_like(valid, bool)
    )
    choice = argmax(np.where(eligible, probabilities, -1), names)
    outcome = ok[np.arange(ok.shape[0]), choice]
    avg_choice = argmax(np.where(eligible, probabilities.mean(0), -1), names)
    outputs = dict(
        average=outcome.mean(0),
        pooled=ok[np.arange(len(ok)), avg_choice],
        consistency=(choice == choice[0]).all(0),
        designated_rate=(choice == 0).mean(0),
    )
    for s in range(4):
        outputs[f"slot{s}"] = outcome[s]
    for i, j in itertools.combinations(range(4), 2):
        outputs[f"gap{i}{j}"] = outcome[i] - outcome[j]
        outputs[f"switch{i}{j}"] = choice[i] != choice[j]
    return outputs


def fixed_baselines(p, m, signals=None):
    names = [m, *FIXED]
    n = len(p.rows)
    answer = {k: p.ok[k] for k in names}
    ranked, feasible = crossfit(p, names)
    answer.update(
        dict(
            crossfit_solo=ranked,
            crossfit_fallback=feasible,
            oracle=np.maximum.reduce([p.ok[k] for k in names]),
        )
    )
    fallback = {}
    for order in itertools.permutations(names):
        outcome = np.zeros(n, int)
        for k in order[::-1]:
            outcome = np.where(p.signal[k], p.ok[k], outcome)
        fallback["-".join(order)] = outcome
    priority = max(fallback, key=lambda k: int(fallback[k].sum()))
    answer["best_fixed_fallback"] = fallback[priority]
    if signals is not None:
        vote = np.zeros(n, int)
        for group in np.unique(p.cluster):
            test = p.cluster == group
            order = sorted(names, key=lambda z: (-p.ok[z][~test].mean(), z))
            for i in np.flatnonzero(test):
                valid = [x for x in order if signals[x][i] is not None] or order[:1]
                counts = Counter(signals[x][i] for x in valid)
                vote[i] = p.ok[max(valid, key=lambda x: counts[signals[x][i]])][i]
        answer["vote"] = vote
    win = max(answer.keys() - {"oracle"}, key=lambda k: (int(answer[k].sum()), k))
    metrics = dict(
        solved={k: int(v.sum()) for k, v in answer.items()},
        hindsight_order=priority,
        fixed_counts={k: int(v.sum()) for k, v in fallback.items()},
        best=win,
        n=n,
    )
    return metrics, answer


def as_stats(data, cluster, nboot=4000):
    # Vectorized paired resampling of training seeds and task clusters.
    rng = np.random.default_rng(140611)
    u, index = np.unique(cluster, return_inverse=True)
    groups = np.eye(len(u))[index]
    s = len(next(iter(data.values())))
    w = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=nboot).astype(float)
    sw = rng.multinomial(s, np.ones(s) / s, size=nboot).astype(float) / s
    denom = w @ np.bincount(index)
    result = {}
    entries = list(data)
    for i in range(0, len(entries), 80):
        ks = entries[i : i + 80]
        a = np.array([data[k] for k in ks], float)
        count = a @ groups
        b = (w @ count.reshape((-1, len(u))).T).reshape(nboot, len(ks), s)
        draw = 100 * (b * sw[:, None, :]).sum(2) / denom[:, None]
        ci = np.percentile(draw, [2.5, 97.5], axis=0)
        for j, k in enumerate(ks):
            result[k] = dict(
                point=100 * a[j].mean(), ci95=ci[:, j].tolist(), by_seed=(100 * a[j].mean(1)).tolist()
            )
    return result


def report(task, reader, seeds, arms, tag):
    p = load_panel(task, models=FIXED + TEST[task])
    signals = None
    if task == "bird":
        signals, checks = vote_keys(p, task)
        assert not any(a["n_different"] for a in checks.values())
    b = {}
    refs = {}
    records = {}
    for m in TEST[task]:
        b[m], refs[m] = fixed_baselines(p, m, signals)
    series = {}
    for seed in seeds:
        match = []
        all_fit = []
        for arm in arms:
            actual_seed = 140601 if arm in ("base", "verify_base") else seed
            model, key = load_run(tag, task, reader, arm, actual_seed, p)
            records[f"{arm}_{actual_seed}"] = key
            if key["stats"]:
                st = key["stats"]
                all_fit.append((key["fit"], st["init"], st["lr"], st["rank"]))
                if arm != "verify":
                    match.append(
                        (
                            key["prompts_digest"],
                            [
                                st[k]
                                for k in ["n", "order", "steps", "valid", "tokens", "prompt_digest"]
                            ],
                        )
                    )
            for m in TEST[task]:
                names = [m, *FIXED]
                ok = np.stack([p.ok[k] for k in names], axis=1)
                valid = np.stack([p.signal[k] for k in names], axis=1)
                for flag, policy in [(False, "free"), (True, "feasible")]:
                    v = evaluate(model[m], valid, ok, names, flag)
                    for k in ["average", "pooled"]:
                        v[k + "_vs_best"] = v[k] - refs[m][b[m]["best"]]
                        v[k + "_vs_crossfit"] = v[k] - refs[m]["crossfit_fallback"]
                        v[k + "_vs_best_fixed"] = v[k] - refs[m]["best_fixed_fallback"]
                    for k, x in v.items():
                        series.setdefault((arm, m, policy, k), []).append(x)
        assert all(t == match[0] for t in match) and all(t == all_fit[0] for t in all_fit)
    for k in series:
        series[k] = np.asarray(series[k], float)
    for m, policy in itertools.product(TEST[task][1:], ["free", "feasible"]):
        for arm in arms:
            get = lambda member, k: series[arm, member, policy, k]
            for k in ["average", "pooled", "slot0", "slot1", "slot2", "slot3", "gap03"]:
                series[arm, m, policy, "gain_" + k] = get(m, k) - get("gr8", k)
        if "first" in arms and "last" in arms:
            series["contrast", m, policy, "interaction"] = (
                series["first", m, policy, "gain_gap03"] - series["last", m, policy, "gain_gap03"]
            ) / 2
    summary = {}
    for (a, m, pol, k), v in as_stats(series, p.cluster).items():
        summary.setdefault(a, {}).setdefault(m, {}).setdefault(pol, {})[k] = v
    for m in TEST[task]:
        print(m, b[m]["solved"])
        for a in arms:
            print(
                a,
                *[
                    round(summary[a][m][k][n]["point"], 2)
                    for k in ["free", "feasible"]
                    for n in ["average", "pooled"]
                ],
            )
    return dict(
        task=task,
        reader=reader,
        seeds=seeds,
        arms=arms,
        tag=tag,
        sources=p.hashes,
        record=records,
        baselines=b,
        comparison=summary,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("task", choices=TEST)
    a.add_argument("reader")
    a.add_argument("--seeds", default="140601")
    a.add_argument("--arms", default=",".join(ARMS))
    a.add_argument("--tag", default="screen")
    args = a.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    arms = args.arms.split(",")
    record = report(args.task, args.reader, seeds, arms, args.tag)
    f = (
        REPORT
        / "competition"
        / args.tag
        / f"{args.task}_{args.reader}_{len(seeds)}s_{'-'.join(arms)}.json"
    )
    save_json(f, record, overwrite=True)
