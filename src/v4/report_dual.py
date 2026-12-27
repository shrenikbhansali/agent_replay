"""Regrade the mixed workload and evaluate the conditional deployment decision."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import RUN, REPORT
from .banks import load_panel
from .dual import SUB, ARMS, TASKS
from .forecast import forecast


def outcomes(scores, p, task):
    old, new, fixed = SUB[task]
    grade = np.empty((2, 2, len(p.rows)), float)
    choice = np.empty_like(grade)
    confidence = np.empty_like(grade)
    assert set(scores) == {f"{m}_{s}" for m in [old, new] for s in range(2)}
    for j, m in enumerate((old, new)):
        for s in range(2):
            rows = scores[f"{m}_{s}"]
            assert [r["id"] for r in rows] == [str(r["id"]) for r in p.rows]
            order = [fixed, fixed]
            order[s] = m
            passed = np.array([p.ok[k] for k in order]).T
            probs = np.array([r["probs"] for r in rows])
            pick = np.array([r["pick"] for r in rows], int)
            assert np.isin(pick, [0, 1]).all() and (probs >= 0).all()
            assert np.allclose(probs.sum(1), 1, atol=1e-6)
            assert np.all(probs.max(1) - probs[np.arange(len(p.rows)), pick] < 1.0e-6)
            assert all(r["passed"] == np.flatnonzero(label).tolist() for r, label in zip(rows, passed))
            acc = passed[np.arange(len(p.rows)), pick]
            assert np.array_equal(acc, [r["correct"] for r in rows])
            grade[j, s] = acc
            choice[j, s] = pick
            confidence[j, s] = probs.max(1)
    return grade, choice, confidence


def measures(gr, ch, conf, x, y):
    v = dict(
        old=gr[0].mean(0),
        slot0=gr[0, 0],
        slot1=gr[0, 1],
        first_choice=1 - ch[0].mean(0),
        consistency=(ch[0, 0] != ch[0, 1]).astype(float),
        confidence=conf[0].mean(0),
        conflict_gap=(gr[0, 0] - gr[0, 1]) * (x - y),
        conflict_acc=gr[0].mean(0) * (x != y),
        new=gr[1].mean(0),
    )
    for s in range(2):
        v[f"gain{s}"] = gr[1, s] - gr[0, s]
    return v


def pooled_response(xyz, old):
    # Each domain has mass 1/2. Estimate the preference and conflict skill on
    # that mixture, apply these same parameters to each domain's replacement.
    rates = np.zeros(2)
    support = 0
    for task in TASKS:
        x, y, z = xyz[task]
        gr = old[task]
        rates += np.array([(gr[s] * x * (1 - y) + gr[1 - s] * y * (1 - x)).mean() for s in [0, 1]])
        support += np.mean(x != y)
    w, l = rates / support
    pred = {}
    for task in TASKS:
        x, y, z = xyz[task]
        d = (z - x).mean()
        c = np.mean(z != y) - np.mean(x != y)
        pred[task] = 50 * (d + (w - l) * d * np.array([1.0, -1.0]) + (w + l - 1) * c)
    return pred


def check(reader, seeds, arms, tag):
    banks = {t: load_panel(t, models=SUB[t]) for t in TASKS}
    xyz = {t: tuple(banks[t].ok[k] for k in (old, fixed, new)) for t, (old, new, fixed) in SUB.items()}
    values = {t: {} for t in TASKS}
    preds = {}
    links = {}
    for seed in seeds:
        common = []
        for arm in arms:
            path = RUN / "dual" / tag / f"{reader}_{arm}_{seed}"
            receipt = load_json(path / "complete.json")
            config = receipt["args"]
            assert (seed, reader, arm, tag) == tuple(
                config[k] for k in ["seed", "reader", "arm", "tag"]
            )
            assert receipt["sha"] == sha256_file(path / "scores.json")
            st = receipt["stats"]
            assert st["adapter"] == sha256_file(path / "adapter/adapter_model.safetensors")
            common.append(
                (
                    receipt["fit"],
                    receipt["eval"],
                    {
                        k: v
                        for k, v in st.items()
                        if k not in ["targets", "last_loss", "adapter", "seconds"]
                    },
                )
            )
            assert common[-1] == common[0]
            assert st["steps"] == 100 and st["n"] == 800 and st.get("init")
            links[f"{seed}_{arm}"] = dict(
                sha=sha256_file(path / "complete.json"),
                matched=receipt["fit"]["multiset"],
                init=st["init"],
                targets=st["targets"],
                proposals=st["prompt_digest"],
            )
            scores = load_json(path / "scores.json")
            old = {}
            cond = {}
            for t, p in banks.items():
                assert receipt["eval"][t]["hashes"] == p.hashes
                gr, ch, conf = outcomes(scores[t], p, t)
                x, y, z = xyz[t]
                old[t] = gr[0]
                for k, v in measures(gr, ch, conf, x, y).items():
                    values[t].setdefault((arm, k), []).append(v)
                cond[t] = np.array(forecast(x, y, z, gr[0])["pooled"])
            pooled = pooled_response(xyz, old)
            for method, pred in [("pooled", pooled), ("conditional", cond)]:
                preds.setdefault(arm, {}).setdefault(method, []).append(
                    ((pred["bird"] - pred["lcb"]) / 2).tolist()
                )
    return banks, xyz, values, preds, links


def stats(point, seeds, draws):
    return dict(
        point=float(point),
        per_seed=np.array(seeds).tolist(),
        ci90=np.percentile(draws, [5, 95]).tolist(),
        ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
        ci975=np.percentile(draws, [1.25, 98.75]).tolist(),
    )


def summarize(reader, seeds, arms, tag, nboot):
    banks, xyz, values, forecasts, links = check(reader, seeds, arms, tag)
    rng = np.random.default_rng(140410)
    s = len(seeds)
    seed_weights = rng.multinomial(s, np.ones(s) / s, size=nboot).astype(float) / s
    info = {}
    results = {}
    output = {}
    for t, p in banks.items():
        x, y, z = xyz[t]
        u, ix = np.unique(p.cluster, return_inverse=True)
        nc = len(u)
        info[t] = dict(
            n=len(p.rows),
            n_clusters=nc,
            solo=[float(100 * f.mean()) for f in (x, y, z)],
            change=100 * (z - x).mean(),
            conflicts=int((x != y).sum()),
            hashes=p.hashes,
        )
        weights = rng.multinomial(nc, np.ones(nc) / nc, size=nboot).astype(float)
        mat = np.eye(nc)[ix]
        draws = {}
        for restricted in [False, True]:
            mask = (x != y) if restricted else np.ones_like(x)
            denominator = weights @ (mask @ mat)
            assert np.all(denominator > 0)
            ks = [key for key in values[t] if key[1].startswith("conflict") == restricted]
            a = np.asarray([values[t][k] for k in ks]) * mask
            counts = a @ mat
            boot = (weights @ counts.reshape(-1, nc).T).reshape(nboot, len(ks), s)
            boot = 100 * (boot * seed_weights[:, None, :]).sum(2) / denominator[:, None]
            for j, k in enumerate(ks):
                indiv = 100 * a[j].sum(1) / mask.sum()
                draws[k] = (indiv.mean(), indiv, boot[:, j])
        results[t] = draws
    results["equal_traffic"] = {}
    for key in results["bird"]:
        a, k = key
        decision = k.startswith("gain")
        m = k.replace("gain", "decision")
        results["equal_traffic"][a, m] = tuple(
            (b + (-l if decision else l)) * 0.5
            for b, l in zip(results["bird"][key], results["lcb"][key])
        )
    for name, result in results.items():
        output[name] = {}
        if "A" in arms and "B" in arms:
            for a, k in list(result):
                if a == "A":
                    result["A-B", k] = tuple(x - y for x, y in zip(result["A", k], result["B", k]))
        for (a, k), triple in result.items():
            output[name].setdefault(a, {})[k] = stats(*triple)
    for a, d in output["equal_traffic"].items():
        print(
            a,
            {
                k: round(d[k]["point"], 2)
                for k in [
                    "old",
                    "slot0",
                    "slot1",
                    "conflict_gap",
                    "first_choice",
                    "decision0",
                    "decision1",
                ]
            },
        )
    return dict(
        reader=reader,
        seeds=seeds,
        arms=arms,
        tag=tag,
        inputs=links,
        banks=info,
        draws=nboot,
        estimates=output,
        predictions=forecasts,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader")
    p.add_argument("--seeds", default="140401")
    p.add_argument("--tag", default="main")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args()
    seeds = list(map(int, a.seeds.split(",")))
    result = summarize(a.reader, seeds, a.arms.split(","), a.tag, a.draws)
    save_json(REPORT / "dual" / a.tag / f"{a.reader}_{len(seeds)}s.json", result, overwrite=True)
