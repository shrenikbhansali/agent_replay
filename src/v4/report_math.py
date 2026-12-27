"""Independently map each selected index to a graded candidate on MATH."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import REPORT
from .math_select import CHOICE, read_solvers, order_for, random_slot, baseline
from .math_transfer import ARMS, location, source, assignment
from .report_competition import as_stats, evaluate


def regrade(rows, bank, order, entry, config):
    n = len(rows)
    assert entry["meta"]["config"] == config and entry["meta"]["order"] == hx(order)
    values = entry["scores"]
    assert [r["id"] for r in rows] == [v["id"] for v in values]
    valid = np.array([[bank[m][i]["ok"] for m in names] for i, names in enumerate(order)])
    prob = np.array([v["probs"] for v in values])
    chosen = np.array([v["pick"] for v in values])
    assert np.isin(chosen, [0, 1, 2, 3]).all() and prob.shape == (n, 4)
    assert (prob >= 0).all() and np.allclose(prob.sum(1), 1.0, atol=1.0e-6)
    assert np.all(prob.max(1) - prob[np.arange(n), chosen] < 1.0e-6)
    assert all(v["passed"] == np.flatnonzero(vv).tolist() for v, vv in zip(values, valid, strict=True))
    assert np.array_equal(valid[np.arange(n), chosen], [v["correct"] for v in values])
    prob[np.arange(n), chosen] += 1.0e-9
    return prob


def check_one(reader, arm, seed, rows, bank, refs, spec):
    root = location(reader, arm, seed)
    done = load_json(root / "complete.json")
    _, trained = source(reader, arm, seed)
    cfg = done["config"]
    assert cfg == dict(
        args=dict(reader=reader, arm=arm, seed=seed),
        ref=trained,
        sources=refs,
        assignment=sha256_file(CHOICE),
    )
    results = {}
    bill = {}
    assert len(done["files"]) == 12
    for m in spec["alternatives"]:
        names = [m, *spec["partners"]]
        out = np.zeros((4, len(rows), 4))
        for s in range(4):
            key = f"{m}_{s}"
            f = root / (key + ".json")
            assert sha256_file(f) == done["files"][key]
            data = load_json(f)
            order = [order_for(r["id"], m, s, spec["partners"]) for r in rows]
            prob = regrade(rows, bank, order, data, cfg)
            ix = np.array([[names.index(k) for k in l] for l in order])
            np.put_along_axis(out[s], ix, prob, axis=1)
            bill[key] = [data["meta"]["tokens"], data["seconds"], data["meta"]["prompt_digest"]]
        results[m] = out
    return results, dict(sha=sha256_file(root / "complete.json"), training=trained, bill=bill)


def compare(reader, seeds, arms):
    d, models = assignment()
    rows, bank, _, refs = read_solvers(False, models, include_text=True)
    assert all(v == d["sources"][k] for k, v in refs.items())
    random_order = np.array([random_slot(r["id"]) for r in rows])
    meta = {}
    baselines = {}
    scores = {}
    old = d["alternatives"][0]
    for m in d["alternatives"]:
        names = [m, *d["partners"]]
        b = baseline(bank, d["rank"], names)
        pass_count = np.sum([[r["ok"] for r in bank[k]] for k in names], axis=0)
        baselines[m] = b
        meta[m] = dict(
            hist=np.bincount(pass_count, minlength=5).tolist(),
            counts={k: int(v.sum()) for k, v in b.items()},
            models={
                k: {
                    field: sum(int(r[field]) for r in bank[k])
                    for field in ["ok", "valid", "capped", "new_tokens"]
                }
                for k in names
            },
        )
    audit = {}
    views = []
    for seed in seeds:
        for a in arms:
            actual_seed = 140101 if a == "base" else seed
            prob, link = check_one(reader, a, actual_seed, rows, bank, refs, d)
            views.append({k: v[2] for k, v in link["bill"].items()})
            assert views[0] == views[-1]
            audit[f"{a}_{actual_seed}"] = link
            for m in d["alternatives"]:
                names = [m, *d["partners"]]
                valid = np.array([[r["valid"] for r in bank[k]] for k in names]).T
                ok = np.array([[r["ok"] for r in bank[k]] for k in names]).T
                for mask, rule in [(False, "free"), (True, "parse")]:
                    z = evaluate(prob[m], valid, ok, names, mask)
                    z["random"] = np.stack([z[f"slot{k}"] for k in range(4)])[
                        random_order, np.arange(len(rows))
                    ]
                    for k in ["average", "pooled", "random"]:
                        for b in ["top", "first_valid", "plurality"]:
                            z[f"{k}_vs_{b}"] = z[k] - baselines[m][b]
                    for k, v in z.items():
                        scores.setdefault((a, m, rule, k), []).append(v)
    for key in scores:
        scores[key] = np.asarray(scores[key], float)
    for m in d["alternatives"]:
        for rule in ["free", "parse"]:
            keys = [
                "slot0",
                "slot1",
                "slot2",
                "slot3",
                "average",
                "random",
                "pooled",
                "gap03",
                "consistency",
            ]
            if m != old:
                for a in arms:
                    for k in keys:
                        scores[a, m, rule, "gain_" + k] = (
                            scores[a, m, rule, k] - scores[a, old, rule, k]
                        )
                keys = keys + ["gain_" + k for k in keys]
            if set(["original", "both", "ties", "unique"]) <= set(arms):
                for k in keys:
                    base, both, t, u = (
                        scores[a, m, rule, k] for a in ["original", "both", "ties", "unique"]
                    )
                    scores["ties_effect", m, rule, k] = (t - base + both - u) / 2
                    scores["unique_effect", m, rule, k] = (u - base + both - t) / 2
                    scores["interaction", m, rule, k] = both - u - t + base
    estimates = {}
    for (a, m, rule, k), v in as_stats(scores, [r["cluster"] for r in rows]).items():
        estimates.setdefault(a, {}).setdefault(m, {}).setdefault(rule, {})[k] = v
    for m in d["alternatives"]:
        print(m, meta[m]["counts"])
        for a in arms:
            print(
                a,
                *[
                    round(estimates[a][m]["free"][k]["point"], 2)
                    for k in ["average", "pooled", "random", "gap03"]
                ],
            )
    return dict(
        reader=reader,
        assignment=sha256_file(CHOICE),
        seeds=seeds,
        arms=arms,
        inputs=audit,
        n=len(rows),
        baselines=meta,
        stats=estimates,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader")
    p.add_argument("--seeds", default="140101")
    p.add_argument("--arms", default=",".join(ARMS))
    a = p.parse_args()
    seeds = list(map(int, a.seeds.split(",")))
    arms = a.arms.split(",")
    study = compare(a.reader, seeds, arms)
    save_json(
        REPORT / "math_transfer" / f'{a.reader}_{len(seeds)}s_{a.arms.replace(",","-")}.json',
        study,
        overwrite=True,
    )
