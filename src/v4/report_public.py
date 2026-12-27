"""Public selection comparison. Verify the released targets and every scored choice.

Development only. The paired unit is the problem, crossed with training seed.
Intervals describe the sampled problems and seeds, not the release as a whole.
"""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import ORAL, RUN, REPORT

BANK = ORAL / "e16_genselect_perm"
TRAINED = ("original", "ties", "unique", "both", "set", "uniform")


def check(reader, arm, seed, tag, unique, ties):
    folder = RUN / "gs" / tag / f"{reader}_{arm}_{seed}"
    marker = (
        folder / "complete.json" if (folder / "complete.json").is_file() else folder / "recovered.json"
    )
    info = load_json(marker)
    assert info["sha"] == sha256_file(folder / "scores.json")
    cfg = info["args"]
    assert (cfg["reader"], cfg["arm"], cfg["seed"], cfg["tag"], cfg["smoke"]) == (
        reader,
        arm,
        seed,
        tag,
        False,
    )
    assert sha256_file(BANK / "manifest.json") == info["meta"]["bank"]
    stats = info["stats"]
    if arm != "base":
        assert stats["adapter"] == sha256_file(folder / "adapter/adapter_model.safetensors")
        assert stats["seed"] == seed and stats["n"] == stats["steps"] * stats["batch"]
    data = load_json(folder / "scores.json")
    assert sorted(data) == ["released", "tied", "wf", "wl"]
    out = {}
    for view in data:
        hits = []
        credits = []
        top = []
        chosen = []
        for record, r in zip(data[view], (ties if view == "tied" else unique), strict=True):
            k = r["k"]
            assert record["id"] == r["id"] and record["k"] == k
            order = list(range(k))
            if view in ("wf", "wl"):
                (g,) = r["pass_idxs"]
                order.remove(g)
                order.insert(0 if view == "wf" else k - 1, g)
            valid = [i for i, j in enumerate(order) if j in r["pass_idxs"]]
            assert valid == record["passed"] and r["jud_idx"] in r["pass_idxs"]
            idx = record["pick"]
            prob = np.array(record["probs"])
            assert 0 <= idx < k and len(prob) == k and np.all(prob >= 0)
            assert abs(prob.sum() - 1) < 1e-6 and prob.max() - prob[idx] < 1e-6
            passed = int(order[idx] in r["pass_idxs"])
            assert passed == record["correct"]
            hits.append(passed)
            top.append(int(idx == 0))
            credits.append(prob[valid].sum())
            chosen.append(int(order[idx] == r["jud_idx"]))
        out[view] = np.asarray(hits)
        out[view + "_mass"] = np.asarray(credits)
        out[view + "_first"] = np.asarray(top)
        if view == "tied":
            out["tied_teacher"] = np.asarray(chosen)
    out["gap"] = out["wf"] - out["wl"]
    out["average"] = 0.5 * (out["wf"] + out["wl"])
    out["mass_gap"] = out["wf_mass"] - out["wl_mass"]
    return out, info, dict(receipt=marker.name, sha=sha256_file(marker), scores=info["sha"])


def factorial(values):
    for target, ref in [
        ("ties", "original"),
        ("unique", "original"),
        ("both", "original"),
        ("both", "unique"),
        ("both", "ties"),
        ("uniform", "original"),
        ("set", "original"),
        ("uniform", "both"),
        ("set", "both"),
        ("original", "base"),
        ("both", "base"),
    ]:
        values[target + "-" + ref] = values[target] - values[ref]
    values["ties_effect"] = (values["ties-original"] + values["both-unique"]) / 2
    values["unique_effect"] = (values["unique-original"] + values["both-ties"]) / 2
    values["interaction"] = values["both-unique"] - values["ties-original"]
    return values


def report(reader, seeds, tag, nboot, base_tag):
    manifest = load_json(BANK / "manifest.json")
    train, uniq, ties = [load_json(BANK / (k + ".json")) for k in ["train", "test_uniq", "test_ties"]]
    for k in ["train", "test_uniq", "test_ties"]:
        assert manifest[k + "_sha256"] == sha256_file(BANK / (k + ".json"))
    ph = lambda rows: [r["problem_hash"] for r in rows]
    assert not set(ph(train)) & set(ph(uniq + ties))
    assert all(len(r["pass_idxs"]) == 1 for r in uniq)
    assert all(len(r["pass_idxs"]) > 1 for r in ties)
    base, _, base_link = check(reader, "base", 140101, base_tag, uniq, ties)
    links = {"base": base_link}
    summaries = {}
    all_values = {}
    bills = {}
    for seed in seeds:
        common = []
        prompt = []
        valid = []
        initials = []
        links[str(seed)] = {}
        for arm in TRAINED:
            metrics, info, record = check(reader, arm, seed, tag, uniq, ties)
            links[str(seed)][arm] = record
            t = info["stats"]
            common.append(
                (info["meta"], [t[k] for k in ["order", "n", "steps", "batch", "micro", "lr", "rank"]])
            )
            assert common[0] == common[-1]
            if "init" in t:
                initials.append(t["init"])
            if arm in ("original", "set", "uniform"):
                prompt.append(t["prompt_digest"])
                valid.append(t["valid"])
                assert len(set(prompt)) == len(set(valid)) == 1
            for name, v in metrics.items():
                all_values.setdefault(name, {}).setdefault(arm, []).append(v)
        assert len(set(initials)) <= 1
        bills[str(seed)] = {
            **common[0][0],
            "n": common[0][1][1],
            "steps": common[0][1][2],
            "initializations_saved": len(initials),
        }
    rng = np.random.default_rng(140161)
    s = len(seeds)
    seed_weights = rng.multinomial(s, np.ones(s) / s, size=nboot).astype(float)
    for use_ties, items in [(True, ties), (False, uniq)]:
        keys, ix = np.unique(ph(items), return_inverse=True)
        counts = np.bincount(ix)
        k = len(keys)
        weights = rng.multinomial(k, np.ones(k) / k, size=nboot).astype(float)
        norm = s * (weights @ counts)
        for metric, d in all_values.items():
            if metric.startswith("tied") != use_ties:
                continue
            d["base"] = [base[metric]] * s
            v = factorial({arm: np.asarray(x, dtype=float) for arm, x in d.items()})
            # One matrix multiply per metric. Keep paired seeds and problems across policies.
            arrays = np.stack(list(v.values()))
            if len(items) > k:
                arrays = arrays @ np.eye(k)[ix]
            draws = (weights @ arrays.reshape(-1, k).T).reshape(nboot, len(v), s)
            draws = 100 * (draws * seed_weights[:, None, :]).sum(axis=2) / norm[:, None]
            for j, (policy, x) in enumerate(v.items()):
                summaries.setdefault(policy, {})[metric] = dict(
                    point=100 * x.mean(),
                    per_seed=(100 * x.mean(1)).tolist(),
                    ci95=np.percentile(draws[:, j], [2.5, 97.5]).tolist(),
                    ci975=np.percentile(draws[:, j], [1.25, 98.75]).tolist(),
                )
    print(reader, tag, "seeds", seeds)
    names = ["released", "wf", "wl", "gap", "average", "tied"]
    print("method", *names)
    for arm in [*TRAINED, "base", "ties_effect", "unique_effect", "interaction"]:
        print(arm, *[round(summaries[arm][m]["point"], 2) for m in names])
    return dict(
        reader=reader,
        tag=tag,
        seed_ids=seeds,
        draws=nboot,
        fit=bills,
        artifacts=links,
        items=[len(uniq), len(ties)],
        clusters=[len(set(ph(uniq))), len(set(ph(ties)))],
        intersection=len(set(ph(uniq)) & set(ph(ties))),
        stats=summaries,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader")
    p.add_argument("--tag", default="pilot")
    p.add_argument("--base-tag", default="clean")
    p.add_argument("--seeds", default="140101")
    p.add_argument("--draws", type=int, default=10000)
    args = p.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    result = report(args.reader, seeds, args.tag, args.draws, args.base_tag)
    save_json(REPORT / "gs" / args.tag / f"{args.reader}_{len(seeds)}s.json", result, overwrite=True)
