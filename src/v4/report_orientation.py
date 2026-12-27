"""Treat validation prompts and paired histories as the two resampling units."""

from itertools import combinations
import argparse

import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import orientation_bank as bank, context_bank as uncut
from . import orientation_fit as trial, context_fit as full

DRAWS = 10000
MODES = ("short", "full", "rescore", "balance")
MAIN = ("min", "higher")
SPECIAL = ("valid", "hs2", "arena")
PANELS = (*bank.TRAIN, "dominated", *bank.SLICES)


def group_score(x, group):
    # x is a fit x example array of fractions, or differences of fractions.
    x = np.asarray(x, dtype=float)
    keys, ix, n = np.unique(group, return_inverse=True, return_counts=True)
    assert x.ndim == 2 and x.shape[1] == len(group) > 0 and len(x) > 0
    grouped = np.zeros((len(keys), len(x)))
    np.add.at(grouped, ix.reshape(-1), x.T)
    return 100.0 * grouped / n[:, None]


def summarize(x, group, draws=0):
    """Multinomial on distinct prompt vectors is the exact prompt bootstrap law."""
    mat = group_score(x, group)
    h, s = mat.shape
    per_fit = mat.mean(0)
    point = per_fit.mean()
    rec = dict(
        n=len(group),
        prompts=h,
        point=float(point),
        micro=float(100 * np.mean(x)),
        per_fit=per_fit.tolist(),
        seed_range=np.array([min(per_fit), max(per_fit)]).tolist(),
        prompt_se=float(mat.mean(1).std(ddof=1) / np.sqrt(h)) if h > 1 else None,
    )
    if not draws:
        return rec
    y, counts = np.unique(mat, axis=0, return_counts=True)
    rng = np.random.default_rng(146209)
    seeds = rng.multinomial(s, np.ones(s) / s, size=draws) / s
    # All columns for a prompt share one draw weight across the paired fits.
    prompt = rng.multinomial(h, counts / h, size=draws) @ y / h
    joint = (seeds * prompt).sum(axis=1)

    def intervals(v):
        return {
            k: np.quantile(v, [a, 1 - a]).tolist()
            for k, a in (("ci95", 0.025), ("ci975", 0.0125), ("ci9875", 0.00625))
        }

    rec.update(resamples=draws, **intervals(joint), prompt_only=intervals(prompt.mean(1)))
    return rec


def wins(x):
    return (1 + np.sign(x)) * 0.5


def strata(k, x, ids, subsets):
    p = ids
    lens = (np.diff(x["offset"]) - x["q"])[p]
    i, j = lens.T
    eq = i == j
    gap = i - j
    masks = dict(
        all=np.ones(len(i), bool),
        near=10 * np.abs(gap) <= np.maximum(i, j),
        left_longer=gap > 0,
        left_shorter=gap < 0,
        equal=eq,
        uncut=~x["clip"][p].any(1),
    )
    if k == "reward":
        for n, tag in enumerate(subsets):
            masks["subset_" + tag] = x["reward_classes"] == n
    return masks, gap


def delta(a, data, doc, mean):
    """a maps model name to fit x continuation sums relative to the same reference."""
    i, j = doc.T
    lens = np.diff(data["offset"]) - data["q"]
    assert np.all(lens > 0)
    result = {}
    for name, y in a.items():
        v = y / lens[None, :] if mean else y
        z = v[:, i] - v[:, j]
        assert np.isfinite(z).all()
        result[name] = wins(z)
    return result


def panel(k, x, subsets, policies, draws=DRAWS):
    pairs = x[k]
    if len(pairs) == 0:
        return {}
    masks, gap = strata(k, x, pairs, subsets)
    group = x["group"][pairs[:, 0]]
    assert np.array_equal(group, x["group"][pairs[:, 1]])
    s = len(policies["min"])
    out = {}
    for mode in ("total", "mean"):
        v = delta(policies, x, pairs, mode == "mean")
        v["longer"] = np.broadcast_to(wins(gap), (s, len(gap)))
        v["shorter"] = 1 - v["longer"]
        contrasts = {k: z for k, z in v.items()}
        for left, right in combinations(policies, 2):
            if left == "min":
                left, right = right, left
            contrasts[left + "_minus_" + right] = v[left] - v[right]
        for a in MAIN:
            if a in v:
                contrasts[a + "_minus_longer"] = v[a] - v["longer"]
                contrasts[a + "_minus_shorter"] = v[a] - v["shorter"]
        out[mode] = {}
        for label, m in masks.items():
            if not m.any():
                continue
            estimates = {}
            for tag, y in contrasts.items():
                primary = tag in ("higher_minus_min", "higher_minus_longer", "higher", "min")
                resample = label == "all" or (
                    k in SPECIAL and label in ("near", "left_shorter", "left_longer", "uncut")
                )
                estimates[tag] = summarize(y[:, m], group[m], draws if resample and primary else 0)
            rates = {}
            if "higher" in v:
                preferred = v["higher"] - v["min"]
                rates = {
                    n: summarize(r[:, m], group[m])
                    for n, r in dict(
                        changed=np.abs(preferred), toward=preferred > 0, away=preferred < 0
                    ).items()
                }
            out[mode][label] = dict(estimates=estimates, rates=rates)
        sides = out[mode]
        if "left_longer" in sides and "left_shorter" in sides:
            out[mode]["balanced"] = {
                tag: 0.5
                * (
                    sides["left_longer"]["estimates"][tag]["point"]
                    + sides["left_shorter"]["estimates"][tag]["point"]
                )
                for tag in contrasts
            }
    return out


def load(reader, mode, n, arms):
    if mode == "short":
        a, meta, receipt = bank.read(reader)
        base = trial.reference(reader, a, receipt)
        chosen = meta["counts"]["subsets"]
    else:
        a, meta, receipt = uncut.read(reader)
        base = full.reference(reader, a, receipt)
        chosen = load_json(bank.PUBLIC / "enrollment.json")["counts"]["subsets"]
    byarm = {t: [] for t in arms}
    proofs = {}
    for seed in bank.SEEDS[:n]:
        evidence = []
        for arm in arms:
            if mode == "short":
                vec, r = trial.checked(reader, a, receipt, arm, seed, base[1])
                evidence.append((r["schedule"]["sequence"], r["initial"]))
            else:
                vec, r = full.checked(reader, a, receipt, mode, arm, seed)
                if mode != "rescore":
                    evidence.append((r["design"]["sequence"], r["initial"]))
            assert vec.shape == base[0].shape
            proofs[trial.name(arm, seed)] = r
            byarm[arm].append(vec - base[0])
        assert all(z == evidence[0] for z in evidence)
    return (
        a,
        chosen,
        {k: np.stack(v) for k, v in byarm.items()},
        dict(reference=base[1], data=receipt, policies=proofs),
    )


def context_change(x, long, reader, n):
    original, _, short, proof = load(reader, "short", n, MAIN)
    out = {}
    for k in PANELS:
        p = x[k]
        if not len(p):
            continue
        previous = original[k][x["row_" + k]]
        assert np.array_equal(previous, x["original"][p])
        g = x["group"][p[:, 0]]
        z = {}
        for mode in ("total", "mean"):
            a = delta(long, x, p, mode == "mean")
            b = delta(short, original, previous, mode == "mean")
            acc = {arm: a[arm] - b[arm] for arm in MAIN}
            z[mode] = {
                name: summarize(v, g, DRAWS)
                for name, v in {**acc, "higher_minus_min": acc["higher"] - acc["min"]}.items()
            }
            z[mode]["originally_uncut"] = int((~original["clip"][previous].any(1)).sum())
        out[k] = z
    return dict(short=proof, changes=out)


def decision(panels, n):
    out = {}
    for k in SPECIAL:
        r = panels[k]["total"]["all"]["estimates"]["higher_minus_min"]
        cutoff = "ci975" if k == "valid" else "ci9875"
        passed = n == 3 and r[cutoff][0] > 0 and min(r["per_fit"]) > 0
        out[k] = dict(metric=cutoff, passes=bool(passed), point=r["point"], lower=r[cutoff][0])
    return out


def save(out, path):
    if path.is_file():
        assert load_json(path) == out
    else:
        save_json(path, out)


def run(reader, mode, n, extra):
    arms = MAIN + tuple(extra)
    assert len(set(arms)) == len(arms) and mode in MODES and (mode == "short" or not extra)
    data, sub, vectors, proof = load(reader, mode, n, arms)
    panels = {}
    for k in PANELS:
        panels[k] = panel(k, data, sub, vectors)
        if panels[k]:
            x = panels[k]["total"]["all"]["estimates"]
            z = x["higher_minus_min"]
            print(
                k,
                z["prompts"],
                {a: round(x[a]["point"], 2) for a in (*arms, "longer")},
                "difference",
                round(z["point"], 2),
                z["ci975"],
                flush=True,
            )
    out = dict(
        arms=list(arms),
        reader=reader,
        mode=mode,
        n=n,
        program=sha256_file(__file__),
        panels=panels,
        verified=proof,
        tests=decision(panels, n),
        protocol=bank.PROTO,
        followup=uncut.PLAN if mode != "short" else None,
    )
    if mode == "rescore":
        out["context"] = context_change(data, vectors, reader, n)
    suffix = "_" + "_".join(extra) if extra else ""
    save(out, bank.PUBLIC / (f"{reader}_{mode}_{n}" + suffix + ".json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=bank.MODELS)
    p.add_argument("--mode", choices=MODES, default="short")
    p.add_argument("--n", type=int, default=3, choices=(1, 2, 3))
    p.add_argument("--extra", choices=bank.ARMS[2:], nargs="+", default=[])
    run(**vars(p.parse_args()))
