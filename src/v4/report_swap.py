"""Analytic and simulated performance of common matched-cost evaluation designs."""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import swap_data as d
from . import swap_score as s
from . import leader_transfer, style_score
import swap
import match


def scalars():
    new = leader_transfer.scores()
    out = {}
    base = None
    for t in d.PPE:
        x, meta = d.d.ppe.load(d.d.PPE, t)
        if base is None:
            base = meta["models"][:-1]
        assert base == meta["models"][:-1]
        all_scores = np.concatenate([x["scores"][:, :, :-1], new[t]], axis=-1)
        pos, neg, _ = match.slots(x["y"], x["original"])
        ix = np.arange(len(pos))[:, None]
        a, b = all_scores[ix, pos], all_scores[ix, neg]
        out[t] = individual(a, b)
    rmb = np.stack(
        [style_score.evidence(k, "rmb", verify=True)[0]["rmb"] for k in new["names"]],
        axis=2,
    )
    assert rmb.shape == (1327, 6, 3)
    out["rmb"] = individual(rmb[:, :3], rmb[:, 3:])
    structure = {k: sha256_file(d.d.PUBLIC / (k + ".json")) for k in ["ppe", "style"]}
    return out, base + new["names"], new["names"], structure


def individual(a, b):
    """Scalar PPE tie goes to the right response."""
    margin = a[:, :, None, :] - b[:, None, :, :]
    return np.stack([margin > 0, margin >= 0], axis=3).astype(float)


def joint():
    tables = {}
    checked = {}
    for t in d.TASKS:
        cols = []
        for who in d.PRIMARY:
            values, ok, key = s.check(who, t)
            if not ok.all():
                raise ValueError(
                    "Partial enrollment needs separate common and feasible-support tables"
                )
            assert len(values) == len(ok)
            checked[f"{who}_{t}"] = key
            cols.append(values.astype(float))
        raw = np.stack(cols, axis=4)
        tables[t] = raw * np.array([1, -1])[None, None, None, :, None]
    return tables, list(d.PRIMARY), list(d.PRIMARY), checked


def apply(tables, rule):
    if rule == "soft":
        return {t: 1 / (1 + np.exp(-np.clip(z, -90, 90))) for t, z in tables.items()}
    if rule == "near":
        return {t: 0.5 * (1 + np.sign(z) * (abs(z) > 0.25)) for t, z in tables.items()}
    if rule == "scalar":
        return tables
    assert rule == "primary"
    return {t: (1 + np.sign(z)) / 2 for t, z in tables.items()}


def static(cells, orig=None):
    means = cells.mean((0, 1, 2))
    delta = cells - 0.5
    strict = delta[..., 0, :] * delta[..., 1, :]
    score = dict(
        by_side=means.T.tolist(),
        mean=means.mean(0).tolist(),
        orientation_gap=(means[0] - means[1]).tolist(),
        ties=(cells == 0.5).mean((0, 1, 2, 3)).tolist(),
        consistent=(strict > 0).mean((0, 1, 2)).tolist(),
        inconsistent=(strict < 0).mean((0, 1, 2)).tolist(),
        a_credit=((1 + means[0] - means[1]) / 2).tolist(),
    )
    if orig is not None:
        row = np.arange(len(cells))[:, None]
        pick = np.arange(cells.shape[1])
        chosen = cells[row, pick, pick, (~orig).astype(int)]
        score.update(
            recorded=chosen.mean((0, 1)).tolist(),
            recorded_mirror=cells[:, pick, pick].mean((0, 1, 2)).tolist(),
        )
    return score


def collect(tables, rule):
    simulate = rule in ("scalar", "primary")
    rng = np.random.default_rng(swap.SEED) if simulate else None
    panels = {t: swap.panel(tables[t], rng) for t in d.TASKS}
    panels["macro"] = swap.merge([panels[t] for t in d.PPE])
    domain = [r["domain"].split("-")[0] for r in d.d.rmb()]
    for key in sorted(set(domain)):
        panels["rmb_" + key] = swap.panel(tables["rmb"][np.array(domain) == key], rng)
    out = {}
    for t, panel in panels.items():
        groups = dict(all=list(range(len(panel["target"]))))
        fixed = {}
        if t in d.PPE:
            x, _ = d.d.ppe.load(d.d.PPE, t)
            fixed = static(tables[t], match.slots(x["y"], x["original"])[2])
        elif t == "rmb":
            fixed = static(tables[t])
        elif t.startswith("rmb_"):
            fixed = static(tables["rmb"][np.array(domain) == t[4:]])
        if rule == "scalar" and not t.startswith("rmb"):
            groups.update(original=list(range(13)), added=[13, 14, 15])
        if fixed:
            np.testing.assert_allclose(
                fixed["mean"], panel["target"], atol=2e-12, rtol=0
            )
        out[t] = dict(
            n=panel["n"],
            summary=fixed,
            max_error=panel["max_error"],
            lists={k: swap.summary(panel, ids) for k, ids in groups.items()},
        )
        z = out[t]["lists"]["all"]
        print(
            t,
            rule,
            z["positive"],
            z["negative"],
            z["median"],
            z["first_pair"],
            flush=True,
        )
    return out


def run(mode, check):
    assert swap.PROTOCOL == d.PLAN == sha256_file(d.ROOT / "prereg/v4_swap.md")
    raw, ppe, rmb, source = scalars() if mode == "scalar" else joint()
    rules = ("scalar",) if mode == "scalar" else ("primary", "soft", "near")
    results = {rule: collect(apply(raw, rule), rule) for rule in rules}
    flags = {}
    if mode == "joint":
        for goal in (0, 0.25):
            flags[str(goal)] = all(
                results["primary"][t]["lists"]["all"]["median"] > goal
                for t in ("macro", "rmb")
            )
    else:
        old = load_json(d.VISIBLE.parent / "ppe.json")
        earlier = load_json(d.VISIBLE.parent / "variance.json")
        new = load_json(d.d.PUBLIC / "ppe.json")
        for t in d.PPE:
            z = results["scalar"][t]["summary"]
            before = old["panels"][t]["values"]
            np.testing.assert_allclose(
                z["recorded"][:13],
                np.array(before["released"][:13]) / 100,
                atol=2e-13,
                rtol=0,
            )
            np.testing.assert_allclose(
                z["recorded"][13:],
                new["tables"][t]["accuracy"]["released"],
                atol=2e-13,
                rtol=0,
            )
            np.testing.assert_allclose(
                z["mean"],
                np.array(earlier["results"][t]["scores"]["all_observed"]) / 100,
                atol=2e-13,
                rtol=0,
            )
    doc = dict(
        protocol=d.PLAN,
        ppe=ppe,
        rmb=rmb,
        source=source,
        method=sha256_file(__file__),
        designs=sha256_file(swap.__file__),
        numpy=np.__version__,
        seed=swap.SEED,
        draws=swap.DRAWS,
        tested=flags,
        results=results,
    )
    f = d.VISIBLE / (mode + ".json")
    if check or f.exists():
        assert load_json(f) == doc
    else:
        print(save_json(f, doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("scalar", "joint"))
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
