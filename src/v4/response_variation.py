"""Cross-seed energy decomposition for a fixed preference intervention."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import counterfactual_score as cf, uf_lexical as lex

PLAN = "e674463826790b5567d536ac90f220f0316a0d8437b3c3505985b49bf98f54e5"


def squared(x):
    """Rows are comparisons. Columns are three independently randomized paired runs."""
    assert len(x) > 0 and x.shape[1] == 3 and np.isfinite(x).all()
    return x.T @ x / len(x)


def incidence(pairs):
    roster, pos = np.unique(pairs.ravel(), return_inverse=True)
    m = np.eye(len(roster))
    a, b = pos.reshape(-1, 2).T
    assert (a != b).all()
    return m[a] - m[b]


def remove(x, y):
    """Residual of matrix y on the column space of fixed features x."""
    z, _, r, _ = np.linalg.lstsq(x, y, rcond=1e-11)
    v = y - x @ z
    assert np.isfinite(v).all()
    return v, int(r)


def pair_constant(pairs, values):
    _, groups = np.unique(np.sort(pairs, axis=1), return_inverse=True, axis=0)
    groups = groups.reshape(-1)
    counts = np.bincount(groups)
    orient = np.where(pairs[:, 0] < pairs[:, 1], 1.0, -1.0)[:, None]
    sums = np.zeros((len(counts), values.shape[1]))
    np.add.at(sums, groups, orient * values)
    return orient * (sums / counts[:, None])[groups], len(counts)


def table(s, total):
    diag = s.diagonal()
    off = s[np.triu_indices(3, 1)]
    baseline = total[np.triu_indices(3, 1)]

    def ratio(x, y):
        return float(x / y) if y > 0 else None

    return dict(
        average_power=float(diag.mean()),
        average_cross=float(off.mean()),
        power=diag.tolist(),
        cross=off.tolist(),
        power_fraction=ratio(diag.mean(), np.trace(total) / 3),
        fraction=ratio(off.mean(), baseline.mean()),
        separate=[ratio(x, y) for x, y in zip(off, baseline, strict=True)],
    )


def study(pairs, z, features):
    """Fixed projections. No sorting by the observed outcomes."""
    assert z.shape == features.shape == (len(pairs), 3)
    d = incidence(pairs)
    outside, rank = remove(d, z)
    source = z - outside
    joined = np.column_stack([z, features])
    fitted, n = pair_constant(pairs, joined)
    arbitrary = fitted[:, :3]
    rest = joined - fitted
    within = rest[:, :3]
    terms = dict(
        total=z, source=source, extra_pair=arbitrary - source, any_pair=arbitrary, within=within
    )
    ranks = dict(source=rank, any_pair=n)
    for label, subset in [("length", slice(3, 5)), ("lexical", slice(5, 6)), ("joint", slice(3, 6))]:
        residual, dim = remove(rest[:, subset], within)
        ranks[label] = dim
        terms[label] = within - residual
        terms[label + "_residual"] = residual
    g = {k: squared(v) for k, v in terms.items()}
    np.testing.assert_allclose(
        g["total"], g["source"] + g["extra_pair"] + g["within"], atol=1e-10, rtol=1e-8
    )
    np.testing.assert_allclose(g["total"], g["any_pair"] + g["within"], atol=1e-10, rtol=1e-8)
    for label in ("length", "lexical", "joint"):
        np.testing.assert_allclose(
            g["within"], g[label] + g[label + "_residual"], atol=1e-10, rtol=1e-8
        )
    summaries = {k: table(t, g["total"]) for k, t in g.items()}
    return dict(n=len(z), dimensions=ranks, components=summaries)


def measurement(task, rows, scores, clipped):
    p, _ = lex.read(task)
    if len(rows) != len(p["scores"]):
        assert task == "strict" and len(rows) == 1687
        take = np.array([r["unique"] for r in cf.d.origin.read()["strict"]])
        p = {k: w[take] for k, w in p.items()}
    assert len(rows) == len(p["scores"]) == len(clipped)
    ids = np.array([i for i, r in enumerate(rows) if r.get("ok", True) and len(set(r["models"])) == 2])
    authors = np.asarray([rows[i]["models"] for i in ids])
    lens = p["lengths"][ids].astype(float)
    assert lens.min() > 0
    f = np.stack([v[:, 0] - v[:, 1] for v in (lens, np.log(lens), p["scores"][ids])], axis=-1)
    limit = np.quantile(lens.max(1), 0.95)
    masks = {
        "all": np.ones(len(ids), bool),
        "comparable": ~clipped[ids].astype(bool)
        & ~p["clip"][ids].any(1)
        & (4 * lens.max(1) <= 5 * lens.min(1)),
        "trimmed": lens.max(1) <= limit,
    }
    links = [("priority", "released", "reversed")]
    if "random" in scores:
        links.append(("control", "random", "tie_aware"))
    output = {}
    for label, a, b in links:
        z = (scores[a][:, ids] - scores[b][:, ids]).T
        slices = {k: study(authors[q], z[q], f[q]) for k, q in masks.items()}
        slices["sign"] = study(authors, np.sign(z), f)
        output[label] = slices
        c = slices["all"]["components"]
        print(
            task,
            label,
            len(z),
            *[round(c["total"][k], 6) for k in ("average_power", "average_cross")],
            *[
                None if c[k]["fraction"] is None else round(c[k]["fraction"], 4)
                for k in ("source", "extra_pair", "within", "joint_residual")
            ],
            flush=True,
        )
    return dict(maximum_at_95=float(limit), effects=output)


def analyze(mode):
    assert sha256_file(cf.ROOT / "prereg/v4_residual_order.md") == PLAN
    if mode == "archive":
        bank, receipts = cf.archive(3)
    elif mode == "external":
        bank, receipts = cf.external(3, True)
    else:
        bank, receipts = cf.natural(mode, 3)
    panels = {k: measurement(k, *v) for k, v in bank.items()}
    item = dict(
        mode=mode,
        lock=PLAN,
        receipts=receipts,
        lexical=sha256_file(lex.LOCK),
        panels=panels,
        programs=[sha256_file(x.__file__) for x in (cf, lex)] + [sha256_file(__file__)],
    )
    target = cf.DIR / ("variation_" + mode + ".json")
    if target.exists():
        assert load_json(target) == item
    else:
        save_json(target, item)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=cf.MODES)
    analyze(cli.parse_args().mode)
