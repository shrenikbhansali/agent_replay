"""Independently check measured units against the archived schedule and summarize signal."""

import argparse
from math import sqrt
import os
import numpy as np
from tiebench import hx, sha256_file, model_path, save_json, load_json
from . import gradient_share as g, REPORT

OUT = REPORT / "signals"


def validate(cfg, data, point, folder, ref, source):
    from transformers import AutoTokenizer

    assert (
        data["config"] == cfg
        and data["source"] == source
        and data["protocol"] == g.LOCK
    )
    assert data["program"] == sha256_file(g.__file__)
    assert data["point"] == point and not data["tf32"]
    assert data["job"] != os.environ["SLURM_JOB_ID"]
    assert data["initial"] == ref["initial"] and data["archive_equal"] == (
        ref[point] == data["checkpoint"]
    )
    if point == "initial":
        assert data["archive_equal"]
    assert data["contract"] == hx(ref["contract"])
    tok = AutoTokenizer.from_pretrained(
        model_path(cfg["reader"]), local_files_only=True
    )
    rows, proof = g.td.training(cfg, tok)
    assert proof == ref["contract"]
    r = data["measurement"]
    assert len(rows) == 4 * len(r["items"])
    ids = []
    tie = []
    for n, x in enumerate(r["items"]):
        group = rows[n * 4 : n * 4 + 4]
        assert x["den"] == sum(len(t) for _, t, _ in rows[n // 2 * 8 : n // 2 * 8 + 8])
        assert n == x["unit"]
        p, a, _ = group[0]
        q, b, _ = group[3]
        changed = [i for i, v in enumerate(zip(a, b)) if v[0] != v[1]]
        assert x["j"] == (changed[0] if changed else None)
        eligible = len(changed) >= 2
        if eligible:
            assert x["k"] in changed[1:]
        else:
            assert x["k"] is None
        m = min(len(a), len(b))
        assert m == x["m"] and p != q
        regs = x["regions"]
        ls = sum(len(t) for _, t, _ in group)
        assert regs["total"][0] == ls
        for value in regs.values():
            count, mass, signed = value
            assert count >= 0 and mass >= 0 and abs(signed) <= mass + 1e-4
        for z in [0, 1]:
            expected = sum(regs[k][z] for k in ["single", "prefix", "first", "later"])
            assert abs(expected - regs["total"][z]) < 1e-4 * max(1, expected)
        if changed:
            ids.append(n // 2)
            tie.append(x)
            j = changed[0]
            assert regs["prefix"][0] == 4 * j and regs["first"][0] == 4
            assert regs["next"][0] == 4 * int(j + 1 < m)
            assert regs["hard"][0] == regs["paired_first"][0] == 4 * int(eligible)
            assert regs["later"][0] == ls - 4 * (j + 1)
            assert abs(regs["first"][2] - x["logit"] - x["error"]) < 1e-7
            if eligible:
                assert regs["first"] == regs["paired_first"]
                np.testing.assert_array_equal(x["gram"][0], x["gram"][4])
        else:
            assert "gram" not in x and regs["single"][0] == ls
    assert len(tie) == proof["counts"]["tie"]
    assert sorted(set(ids)) == [x[0] for x in r["steps"]]
    if point == "final":
        init = load_json(folder / "initial.json")["measurement"]
        assert [z["k"] for z in r["items"]] == [z["k"] for z in init["items"]]
    return tie


def scalar(x):
    return float(x) if x is not None else None


def cos(x, a, b):
    return (
        scalar(x[a, b] / sqrt(x[a, a] * x[b, b]))
        if x[a, a] > 0 and x[b, b] > 0
        else None
    )


def summarize(data, ties):
    r = data["measurement"]
    names = g.CONTRAST
    ncol = len(names)
    H = np.asarray(r["halves"], float)
    G = H.reshape(2, ncol, 2, ncol).sum(axis=(0, 2))
    T = np.asarray([x["gram"] for x in ties])
    S = np.asarray([x[1] for x in r["steps"]])
    for mat in [G, H, T, S]:
        assert np.isfinite(mat).all()
        np.testing.assert_allclose(mat, np.swapaxes(mat, -1, -2), rtol=1e-5, atol=1e-7)
        assert (mat.diagonal(axis1=-1, axis2=-2) >= -1e-9).all()
        norms = np.maximum(1, np.abs(mat).max(axis=(-2, -1)))
        assert (np.linalg.eigvalsh(mat)[..., 0] >= -1e-4 * norms).all()
    R = {k: np.array([u["regions"][k] for u in r["items"]], float) for k in g.REGIONS}
    bills = {}
    for k, x in R.items():
        n, ce, signed = x.sum(axis=0)
        bills[k] = dict(
            n=int(n),
            nll=float(ce),
            per_token=scalar(ce / n) if n else None,
            of_total=scalar(ce / R["total"][:, 1].sum()),
            signed_sum=float(signed),
            abs_signed=float(np.abs(x[:, 2]).sum()),
        )
    # Maximal training logit errors from numerically different evaluations of the same prefix.
    alias = {k: max(abs(z[k]) for z in ties) for k in ["error", "score", "normalizer"]}
    metrics = {}
    for i, k in enumerate(names):
        tie = np.sqrt(T[:, i, i])
        step = np.sqrt(S[:, i, i])
        net = sqrt(G[i, i])
        assert net <= tie.sum() * 1.0001
        metrics[k] = dict(
            net=net,
            half_cos=cos(H, i, i + ncol),
            sum_tie_norm=scalar(tie.sum()),
            rms_tie=sqrt((tie**2).mean()),
            rms_step=sqrt((step**2).sum() / (len(r["items"]) // 2)),
            median_tie=scalar(np.median(tie)),
            max_tie=scalar(tie.max()),
            alignment=scalar(net / tie.sum()) if tie.sum() else None,
            cos_first=cos(G, i, 0),
        )
    comps = {}
    for a, b in (("first", "later"), ("first", "next"), ("paired_first", "hard")):
        u, v = names.index(a), names.index(b)

        def ratio(x, y):
            return scalar(x / (x + y)) if x + y > 0 else None

        comps[a + "_" + b] = dict(
            share=ratio(metrics[a]["net"], metrics[b]["net"]),
            cos=cos(G, u, v),
            nll_share=ratio(bills[a]["nll"], bills[b]["nll"]),
            rms_share=ratio(metrics[a]["rms_step"], metrics[b]["rms_step"]),
            tie_share=ratio(metrics[a]["sum_tie_norm"], metrics[b]["sum_tie_norm"]),
            wins_tie=int((T[:, u, u] > T[:, v, v]).sum()),
            wins_step=int((S[:, u, u] > S[:, v, v]).sum()),
            ties=len(T),
            steps=len(S),
        )
    return dict(
        loss=bills,
        gradients=metrics,
        contrasts=comps,
        eligible=sum(x["k"] is not None for x in ties),
        first_nll_on_ties=bills["first"]["nll"]
        / (bills["total"]["nll"] - bills["single"]["nll"]),
        numerical=alias,
        gram=G.tolist(),
    )


def report(mode, reader, seed, point, check):
    folder, cfg, ref, source = g.setup(mode, reader, seed)
    path = folder / (point + ".json")
    data = load_json(path)
    ties = validate(cfg, data, point, folder, ref, source)
    proof = summarize(data, ties)
    out = dict(
        config=cfg,
        source=sha256_file(path),
        program=sha256_file(__file__),
        counter=data["program"],
        protocol=g.LOCK,
        gpu=data["gpu"],
        fits=source,
        source_job=data["job"],
        final_or_initial=point,
        same_weights=data["archive_equal"],
        weights=data["checkpoint"],
        parameters=data["measurement"]["nparam"],
        measured=True,
        **proof,
    )
    dest = OUT / (folder.name + "_" + point + ".json")
    if not check and not dest.exists():
        save_json(dest, out)
    assert load_json(dest) == out
    print(
        "checked",
        folder.name,
        point,
        proof["contrasts"]["first_later"],
        proof["numerical"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=g.td.SPLITS)
    p.add_argument("reader", choices=g.td.READERS)
    p.add_argument("point", choices=["initial", "final"])
    p.add_argument("--seed", type=int, default=142701)
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
