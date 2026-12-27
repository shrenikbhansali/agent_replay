"""One-policy, metadata-only estimates of symmetric preference training."""

import argparse
import numpy as np
from tiebench import load_json, hx, save_json, sha256_file
from tiebench import neutral as k
from . import ROOT, REPORT
from . import hidden_preference as h
from . import uf_checks as audit
from . import uf_design as d
from . import uf_external_data as e
from . import uf_graph_forecast as forecast
from . import uf_score as us
from . import report_graph as graph
from . import report_channels as metrics
from . import reference_curve as rc

PRE = "d90708f75dcbb9b91efa6183cf3e76910afb7a20313567363ac2e70e90b9eb29"
DIR = REPORT / "neutral"
TRIAD = ("released", "reversed", "tie_aware")
MODES = ("archive", "external", *d.MODELS)


def fixed():
    assert PRE == sha256_file(ROOT / "prereg/v4_counterfactual_score.md")
    assert graph.LOCKED == sha256_file(forecast.LOCK)
    z = load_json(forecast.LOCK)
    assert z["beta"] == h.BETA
    return z


def archive(n):
    _, history, _ = h.archive()
    raw = d.origin.read()
    scores = {}
    for t in ("ties", "strict"):
        groups, _, _, _, _, values = rc.read(t, raw[t], history)
        full = metrics.population(t)
        if t == "strict":
            full = [r for r, z in zip(full, raw[t], strict=True) if z["unique"]]
        assert list(groups) == [r["group"] for r in full]
        ref = values["zs_base", 0]

        def margin(y):
            delta = y - ref
            return h.BETA * (delta[..., 0] - delta[..., 1]) / h.SCALE

        x = {a: margin(np.stack([values[a, s] for s in h.SEEDS[:n]])) for a in h.ARMS}
        clipped = np.load(rc.NEW / "hidden" / (t + "_orientation.npz"), allow_pickle=False)["clipped"]
        if t == "strict":
            clipped = clipped[[z["unique"] for z in raw[t]]]
        scores[t] = (full, x, clipped)
    return scores, dict(scores=h.E15, alignment=sha256_file(d.origin.CARD))


def reduce(t, ref, clip, ids, z):
    full = metrics.population(t)
    assert len(ids) == len(full) and len(ref) == len(clip)
    q, r = ids.T
    x = {k: h.BETA * ((v - ref)[:, q] - (v - ref)[:, r]) for k, v in z.items()}
    return full, x, clip[ids].any(1)


def external(n, random):
    ac = h.ARMS if random else TRIAD
    base, ref_id = us.read("zs_base", 0)
    out = {}
    docs = {"source": ref_id}
    values = {}
    for key in ac:
        for seed in h.SEEDS[:n]:
            parts, record = us.read(key, seed)
            docs[f"{key}_{seed}"] = record
            values[key, seed] = parts
    for t in e.FRAMES:
        ids = np.asarray([r["which"] for r in metrics.population(t)], int)
        scores = {a: np.stack([values[a, s][t][0] for s in h.SEEDS[:n]]) for a in ac}
        ref, _, clip = base[t]
        out[t] = reduce(t, ref, clip, ids, scores)
    return out, docs


def natural(reader, n):
    ctx = audit.common(reader, False)
    values = np.stack([audit.paired(ctx, "natural", 0, s) for s in d.SEEDS[:n]])
    y = dict(
        released=values[:, 0],
        reversed=values[:, 1],
        tie_aware=np.stack([audit.arm(ctx, "natural", None, 1, s) for s in d.SEEDS[:n]]),
    )
    out = {}
    for t in d.TASKS:
        z = {a: x[:, ctx["indices"][t]] for a, x in y.items()}
        ids, ref, _, clip = audit.frame(ctx, t)
        out[t] = reduce(t, ref, clip, ids, z)
    return out, ctx["receipts"]


def summarize(x):
    p = x.mean(axis=1)
    return dict(point=float(p.mean()), per_seed=p.tolist())


def analyze(rows, z, clip, roster, vectors, draws=10000):
    ix, pairs, groups, grade, clean = metrics.comparison("h4", roster, rows)
    assert len(rows) == len(clip)
    clean = clean & ~clip[ix]
    y = {a: x[:, ix] for a, x in z.items()}
    sizes = {p.shape for p in y.values()}
    assert len(sizes) == 1 and next(iter(sizes))[1] == len(ix)
    keep = np.ones(len(ix), bool)
    selected = grade != 0
    methods = {
        name: k.offset(vectors[name], pairs)
        for name in ("zero", "linear", "degree", "exposure", "graph")
    }
    delta = methods["linear"]
    methods.update(half=delta / 2, double=delta * 2, opposite=-delta)
    direction = np.sign(delta)
    soft = y["tie_aware"]
    absolute = {}
    tests = {}
    for arm in ("released", "reversed"):
        x = y[arm]
        baseline = k.statistics(soft, x, direction)
        estimates = {}
        for name, offset in methods.items():
            adjusted = k.shift(x, offset, arm)
            val = k.statistics(soft, adjusted, direction)
            improve = baseline["disagree"] - val["disagree"]
            changed = 50 * abs(np.sign(adjusted) - np.sign(x))
            val.update(
                repaired=np.maximum(improve, 0), induced=np.maximum(-improve, 0), changed=changed
            )
            score = 50 + 50 * np.sign(adjusted) * grade
            rec = {m: summarize(s) for m, s in val.items()}
            if selected.any():
                rec["agreement"] = summarize(score[:, selected])
            estimates[name] = rec
            if name == "linear":
                for metric in ("disagree", "distance", "divergence", "favor", "square"):
                    tests[f"{arm}_{metric}"] = (val[metric] - baseline[metric], keep)
                tests[f"{arm}_accuracy"] = (50 * (np.sign(adjusted) - np.sign(x)) * grade, selected)
                tests[f"{arm}_favor_before"] = (baseline["favor"], keep)
                tests[f"{arm}_favor_after"] = (val["favor"], keep)
                for metric in ("disagree", "distance"):
                    tests[f"{arm}_clean_{metric}"] = (val[metric] - baseline[metric], clean)
                for metric in ("induced", "repaired"):
                    tests[f"{arm}_{metric}"] = (val[metric], keep)
        absolute[arm] = estimates
    paired = {}
    for name, offset in methods.items():
        vals = k.paired(soft, y["released"], y["reversed"], offset)
        adjusted = y["released"] - y["reversed"] - 2 * offset
        vals["favor"] = (
            50 * (np.sign(y["released"] - offset) - np.sign(y["reversed"] + offset)) * direction
        )
        assert np.allclose(vals["distance"], np.abs(adjusted), atol=1e-9)
        paired[name] = {label: summarize(values) for label, values in vals.items()}
    if "random" in y:
        absolute["random"] = {
            m: summarize(x) for m, x in k.statistics(soft, y["random"], direction).items()
        }
    if selected.any():
        absolute["soft_agreement"] = summarize((50 + 50 * np.sign(soft) * grade)[:, selected])
    summaries = metrics.bootstrap(groups, tests, draws)
    success = {}
    for m in ("disagree", "distance"):
        rec = summaries["released_" + m]
        success[m] = bool(rec["ci9875"][1] < 0 and max(rec["per_seed"]) < 0)
    if selected.any():
        success["utility"] = bool(summaries["released_accuracy"]["ci95"][0] > -1)
    return dict(
        n=len(ix),
        groups=len(set(groups)),
        clean=int(clean.sum()),
        graded=int(selected.sum()),
        level=absolute,
        policies=paired,
        change=summaries,
        success=success,
    )


def run(mode, n, random):
    z = fixed()
    if mode == "archive":
        bank, links = archive(n)
    elif mode == "external":
        bank, links = external(n, random)
    else:
        bank, links = natural(mode, n)
    use = "natural_0" if mode in d.MODELS else "archive"
    panels = {}
    for t, inputs in bank.items():
        rec = analyze(*inputs, z["roster"], z["vectors"][use])
        panels[t] = rec
        print(mode, t, rec["n"], flush=True)
        for a in ("released", "reversed"):
            for name in ("distance", "disagree", "favor", "divergence"):
                value = rec["level"][a]
                change = rec["change"][a + "_" + name]
                print(
                    a,
                    name,
                    *[round(value[k][name]["point"], 5) for k in ("zero", "linear")],
                    np.around(change["ci95"], 5),
                    flush=True,
                )
    result = dict(
        protocol=PRE,
        formula=sha256_file(k.__file__),
        implementation=sha256_file(__file__),
        forecast=graph.LOCKED,
        bootstrap=sha256_file(metrics.__file__),
        cases=links,
        mode=mode,
        n=n,
        panels=panels,
        draws=10000,
    )
    dest = DIR / (mode + ("_random" if random else "") + f"_{n}.json")
    if dest.exists():
        assert load_json(dest) == result
    else:
        print(save_json(dest, result))


def combine():
    data = {r: load_json(DIR / f"{r}_3.json") for r in d.MODELS}
    record = {}
    for r, z in data.items():
        assert (
            z["mode"] == r
            and z["protocol"] == PRE
            and z["n"] == 3
            and z["implementation"] == sha256_file(__file__)
        )
        record[r] = dict(results=hx(z), tests={t: z["panels"][t]["success"] for t in e.FRAMES})
    summary = {
        m: all(v["tests"][t][m] for v in record.values() for t in e.FRAMES)
        for m in ("disagree", "distance")
    }
    summary["utility"] = all(v["tests"]["arena"]["utility"] for v in record.values())
    path = DIR / "decision.json"
    out = dict(gate=summary, sources=record)
    if path.exists():
        assert load_json(path) == out
    else:
        print(save_json(path, out))


if __name__ == "__main__":
    pr = argparse.ArgumentParser(description=__doc__)
    pr.add_argument("mode", choices=(*MODES, "combine"))
    pr.add_argument("--n", type=int, default=3, choices=(1, 2, 3))
    pr.add_argument(
        "--random", action="store_true", help="also evaluate Random in the external archive"
    )
    args = pr.parse_args()
    assert args.mode == "external" or not args.random
    if args.mode == "combine":
        combine()
    else:
        run(args.mode, args.n, args.random)
