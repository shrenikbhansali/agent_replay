"""Estimate length contrasts, keeping paired displays, arms and fit draws together."""

from argparse import ArgumentParser
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import shorter_data as d, shorter_check as grade, shorter_run as run
from .order_inputs import digest


def load(reader, stage):
    base = stage == "screen"
    seeds = d.SEEDS[:1] if base else d.SEEDS
    arms = d.FITS[:3] if base else d.FITS
    checks = {}
    info = {}
    data = {a: {} for a in arms}
    for seed in seeds:
        initial = set()
        final = set()
        for arm in arms:
            f, cfg = run.station(reader, arm, seed)
            path = d.OUT / "checks" / (f.name + ".json")
            checks[f.name] = sha256_file(path)
            proof = load_json(path)
            obj = load_json(f / "complete.json")
            assert (
                proof["config"] == sha256_file(f / "complete.json")
                and obj["config"] == cfg
            )
            assert (
                proof["program"] == sha256_file(grade.__file__)
                and proof["enrollment"] == cfg["pack"]
            )
            initial.add(proof["early"])
            final.add(proof["late"])
            z = f / "scores.npz"
            assert sha256_file(z) == proof["measured"]
            with np.load(z, allow_pickle=False) as scores:
                assert digest(scores) == proof["digest"]
                for key, panel in proof["panels"].items():
                    meta = scores[key + "_meta"]
                    case_ids = panel["membership"]
                    assert tuple(panel["fields"]) == grade.FIELDS
                    shared, reference = info.setdefault(key, (meta, case_ids))
                    assert reference == case_ids and np.array_equal(shared, meta)
                    x = scores[key]
                    assert x.sum(axis=0).tolist() == panel["totals"]
                    data[arm].setdefault(key, []).append(x)
        assert len(initial) == 1 and len(final) == len(arms)
    return data, info, checks


def resample(x, n, rng, quantity):
    # Fit by item by metric. Quantity must align across paired fits.
    f, m, h = x.shape
    assert f == quantity.shape[1] and m == n
    matrix = x.transpose(1, 0, 2).reshape(n, -1)
    sample = np.empty((len(quantity), h))
    for seg in range(0, len(quantity), 250):
        h0 = quantity[seg : seg + 250]
        pairs = rng.multinomial(n, np.full(n, 1 / n), size=len(h0)).astype(float)
        fit = (pairs @ matrix).reshape(len(h0), f, h)
        sample[seg : seg + len(h0)] = np.einsum("bf,bfd->bd", h0, fit) / (n * f)
    return sample


def summary(keys, fits, draws, display_scale=100):
    points = display_scale * fits
    p = 100 / 240
    bounds = np.percentile(display_scale * draws, [p, 2.5, 97.5, 100 - p], axis=0)
    return {
        key: dict(
            mean=float(z.mean()),
            fits=z.tolist(),
            ci95=[float(lower), float(u)],
            joint=[float(a), float(b)],
        )
        for key, z, (a, lower, u, b) in zip(keys, points.T, bounds.T, strict=True)
    }


def stats(groups, seed, scale=100):
    # For a within-item intervention already difference the assignments.
    # Otherwise draw short and long groups independently, using shared fit draws.
    keys = sorted(groups[0])
    assert len(groups) in [1, 2] and all(sorted(q) == keys for q in groups)
    f = groups[0][keys[0]].shape[0]
    rng = np.random.default_rng(seed)
    fits = rng.multinomial(f, np.full(f, 1 / f), size=10000).astype(float)
    estimates = []
    draws = []
    for u in groups:
        z = np.stack([u[k] for k in keys], axis=-1)
        n = z.shape[1]
        assert n > 0 and np.isfinite(z).all()
        estimates.append(z.mean(axis=1))
        draws.append(resample(z, n, rng, fits))
    if len(groups) == 1:
        return summary(keys, estimates[0], draws[0], scale)
    return summary(
        keys, (estimates[0] - estimates[1]) / 2, (draws[0] - draws[1]) / 2, scale
    )


def avg(z):
    return z.mean(axis=-1)


def panel(data, key, info, rng):
    meta, reference = info[key]
    natural = key.startswith("original_")
    x = {a: np.stack(m[key], axis=0).astype(float) for a, m in data.items()}
    pairs = [("S", "L"), ("S", "D"), ("D", "L")]
    if "JS" in data:
        pairs.append(("JS", "JL"))
    flat = {}
    for arm, v in x.items():
        assert v.shape[1:4] == (len(meta), 1 if natural else 2, 2)
        flat[arm] = {k: v[..., j] for j, k in enumerate(grade.FIELDS)}
    values = {}
    counts = []
    by = {}
    for short in [1, 0]:
        name = "short_correct" if short else "long_correct"
        cases = meta[:, 0] == short if natural else np.ones(len(meta), bool)
        counts.append(int(cases.sum()))
        by[name] = {}
        out = {}
        for a, metrics in flat.items():
            y = {k: v[:, cases, 0 if natural else short, :] for k, v in metrics.items()}
            by[name][a] = {
                k: float(v.mean() * (1 if k == "out_tokens" else 100))
                for k, v in y.items()
            }
            by[name][a]["first_minus_last"] = 100 * float(
                (y["final"][..., 0] - y["final"][..., 1]).mean()
            )
            by[name][a]["wrong_last_minus_first"] = 100 * float(
                (y["error"][..., 1] - y["error"][..., 0]).mean()
            )
            out[a] = y
        eq = {}
        for a, b in pairs:
            label = a + "_" + b
            for metric, sign, desc in [
                ("final", 1, "C"),
                ("error", -1, "E"),
                ("true_path", 1, "right_trace"),
                ("false_path", -1, "wrong_trace"),
                ("only_final", 1, "one_right"),
                ("only_wrong", -1, "one_wrong"),
                ("loose", 1, "loose_C"),
                ("loose_wrong", -1, "loose_E"),
            ]:
                w = (out[a][metric] - out[b][metric]) * sign
                eq[label + "_" + desc] = avg(w)
                if metric in ("final", "error"):
                    eq[label + "_" + desc + "_first"] = w[..., 0]
                    eq[label + "_" + desc + "_last"] = w[..., 1]
        values[short] = eq
    if natural:
        result = stats([values[1], values[0]], rng)
    else:
        element = {k: (values[1][k] - values[0][k]) / 2 for k in values[1]}
        result = stats([element], rng)
    outcomes = {}
    overlap = {}
    for a, b in pairs:
        label = a + "_" + b
        outcomes[label] = avg(avg(flat[a]["final"] - flat[b]["final"]))
        if not natural:

            def realized(u, v, metric, wrong):
                return (
                    flat[u][metric][:, :, 1, :]
                    * flat[u][wrong][:, :, 0, :]
                    * flat[v][wrong][:, :, 1, :]
                    * flat[v][metric][:, :, 0, :]
                ).prod(-1)

            overlap[label] = dict(
                aligned=realized(a, b, "final", "error").sum(-1).tolist(),
                mirror=realized(b, a, "final", "error").sum(-1).tolist(),
            )
    for arm, m in flat.items():
        outcomes[arm] = avg(avg(m["final"]))
    whole = stats([outcomes], rng + 1)
    exact = {
        a: {
            k: float(v.mean() * (1 if k == "out_tokens" else 100)) for k, v in m.items()
        }
        for a, m in flat.items()
    }
    assert (
        abs(result["S_L_C"]["mean"] - result["S_D_C"]["mean"] - result["D_L_C"]["mean"])
        < 1e-8
    )
    return dict(
        n=len(meta),
        membership=reference,
        sizes=counts,
        groups=by,
        values=result,
        all_accuracy=whole,
        all_endpoints=exact,
        joint_items=overlap,
        seed=rng,
    )


def decision(cells):
    picks = []
    passed = []
    large = False
    for key, z in cells.items():
        c = z["values"]["S_L_C"]
        e = z["values"]["S_L_E"]
        if min(c["mean"], e["mean"]) > 0:
            picks.append(key)
            large |= max(c["mean"], e["mean"]) > 3
        if min(c["joint"][0], e["joint"][0], *c["fits"]) > 0:
            passed.append(key)
    assert len(cells) == 3
    return dict(
        positive=picks,
        interval=passed,
        advance=large and len(picks) >= 2,
        directional=len(passed) >= 2,
    )


def report(reader, stage, check=False):
    data, info, refs = load(reader, stage)
    panels = {
        k: panel(data, k, info, 616100 + 7 * i) for i, k in enumerate(sorted(info))
    }
    assert len(panels) == 12
    decisions = {
        a: decision({k: v for k, v in panels.items() if k.startswith(a + "_")})
        for a in ("original", "normal")
    }
    advance = any(t["advance"] for t in decisions.values())
    out = dict(
        reader=reader,
        plan=d.PLAN,
        stage=stage,
        reports=refs,
        panels=panels,
        program=sha256_file(__file__),
        criteria=decisions,
        advance=advance,
    )
    path = d.OUT / (reader + "_" + stage + ".json")
    if not check and not path.exists():
        save_json(path, out)
    assert load_json(path) == out
    print(reader, stage, decisions, hx(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("reader", choices=d.READERS)
    parser.add_argument("stage", choices=("screen", "all"))
    parser.add_argument("--check", action="store_true")
    report(**vars(parser.parse_args()))
