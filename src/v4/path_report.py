"""Crossed effects on word problems and the unconditional return on a solver replacement."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import path_values as p, path_check as audit, path_run as job
from .order_inputs import digest


def read(reader, seeds):
    anchors = {}
    digests = {}
    init = defaultdict(set)
    end = defaultdict(set)
    out = defaultdict(dict)
    for arm in p.ARMS:
        fits = defaultdict(list)
        for seed in seeds[:1] if arm == "base" else seeds:
            folder, cfg = job.station(reader, arm, seed)
            path = p.OUT / "checks" / (folder.name + ".json")
            receipt = load_json(path)
            digests[folder.name] = sha256_file(path)
            assert (
                receipt["source"] == sha256_file(folder / "complete.json")
                and load_json(folder / "complete.json")["config"] == cfg
            )
            assert receipt["outputs"] == sha256_file(
                folder / (receipt["job"] + ".json.gz")
            )
            assert receipt["measurements"] == sha256_file(folder / "scores.npz")
            assert receipt["protocol"] == p.LOCK and receipt["program"] == sha256_file(
                audit.__file__
            )
            assert (receipt["reader"], receipt["arm"], receipt["seed"]) == (
                reader,
                arm,
                seed,
            )
            if arm != "base":
                init[seed].add(receipt["early"])
                end[seed].add(receipt["late"])
            with np.load(folder / "scores.npz", allow_pickle=False) as f:
                a = {k: f[k] for k in f.files}
            assert digest(a) == receipt["digest"]
            for k, meta in receipt["panels"].items():
                tag = {z: v for z, v in meta.items() if z != "rates"}
                assert anchors.setdefault(k, tag) == tag
                for field, rate in meta["rates"].items():
                    col = k + "__" + field
                    assert abs(100 * a[col].mean() - rate) < 1e-7
                    fits[col].append(a[col])
        for k, v in fits.items():
            panel, stat = k.split("__")
            out[panel].setdefault(arm, {})[stat] = np.array(
                v if arm != "base" else v * len(seeds)
            )
    assert all(len(init[s]) == 1 and len(end[s]) == 5 for s in seeds)
    return dict(out), anchors, digests


def stats(measures, keep, rng):
    n = int(keep.sum())
    if not n:
        return dict(n=0, values={})
    names = sorted(measures)
    d = np.stack([measures[k][:, keep] for k in names], -1)
    f, nn, m = d.shape
    assert n == nn and np.isfinite(d).all()
    out = np.zeros((10000, m))
    random = np.random.default_rng(rng)
    z = d.transpose(1, 0, 2).reshape(n, -1)
    pa = np.full(n, 1 / n)
    pb = np.full(f, 1 / f)
    for i in range(0, 10000, 250):
        a = random.multinomial(n, pa, size=250).astype(float)
        b = random.multinomial(f, pb, size=250).astype(float)
        sample = (a @ z).reshape(250, f, m)
        out[i : i + 250] = np.einsum("ijk,ij->ik", sample, b) * (100 / (f * n))
    alpha = 100 / 240
    lo, q, r, hi = np.percentile(out, [alpha, 2.5, 97.5, 100 - alpha], axis=0)
    scores = d.mean(1) * 100
    return dict(
        n=n,
        rng=rng,
        values={
            k: dict(
                mean=float(scores[:, j].mean()),
                fits=scores[:, j].tolist(),
                ci95=[float(q[j]), float(r[j])],
                joint=[float(lo[j]), float(hi[j])],
            )
            for j, k in enumerate(names)
        },
    )


def fixed(panel, k):
    v = panel["forkF"][k]
    assert all(
        np.array_equal(v, np.broadcast_to(v[0], v.shape))
        for v in [x[k] for x in panel.values()]
    )
    assert all(np.array_equal(v, x[k]) for x in panel.values())
    return v[0].astype(bool)


def effects(panel, mode):
    earlier, later, near, far = [panel[k] for k in p.ARMS[:4]]
    out = {}
    for name, x in panel.items():
        for k in (
            "final",
            "wrong",
            "format",
            "complete",
            "right_path",
            "wrong_path",
            "relaxed",
            "covered",
            "emitted",
        ):
            out[name + "_" + k] = (x[mode + "_front_" + k] + x[mode + "_back_" + k]) / 2

    def gap(x, k):
        return x[mode + "_front_" + k] - x[mode + "_back_" + k]

    for k, sign in [
        ("final", 1),
        ("wrong", -1),
        ("wrong_path", -1),
        ("right_path", 1),
        ("relaxed", 1),
        ("exactbad", -1),
        ("exactgood", 1),
        ("complete", 1),
        ("format", 1),
    ]:
        out["first_" + k] = sign * (gap(earlier, k) - gap(later, k)) / 2
        out["next_" + k] = sign * (gap(near, k) - gap(far, k)) / 2
        out["adjusted_" + k] = out["first_" + k] - out["next_" + k]
    for key, k, t in [("lower", "low", "high"), ("upper", "high", "low")]:
        out["mass_" + key] = (
            earlier[mode + "_front_" + k]
            + later[mode + "_back_" + k]
            - earlier[mode + "_back_" + t]
            - later[mode + "_front_" + t]
        ) / 2
    assert (out["mass_lower"] <= out["mass_upper"] + 1e-6).all()
    mask = fixed(panel, "hidden")
    for code, a, b in [("first", earlier, later), ("next", near, far)]:
        for label, x, y in [("aligned", a, b), ("mirror", b, a)]:
            hits = x[mode + "_front_final"] * y[mode + "_back_final"]
            wrong = x[mode + "_back_wrong"] * y[mode + "_front_wrong"]
            alone = x["solo"][:, mask] * y["solo"][:, mask]
            executes = (
                x["exec_valid"]
                * x["exec_invalid"]
                * y["exec_valid"]
                * y["exec_invalid"]
            )
            event = hits * wrong
            out[code + "_" + label] = event
            out[code + "_" + label + "_also_solo"] = event * alone
            out[code + "_" + label + "_also_execute"] = event * executes
            out[code + "_" + label + "_all_checks"] = event * executes * alone
            out[code + "_" + label + "_exact_wrong"] = (
                event * x[mode + "_back_wrong_path"] * y[mode + "_front_wrong_path"]
            )
    return out


def scope(panel, seed):
    mask = fixed(panel, "hidden")
    n = int(mask.sum())
    keep = np.ones(n, bool)
    data = {}
    for name, x in panel.items():
        data[name + "_exec_joint"] = x["exec_valid"] * x["exec_invalid"]
        data[name + "_exec_exact"] = x["exact_valid"] * x["exact_invalid"]
        for tag in ("valid", "invalid"):
            data[name + "_exec_" + tag] = x["exec_" + tag]
        data[name + "_solo"] = x["solo"][:, mask]
    result = dict(competence=stats(data, keep, seed))
    for pos, mode in enumerate(("choose", "only")):
        values = effects(panel, mode)
        part = stats(values, keep, seed)
        show = part["values"]
        test = {
            k: show[k]["joint"][0] > 0
            for k in ["first_final", "adjusted_final", "first_wrong"]
        }
        test["seeds"] = min(show["first_final"]["fits"]) > 0
        extracts = {
            k: v
            for k, v in values.items()
            if k
            in (
                "first_final",
                "next_final",
                "adjusted_final",
                "first_wrong",
                "first_wrong_path",
                "mass_lower",
                "first_aligned",
                "first_mirror",
                "first_aligned_all_checks",
            )
        }
        slices = {}
        for j, key in enumerate(
            ("both_one", "mixed", "both_multi", "simple", "no_substring", "no_reuse")
        ):
            slices[key] = stats(extracts, fixed(panel, key), seed + j + 1)
        result[mode] = dict(
            effect=part, slices=slices, criteria=test, pass_all=all(test.values())
        )
    return result


def placement(old, new, seed):
    # Both orders of the same full set, with the changing proposer in position j.
    u, v = (fixed(w, "s0").astype(float) for w in (old, new))
    assert np.array_equal(fixed(old, "s1"), fixed(new, "s1"))
    scores = {}
    contrasts = {}
    for arm in p.ARMS:
        left, right = old[arm], new[arm]
        assert np.array_equal(left["solo"], right["solo"])
        for tag, w in [("old", left), ("new", right)]:
            scores[tag + "_" + arm + "_average"] = (w["full0"] + w["full1"]) / 2
            scores[tag + "_" + arm + "_solo"] = w["solo"]
            for j in (0, 1):
                scores[tag + "_" + arm + "_" + str(j)] = w["full" + str(j)]
        gains = [right["full" + str(j)] - left["full" + str(j)] for j in (0, 1)]
        for j, z in enumerate(gains):
            scores[arm + "_gain_" + str(j)] = z
        contrasts[arm] = gains[0] - gains[1]
    rep = {}
    for name, x, y in [("first", "forkF", "forkL"), ("next", "nextF", "nextL")]:
        rep[name] = (contrasts[x] - contrasts[y]) / 2
        cells = []
        for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            key = f"{name}_{i}{j}"
            rep[key] = rep[name] * ((u == i) & (v == j))
            cells.append(rep[key])
        assert np.array_equal(sum(cells), rep[name])
    rep["adjusted"] = rep["first"] - rep["next"]
    keep = np.ones(len(u), bool)
    return dict(
        current=audit.pct(u),
        replacement=audit.pct(v),
        companion=audit.pct(fixed(old, "s1")),
        changed=[
            int(sum((u == i) & (v == j))) for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]
        ],
        absolute={k: audit.pct(v) for k, v in scores.items()},
        effects=stats(rep, keep, seed),
    )


def report(reader, screen=False, check=False):
    seeds = p.SEEDS[:1] if screen else p.SEEDS
    data, anchors, hashes = read(reader, seeds)
    rep = {}
    results = {}
    for j, task in enumerate(("gsm", "svamp", "tab")):
        a, b = [m + "_" + task for m in p.PROPOSERS]
        assert anchors[a]["enrollment"] == anchors[b]["enrollment"]
        rng = 731028 + j * 1000
        rep[task] = placement(data[a], data[b], rng)
        results[a] = scope(data[a], rng + 100)
        results[b] = scope(data[b], rng + 200)
        print("processed", task, flush=True)
    doc = dict(
        models=list(p.PROPOSERS),
        anchors=anchors,
        reader=reader,
        seeds=list(seeds),
        program=sha256_file(__file__),
        hashes=hashes,
        protocol=p.LOCK,
        screen_only=screen,
        results=results,
        replacement=rep,
    )
    dst = p.OUT / (reader + ("_screen" if screen else "") + ".json")
    if not check and not dst.exists():
        save_json(dst, doc)
    assert load_json(dst) == doc
    for k, z in results.items():
        print(
            k, z["choose"]["pass_all"], z["choose"]["effect"]["values"]["first_final"]
        )


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=p.READERS)
    a.add_argument("--screen", action="store_true")
    a.add_argument("--check", action="store_true")
    report(**vars(a.parse_args()))
