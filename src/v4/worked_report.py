"""Same-solution swaps and directional interactions with random effects by demo and fit."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import worked as w, worked_run as run, worked_check as audit
from .order_inputs import digest


def read(reader, seeds, arms):
    fixed = {}
    receipts = {}
    aligned = {}
    early = defaultdict(set)
    late = defaultdict(set)
    by = {}
    for arm in arms:
        tabs = defaultdict(list)
        for seed in seeds:
            f, cfg = run.station(reader, arm, seed)
            src = w.OUT / "checks" / (f.name + ".json")
            a = load_json(src)
            receipts[f.name] = sha256_file(src)
            assert (reader, arm, seed) == (a["reader"], a["arm"], a["seed"])
            assert a["protocol"] == w.PLAN and a["inputs"] == cfg["bank"]
            assert a["source"] == sha256_file(audit.__file__) and a[
                "receipt"
            ] == sha256_file(f / "complete.json")
            raw = load_json(f / "complete.json")
            assert (
                raw["config"] == cfg
                and a["measure"] == sha256_file(f / (a["job"] + ".json.gz"))
                and raw["job"] == a["job"]
            )
            assert a["saved"] == sha256_file(f / "scores.npz")
            early[seed].add(a["early"])
            late[seed].add(a["late"])
            with np.load(f / "scores.npz", allow_pickle=False) as archive:
                blocks = {k: archive[k] for k in archive.files}
            assert digest(blocks) == a["digest"]
            for k, x in blocks.items():
                if k in w.TASKS:
                    d = a["panels"][k]
                    assert aligned.setdefault(k, d["ids"]) == d["ids"]
                    assert x.shape == (d["n"], 22, len(audit.COLUMNS))
                    assert np.allclose(x[:, :, 0].mean(0), d["right"]) and np.allclose(
                        x[:, :, 1].mean(0), d["wrong"]
                    )
                    tabs[k].append(x)
                else:
                    assert np.array_equal(fixed.setdefault(k, x), x)
        by[arm] = {k: np.asarray(t) for k, t in tabs.items()}
    assert all(len(early[s]) == 1 and len(late[s]) == len(arms) for s in seeds)
    return by, receipts, fixed, aligned


def face(v):
    return v.mean(axis=(2, 3, 4))


def effects(by, mode):
    col = 0 if mode == w.FULL else 8
    grid = {
        arm: {
            name: t[:, :, col : col + 8, j].reshape(*t.shape[:2], 2, 2, 2)
            for j, name in enumerate(audit.COLUMNS)
        }
        for arm, t in by.items()
    }
    out = {}
    i, j, k = np.indices((2, 2, 2))
    s = 1 - 2 * ((i + j + k) % 2)
    # x[a,b,k] = response on demonstration solution a, demonstration order b, B display k
    for arm, cells in grid.items():
        x = cells["good"]
        for name in (
            "good",
            "bad",
            "good_path",
            "bad_path",
            "format",
            "done",
            "p",
            "q",
            "other",
        ):
            out[arm + "_" + name] = face(cells[name])
        out[arm + "_D"] = 2 * face(x * s)
        out[arm + "_position"] = 2 * face(x * (1 - 2 * k))
        out[arm + "_swap"] = np.abs(x[:, :, :, 0, :] - x[:, :, :, 1, :]).mean(
            axis=(2, 3)
        )
        out[arm + "_change_example"] = np.abs(x[:, :, 0] - x[:, :, 1]).mean(axis=(2, 3))
        if mode == w.FULL:
            t = by[arm][:, :, 16:20, 0].reshape(*x.shape[:2], 2, 2)
            out[arm + "_common_swap"] = np.abs(t[:, :, 0] - t[:, :, 1]).mean(-1)
            out[arm + "_common"] = t.mean((2, 3))
            out[arm + "_plain"] = by[arm][:, :, 20:, 0].mean(2)
            out[arm + "_plain_position"] = by[arm][:, :, 20, 0] - by[arm][:, :, 21, 0]
            out[arm + "_above_common"] = out[arm + "_swap"] - out[arm + "_common_swap"]

    def signed(arr):
        return face(arr * s)

    for pref, u, v in [("C", "Same", "Opposite"), ("Next", "SameNext", "OppositeNext")]:
        if u not in grid:
            continue
        a = grid[u]
        b = grid[v]
        for name in audit.COLUMNS:
            out[pref + "_" + name] = signed(a[name] - b[name]) * (
                -1 if name in ("bad", "bad_path", "q") else 1
            )
        assert np.allclose(out[pref + "_good"], (out[u + "_D"] - out[v + "_D"]) / 2)
        change = s * (a["good"] - b["good"])
        for letter, selector in (("identity", i), ("display", j), ("order", k)):
            for side in (0, 1):
                out[pref + "_" + letter + str(side)] = face(
                    change * (selector == side) * 2
                )
            assert np.allclose(
                out[pref + "_good"],
                (out[pref + "_" + letter + "0"] + out[pref + "_" + letter + "1"]) / 2,
            )
        for variant, ideal, err in [
            ("", "good", "bad"),
            ("_paths", "good_path", "bad_path"),
        ]:
            for label, flag in (("aligned", 1), ("mirror", -1)):
                match = np.where(s == flag, a[ideal] * b[err], b[ideal] * a[err])
                tag = pref + "_" + label + variant
                out[tag + "_swap"] = match.prod(3).mean((2, 3))
                out[tag + "_solution"] = match.prod(2).mean((2, 3))
                out[tag + "_eight"] = match.prod((2, 3)).mean(-1)
                out[tag + "_sixteen"] = match.prod((2, 3, 4))
                assert (out[tag + "_sixteen"] <= out[tag + "_eight"]).all()
                assert (out[tag + "_eight"] <= out[tag + "_solution"]).all()
                assert (out[tag + "_eight"] <= out[tag + "_swap"]).all()
        out[pref + "_reversals"] = (
            out[pref + "_aligned_swap"] - out[pref + "_mirror_swap"]
        )
        out[pref + "_lower"] = (
            face(np.where(s == 1, a["p"] + b["q"], b["p"] + a["q"])) - 1
        )
        out[pref + "_upper"] = 1 - face(
            np.where(s == 1, a["q"] + b["p"], b["q"] + a["p"])
        )
        assert np.all(out[pref + "_lower"] <= out[pref + "_upper"] + 1e-7)
    if "SameNext" in by:
        out["specific"] = out["C_good"] - out["Next_good"]
    return out


def stats(metrics, cluster, seed):
    if cluster.size == 0:
        return dict(n=0, clusters=0, values={})
    key = sorted(metrics)
    data = np.stack([metrics[k] for k in key], -1)
    s, n, v = data.shape
    assert n == len(cluster) and np.isfinite(data).all()
    groups, c = np.unique(cluster, return_inverse=True)
    c = c.reshape(-1)
    g = len(groups)
    size = np.bincount(c)
    sums = np.zeros((g, s, v))
    np.add.at(sums, c, data.swapaxes(0, 1))
    assert np.allclose(sums.sum(0), data.sum(1))
    rng = np.random.default_rng(seed)
    boot = np.zeros((10000, v))
    for i in range(0, 10000, 250):
        a = rng.multinomial(g, np.full(g, 1 / g), size=250).astype(float)
        b = rng.multinomial(s, np.full(s, 1 / s), size=250).astype(float)
        z = (a @ sums.reshape(g, -1)).reshape(250, s, v)
        boot[i : i + 250] = (
            np.einsum("ijk,ij->ik", z, b) * 100 / ((a @ size)[:, None] * s)
        )
    lo, a1, a2, hi = np.percentile(
        boot, [100 / 240, 2.5, 97.5, 100 - 100 / 240], axis=0
    )
    scores = data.mean(1) * 100
    return dict(
        n=n,
        clusters=g,
        rng=seed,
        values={
            k: dict(
                mean=float(scores[:, i].mean()),
                fits=scores[:, i].tolist(),
                joint=[float(lo[i]), float(hi[i])],
                ci95=[float(a1[i]), float(a2[i])],
            )
            for i, k in enumerate(key)
        },
    )


def section(tables, key, flags, rng):
    d = {arm: a[key] for arm, a in tables.items()}
    clusters = flags[key + "_clusters"]
    out = {}
    panels = {mode: effects(d, mode) for mode in (w.FULL, w.TRACE)}
    panels[w.FULL]["example_minus_numbers"] = (
        panels[w.FULL]["C_good"] - panels[w.TRACE]["C_good"]
    )
    for j, (mode, metrics) in enumerate(panels.items()):
        r = stats(metrics, clusters, rng)
        v = r["values"]

        def positive(k):
            return v[k]["joint"][0] > 0

        ok = dict(
            correct=positive("C_good"),
            wrong=positive("C_bad"),
            fits=min(v["C_good"]["fits"]) > 0,
            by_solution=min(v["C_identity" + str(h)]["mean"] for h in (0, 1)) > 0,
            swaps=v["C_reversals"]["mean"] > 0,
        )
        slices = {}
        for n, mask in enumerate(
            [
                flags[key + "_first"],
                ~flags[key + "_first"],
                flags[key + "_strict"],
                flags[key + "_strict"] & flags[key + "_multi"],
            ]
        ):
            subset = {
                k: m[:, mask]
                for k, m in metrics.items()
                if k
                in (
                    "C_good",
                    "C_bad",
                    "C_aligned_swap",
                    "C_mirror_swap",
                    "C_bad_path",
                    "C_aligned_paths_swap",
                    "Next_good",
                )
            }
            name = ("olmo", "qwen", "strict", "strict_multi")[n]
            slices[name] = stats(subset, clusters[mask], rng + 1 + n)
        out[mode] = dict(
            result=r,
            checks=ok,
            positive=all(ok.values()),
            specific="specific" in v and positive("specific"),
            sample=positive("C_lower"),
            slices=slices,
        )
    return out


def report(reader, stage, check):
    arms = w.ARMS[:2] if stage == "pair" else w.ARMS
    seeds = w.SEEDS if stage == "all" else w.SEEDS[:1]
    tabs, refs, flags, pairs = read(reader, seeds, arms)
    panels = {
        k: section(tabs, k, flags, 177510 + i * 100) for i, k in enumerate(w.TASKS)
    }
    doc = dict(
        reader=reader,
        protocol=w.PLAN,
        program=sha256_file(__file__),
        checks=refs,
        identities=pairs,
        panels=panels,
        stage=stage,
        seeds=list(seeds),
        arms=list(arms),
        n_bootstrap=10000,
    )
    dst = w.OUT / (reader + "_" + stage + ".json")
    if not check and not dst.exists():
        save_json(dst, doc)
    assert load_json(dst) == doc
    for k, h in panels.items():
        for m, x in h.items():
            print(k, m, x["positive"], x["result"]["values"]["C_good"])


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=w.READERS)
    a.add_argument("stage", choices=["pair", "screen", "all"])
    a.add_argument("--check", action="store_true")
    report(**vars(a.parse_args()))
