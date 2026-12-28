"""All one-operation results, with question and training seeds resampled jointly."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import once as d, once_check as audit, once_run as run, path_report
from .order_inputs import digest


def collect(reader, seeds, arms):
    start = defaultdict(set)
    end = defaultdict(set)
    anchors = {}
    fixed = {}
    tables = {}
    refs = {}
    originals = {}
    for arm in arms:
        pieces = defaultdict(list)
        for seed in seeds:
            folder, cfg = run.station(reader, arm, seed)
            path = d.OUT / "checks" / (folder.name + ".json")
            x = load_json(path)
            refs[folder.name] = sha256_file(path)
            assert x["job"] == load_json(folder / "complete.json")["job"] and x[
                "source"
            ] == sha256_file(folder / "complete.json")
            assert (
                load_json(folder / "complete.json")["config"] == cfg
                and x["input"] == cfg["cache"]
            )
            assert x["program"] == sha256_file(audit.__file__) and x[
                "measured"
            ] == sha256_file(folder / "scores.npz")
            assert (reader, arm, seed) == (x["reader"], x["arm"], x["seed"]) and x[
                "protocol"
            ] == d.LOCK
            assert x["run"] == sha256_file(folder / (x["job"] + ".json.gz"))
            start[seed].add(x["early"])
            end[seed].add(x["late"])
            source = d.p.OUT / "checks" / (folder.name + ".json")
            if source.exists():
                prev = load_json(source)
                assert prev["early"] == x["early"]
                originals[folder.name] = dict(
                    identical=prev["late"] == x["late"], receipt=sha256_file(source)
                )
            with np.load(folder / "scores.npz", allow_pickle=False) as f:
                arrays = {k: f[k] for k in f.files}
            assert digest(arrays) == x["digest"]
            for key, array in arrays.items():
                if key in d.TASKS:
                    tag = x["tasks"][key]
                    assert anchors.setdefault(key, tag["cases"]) == tag["cases"]
                    assert array.shape == (
                        tag["n"],
                        len(d.MODES),
                        2,
                        len(audit.OUTCOMES),
                    )
                    assert np.allclose(array[:, :, :, 0].mean((0, 2)), tag["correct"])
                    pieces[key].append(array)
                else:
                    assert np.array_equal(fixed.setdefault(key, array), array)
        tables[arm] = {k: np.stack(a) for k, a in pieces.items()}
    assert all(len(start[s]) == 1 and len(end[s]) == len(arms) for s in seeds)
    return tables, fixed, anchors, refs, originals


def values(tables, key):
    rates = {}
    for mode, m in zip(d.MODES, range(len(d.MODES))):
        v = {
            a: {field: x[key][:, :, m, :, i] for i, field in enumerate(audit.OUTCOMES)}
            for a, x in tables.items()
        }
        c = {}
        for arm, cells in v.items():
            for what, x in cells.items():
                if what != "shared":
                    c[arm + "_" + what] = x.mean(-1)
            c[arm + "_gap"] = cells["correct"][:, :, 0] - cells["correct"][:, :, 1]
        for code, a, b in [("F", "forkF", "forkL"), ("N", "nextF", "nextL")]:
            if a not in v:
                continue

            def delivery(field):
                return np.stack([v[a][field][:, :, 0], v[b][field][:, :, 1]], -1)

            def against(field):
                return np.stack([v[a][field][:, :, 1], v[b][field][:, :, 0]], -1)

            for field in audit.OUTCOMES[:-1]:
                sign = (
                    -1
                    if field
                    in (
                        "wrong",
                        "wrong_string",
                        "bad_mass",
                        "bad_branch",
                        "bad_one_token",
                    )
                    else 1
                )
                c[code + "_" + field] = sign * (delivery(field) - against(field)).mean(
                    -1
                )
            c[code + "_aligned"] = delivery("correct").prod(-1) * against("wrong").prod(
                -1
            )
            c[code + "_mirror"] = delivery("wrong").prod(-1) * against("correct").prod(
                -1
            )
            c[code + "_lower"] = (
                delivery("mass").mean(-1) + against("bad_mass").mean(-1) - 1
            )
            c[code + "_upper"] = (
                1 - delivery("bad_mass").mean(-1) - against("mass").mean(-1)
            )
            assert (c[code + "_lower"] <= c[code + "_upper"] + 1e-7).all()
            assert np.allclose(
                c[code + "_correct"], (c[a + "_gap"] - c[b + "_gap"]) / 2
            )
            assert np.allclose(
                c[code + "_correct"]
                - c[code + "_wrong"]
                + sum(
                    c[code + "_" + f] for f in ("other", "multiple", "cap", "invalid")
                ),
                0,
            )
        if "nextF" in tables:
            for name in (
                "correct",
                "wrong",
                "mass",
                "bad_mass",
                "one_token",
                "bad_one_token",
            ):
                c["delta_" + name] = c["F_" + name] - c["N_" + name]
        rates[mode] = c
    for name in (
        "correct",
        "wrong",
        "mass",
        "bad_mass",
        "aligned",
        "one_token",
        "bad_one_token",
    ):
        for a, b in (("work", "direct"), ("show", "skip"), ("explicit", "direct")):
            rates[a]["diff_" + name] = rates[a]["F_" + name] - rates[b]["F_" + name]
    for code in ("F", "N"):
        if code + "_aligned" not in rates["work"]:
            continue
        for what in ("aligned", "mirror"):
            u = code + "_" + what
            rates["work"][u + "_both"] = rates["work"][u] * rates["direct"][u]
    return rates


def panels(tables, key, fixed, rng):
    r = values(tables, key)
    initial = fixed[key + "_initial"]
    result = {}
    for j, (mode, row) in enumerate(r.items()):
        fs, aux = {}, {}
        for k, w in row.items():
            if k.endswith("one_token"):
                assert not w[:, ~initial].any()
                aux[k] = w
            else:
                fs[k] = w
        out = {}
        filters = dict(
            all=np.ones_like(initial),
            unique=fixed[key + "_unique"],
            no_words=~fixed[key + "_words"],
        )
        for t, (label, mask) in enumerate(filters.items()):
            subset = (
                fs
                if label == "all"
                else {
                    k: v
                    for k, v in fs.items()
                    if k
                    in (
                        "F_correct",
                        "F_wrong",
                        "F_aligned",
                        "F_mirror",
                        "F_mass",
                        "F_lower",
                        "N_correct",
                        "delta_correct",
                        "diff_correct",
                    )
                }
            )
            out[label] = path_report.stats(subset, mask, rng + 10 * j + t)
        out["initial"] = path_report.stats(aux, initial, rng + 10 * j + 3)
        result[mode] = out
    z = result["work"]["all"]["values"]
    first = result["work"]["initial"]["values"]
    direct = result["direct"]["all"]["values"]["F_correct"]
    criteria = dict(
        greedy=all(z[k]["joint"][0] > 0 for k in ("F_correct", "F_wrong"))
        and min(z["F_correct"]["fits"]) > 0,
        over_next="delta_correct" in z and z["delta_correct"]["joint"][0] > 0,
        difference=z["diff_correct"]["joint"][0] > 0,
        direct_small=direct["joint"][0] > -5 and direct["joint"][1] < 5,
        first_token=all(
            first[k]["joint"][0] > 0 for k in ("F_one_token", "F_bad_one_token")
        ),
        mass=z["F_lower"]["joint"][0] > 0,
    )
    return dict(modes=result, criteria=criteria)


def summarize(reader, stage, check):
    seeds = d.SEEDS if stage == "all" else d.SEEDS[:1]
    arms = d.ARMS[:2] if stage == "pair" else d.ARMS
    t, f, a, r, b = collect(reader, seeds, arms)
    if stage == "all":
        assert len(b) == 15
    tests = {k: panels(t, k, f, 177021 + 100 * j) for j, k in enumerate(d.TASKS)}
    report = dict(
        reader=reader,
        seeds=list(seeds),
        arms=list(arms),
        stage=stage,
        protocol=d.LOCK,
        source=sha256_file(__file__),
        bootstrap=sha256_file(path_report.__file__),
        receipts=r,
        keys=a,
        original=b,
        panels=tests,
    )
    target = d.OUT / (reader + "_" + stage + ".json")
    if not check and not target.exists():
        save_json(target, report)
    assert load_json(target) == report
    print(reader, stage, {k: v["criteria"] for k, v in tests.items()})


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=d.MODELS)
    a.add_argument("stage", choices=("pair", "screen", "all"))
    a.add_argument("--check", action="store_true")
    summarize(**vars(a.parse_args()))
