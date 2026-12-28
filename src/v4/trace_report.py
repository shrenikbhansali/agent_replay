"""Performance, sensitivity and noninferiority under ordinary one-trace training."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import trace_data as d, trace_check as audit, trace_run, path_report as parent
from .order_inputs import digest

GROUPS = {"pair": d.FITS[:2], "extra": d.FITS[:3], "screen": d.FITS, "all": d.FITS}


def collect(reader, phase):
    arms = GROUPS[phase]
    seeds = d.SEEDS if phase == "all" else d.SEEDS[:1]
    inputs = {}
    bank = load_json(d.path(reader)[1])
    frames = defaultdict(list)
    for seed in seeds:
        base = set()
        ends = set()
        for arm in arms:
            folder, cfg = trace_run.station(reader, arm, seed)
            path = d.OUT / "checks" / (folder.name + ".json")
            rec = load_json(path)
            inputs[folder.name] = sha256_file(path)
            assert rec["config"] == sha256_file(folder / "complete.json")
            init = load_json(folder / "complete.json")
            assert rec["job"] == init["job"] and init["config"] == cfg
            assert rec["archive"] == sha256_file(folder / (rec["job"] + ".json.gz"))
            assert rec["enrollment"] == sha256_file(d.path(reader)[1])
            assert rec["program"] == sha256_file(audit.__file__)
            assert rec["measured"] == sha256_file(folder / "scores.npz")
            assert init["train"]["contract"] == bank["arms"][str(seed)][arm]
            base.add(rec["early"])
            ends.add(rec["late"])
            with np.load(folder / "scores.npz", allow_pickle=False) as f:
                z = {k: f[k] for k in f.files}
            assert digest(z) == rec["digest"]
            for k, arr in z.items():
                task, field = k.split("__")
                frames[task, arm, field].append(arr)
                assert [len(arr), arr.sum()] == rec["panels"][task]["measurements"][
                    field
                ]
        assert len(base) == 1 and len(ends) == len(arms)
    if reader in d.p.READERS:
        fold, direct = (
            d.p.HIDDEN / "fits" / f"{reader}_base_174001",
            d.p.OUT / "checks" / f"{reader}_base_174001.json",
        )
        inputs["untrained"] = sha256_file(direct)
        assert load_json(direct)["measurements"] == sha256_file(fold / "scores.npz")
        with np.load(fold / "scores.npz", allow_pickle=False) as f:
            for t in ("gsm", "svamp", "tab"):
                for j in (0, 1):
                    frames[t, "base", f"full{j}"] = [f[f"o37_{t}__full{j}"]] * len(
                        seeds
                    )
        arms = arms + ("base",)
    data = {
        task: {
            arm: {
                f: np.stack(x)
                for (t, a, f), x in frames.items()
                if (t, a) == (task, arm)
            }
            for arm in arms
        }
        for task in ("gsm", "svamp", "tab")
    }
    counts = bank["arms"][str(seeds[0])]["p50"]["counts"]
    assert counts["wins1"] > counts["wins0"]
    return data, inputs, seeds


def panel(values, rng):
    a = values["p100"]
    full = {}
    conflict = {}
    for key in ("solver_a", "solver_b", "conflict", "hidden"):
        assert all(
            np.array_equal(v[key], a[key]) for arm, v in values.items() if arm != "base"
        )
    full.update(
        solver_a=a["solver_a"],
        solver_b=a["solver_b"],
        random=(a["solver_a"] + a["solver_b"]) / 2,
        oracle=np.maximum(a["solver_a"], a["solver_b"]),
    )
    worse = {}
    for arm, v in values.items():
        x, y = v["full0"], v["full1"]
        full[arm] = (x + y) / 2
        full[arm + "_0"] = x
        full[arm + "_1"] = y
        full[arm + "_minus_stronger"] = full[arm] - a["solver_b"]
        worse[arm] = dict(
            pooled=100 * float(min(x.mean(), y.mean())),
            fits=(100 * np.minimum(x.mean(1), y.mean(1))).tolist(),
        )
        if arm == "base":
            continue
        for tag in ["format", "ended", "loose"]:
            full[f"{arm}_{tag}"] = (v[tag + "0"] + v[tag + "1"]) / 2
        mask = v["hidden"][0].astype(bool)
        assert np.all(v["hidden"] == mask)
        good = v["solver_a"][:, mask].astype(bool)
        assert np.array_equal(np.where(good, x[:, mask], y[:, mask]), v["value_0"])
        assert np.array_equal(np.where(good, y[:, mask], x[:, mask]), v["value_1"])
        for field in (
            "value",
            "wrong",
            "true_steps",
            "false_steps",
            "other",
            "relaxed",
        ):
            l0, l1 = v[field + "_0"], v[field + "_1"]
            conflict[arm + "_" + field] = (l0 + l1) / 2
            conflict[arm + "_gap_" + field] = l0 - l1
        assert np.allclose(
            sum(conflict[arm + "_" + tag] for tag in ["value", "wrong", "other"]), 1
        )
    for code, left, right in [
        ("100", "p100", "p0"),
        ("80", "p80", "p20"),
        ("65", "p65", "p35"),
        ("soft", "balance100", "balance0"),
    ]:
        if left not in values:
            continue
        for z in ("value", "wrong", "true_steps", "false_steps", "relaxed"):
            diff = conflict[left + "_gap_" + z] - conflict[right + "_gap_" + z]
            conflict["C" + code + "_" + z] = diff * (
                -0.5 if z in ("wrong", "false_steps") else 0.5
            )
    if "p35" in values:
        for k in ("value", "wrong"):
            for low, high in (("65", "80"), ("80", "100")):
                conflict[f"rise{high}_{k}"] = (
                    conflict["C" + high + "_" + k] - conflict["C" + low + "_" + k]
                )
        for op, sign in (("minus", -1), ("plus", 1)):
            conflict["test_" + op] = (
                conflict["C100_value"] / 2 + sign * conflict["Csoft_value"]
            )
        for name in ("100", "0"):
            for alt in (name, "50"):
                full[f"noninferior_{name}_{alt}"] = (
                    full["balance" + name] - full["p" + alt]
                )
    groups = parent.stats(full, np.ones(full["p100"].shape[1], bool), rng)
    cells = parent.stats(
        conflict, np.ones(conflict["p100_value"].shape[1], bool), rng + 1
    )
    z = cells["values"]
    decisions = {}
    if "C65_value" in z:
        for k in ("value", "wrong"):
            decisions["ordered_" + k] = (
                0
                < z["C65_" + k]["mean"]
                < z["C80_" + k]["mean"]
                < z["C100_" + k]["mean"]
            )
            decisions["positive_" + k] = all(
                z["C" + q + "_" + k]["joint"][0] > 0 for q in ("80", "100")
            )
        decisions["seeds"] = all(
            min(z["C" + q + "_value"]["fits"]) > 0 for q in ("80", "100")
        )
        decisions["mitigate"] = all(
            z["test_" + q]["joint"][0] > 0 for q in ("plus", "minus")
        )
        decisions["maintain"] = all(
            r["joint"][0] > -1
            for k, r in groups["values"].items()
            if k.startswith("noninferior_")
        )
    return dict(tests=decisions, gaps=cells, whole=groups, worse=worse)


def report(reader, phase, check):
    data, inputs, seeds = collect(reader, phase)
    res = {}
    for i, t in enumerate(["gsm", "svamp", "tab"]):
        b = panel(data[t], 991032 + 7 * i)
        res[t] = b
        print(
            t,
            {
                k: round(x["mean"], 2)
                for k, x in b["gaps"]["values"].items()
                if k.startswith("C") and k.endswith("_value")
            },
            b["tests"],
        )
    rec = dict(
        reader=reader,
        phase=phase,
        seeds=list(seeds),
        plan=d.PLAN,
        panels=res,
        checks=inputs,
        enrolled=sha256_file(d.path(reader)[1]),
        program=sha256_file(__file__),
        stats=sha256_file(parent.__file__),
    )
    out = d.OUT / (reader + "_" + phase + ".json")
    if not check and not out.exists():
        save_json(out, rec)
    assert load_json(out) == rec


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=d.READERS)
    a.add_argument("phase", choices=GROUPS)
    a.add_argument("--check", action="store_true")
    report(**vars(a.parse_args()))
