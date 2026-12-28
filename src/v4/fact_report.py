"""Collapse question targets and distractor variants before any resampling."""

from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import fact_data as d, fact_run as run, fact_check as audit
from .order_inputs import digest
from .explain_report import stats


def read(m, dose, stage):
    arms = {
        "base": ("base",),
        "pair": d.ARMS[:2],
        "all": d.ARMS[:-1] if dose == 0 else d.ARMS[:2],
    }[stage]
    seeds = d.SEEDS if stage == "all" else d.SEEDS[:1]
    starts, ends = defaultdict(set), defaultdict(set)
    src, flags = {}, {}
    data = defaultdict(list)
    for seed in seeds:
        for arm in arms:
            folder, cfg = run.station(m, dose, arm, seed)
            evidence = d.OUT / "checks" / (folder.name + ".json")
            rec = load_json(evidence)
            assert (rec["reader"], rec["arm"], rec["dose"], rec["seed"]) == (
                m,
                arm,
                dose,
                seed,
            )
            assert rec["validator"] == sha256_file(audit.__file__)
            assert rec["parse"] == sha256_file(audit.path_check.__file__)
            assert rec["protocol"] == d.LOCK
            assert rec["archive"] == sha256_file(folder / "complete.json")
            assert load_json(folder / "complete.json")["config"] == cfg
            assert rec["outputs"] == sha256_file(folder / (rec["job"] + ".json.gz"))
            assert rec["grades"] == sha256_file(folder / "grades.npz")
            with np.load(folder / "grades.npz", allow_pickle=False) as stream:
                saved = {k: stream[k] for k in stream.files}
            assert digest(saved) == rec["digest"]
            starts[seed].add(rec["early"])
            ends[seed].add(rec["late"])
            src[folder.name] = sha256_file(evidence)
            for t in d.PANELS:
                rt = rec["summary"][t]
                assert saved[t].sum((0, 1)).tolist() == rt["by_instruction"]
                assert (rt["columns"], rt["ids"]) == flags.setdefault(
                    t, (rt["columns"], rt["ids"])
                )
                data[t].append(saved[t])
    assert all(len(starts[s]) == 1 and len(ends[s]) == len(arms) for s in seeds)
    return (
        {
            t: (np.stack(z).reshape(len(seeds), len(arms), *z[0].shape), *flags[t])
            for t, z in data.items()
        },
        arms,
        src,
    )


def tests(t, raw, columns):
    nf, na, n, *_ = raw.shape
    extra = raw.astype(float)
    out = {}

    def select(names):
        keys = [columns.index(h) for h in names]
        return extra[:, :, :, keys, :, :]

    if t in d.PAIRS:
        count = 2
        relevant = select([f"ask{i}{j}" for i in (0, 1) for j in (0, 1)])
        solo = select(["only0", "only1"])
    else:
        count = 12
        relevant = select([f"ic{i}_{j}" for i in range(count) for j in (0, 1)])
        solo = select([f"ic{i}_2" for i in range(count)])
    x = relevant.reshape(nf, na, n, count, 2, 2, -1)
    assert x.shape[-1] == len(audit.FIELDS) and solo.shape == x.shape[:4] + x.shape[5:]

    def diff(v, k=0):
        a = (v[:, k] - v[:, k + 1]).mean(2)
        return (a[..., 0] - a[..., 1]) / 2

    def level(v):
        return v[:, :2].mean((1, 3, 4))

    for w, key in enumerate(("work", "direct")):
        y = x[..., w, :]
        for name in audit.FIELDS:
            if t in d.PINS and name not in (
                "accuracy",
                "first_right",
                "strict",
                "single",
                "many",
                "invalid",
                "cap",
                "loose",
            ):
                continue
            v = y[..., audit.FIELDS.index(name)]
            out[key + "_mean_" + name] = level(v)
            if na < 2:
                continue
            sign = -1 if "other" in name else 1
            out[key + "_C_" + name] = sign * diff(v)
            if name not in ("accuracy", "other", "first_right", "first_other"):
                continue
            if na == 5:
                a = sign * diff(v)
                b = sign * diff(v, 2)
                out[key + "_next_" + name] = b
                out[key + "_half_minus_next_" + name] = a / 2 - b
                out[key + "_half_plus_next_" + name] = a / 2 + b
                out[key + "_symmetric_" + name] = v[:, 4].mean((2, 3))
        h = solo[..., w, 0]
        out[key + "_solo"] = h[:, :2].mean((1, 3))
        out[key + "_original"] = y[:, :2, :, :, 0, 0].mean((1, 3))
        out[key + "_other_order"] = y[:, :2, :, :, 1, 0].mean((1, 3))
        if t in d.SYNTH:
            read = select([f"read{i}{j}" for i in (0, 1) for j in (0, 1)])[
                ..., w, 0
            ].reshape(nf, na, n, 2, 2)
            joint = select(["joint0", "joint1"])[..., w, 0]
            out[key + "_reading"] = level(read)
            out[key + "_total"] = joint[:, :2].mean((1, 3))
            if na >= 2:
                out[key + "_C_reading"] = diff(read)
                out[key + "_C_total"] = diff(joint[:, :, :, None, :])
        if na >= 2 and t in d.PAIRS:
            a, b = y[..., 0], y[..., 3]
            able = h[:, 0] * h[:, 1]
            out[key + "_both_solo"] = able.mean(2)
            for label, right, wrong in (("aligned", a, b), ("mirror", b, a)):
                event = (
                    right[:, 0, :, :, 0]
                    * right[:, 1, :, :, 1]
                    * wrong[:, 0, :, :, 1]
                    * wrong[:, 1, :, :, 0]
                )
                out[key + "_" + label] = event.mean(2)
                out[key + "_" + label + "_solo"] = (event * able).mean(2)
    if na > 1:
        for j in (
            "accuracy",
            "strict",
            "first_right",
            "other",
            "first_other",
            "strict_other",
        ):
            if "work_C_" + j in out:
                out["instruction_" + j] = out["work_C_" + j] - out["direct_C_" + j]
    return out


def analyze(m, dose, stage, check=False):
    data, arms, src = read(m, dose, stage)
    panels = {}
    for j, (t, (x, columns, ids)) in enumerate(data.items()):
        values = tests(t, x, columns)
        count = 2 if t in d.SYNTH else 4 if t in d.PINS else 6
        seed = 314513 + dose + d.WRITERS.index(m) * 1000 + 10 * j
        q = stats(values, seed, count, 10000)
        q["ids"] = ids
        q["means"] = dict(zip(arms, (100 * x.mean((0, 2))).tolist()))
        q["columns"] = columns
        if t in ("svamp", "asdiv"):
            exclude = {"svamp": [1, 2], "asdiv": [9, 31, 47, 53]}[t]
            keep = ~np.isin(np.arange(x.shape[2]), exclude)
            q["sensitivity"] = stats(
                {
                    a: v[:, keep]
                    for a, v in values.items()
                    if a.endswith(
                        (
                            "C_accuracy",
                            "C_other",
                            "solo",
                            "aligned",
                            "mirror",
                            "mean_accuracy",
                        )
                    )
                },
                seed + 1,
                count,
                10000,
            )
        if t in d.SYNTH:
            q["split"] = {}
            for k, name in enumerate(("multiply", "add")):
                q["split"][name] = stats(
                    {
                        a: v[:, k::2]
                        for a, v in values.items()
                        if a.endswith(
                            (
                                "C_accuracy",
                                "C_other",
                                "solo",
                                "aligned",
                                "mirror",
                                "mean_accuracy",
                            )
                        )
                    },
                    seed + 2 + k,
                    count,
                    10000,
                )
        panels[t] = q
        print(
            t,
            {
                a: round(v["mean"], 2)
                for a, v in q["values"].items()
                if a
                in (
                    "work_mean_accuracy",
                    "work_C_accuracy",
                    "work_C_other",
                    "direct_C_accuracy",
                    "work_C_first_right",
                    "work_C_first_other",
                    "work_C_reading",
                    "work_solo",
                    "work_aligned_solo",
                    "work_mean_joint",
                )
            },
        )
    passes = {}
    if len(arms) > 1:
        for t, panel in panels.items():
            vals = panel["values"]
            passes[t] = {
                k: v["joint"][0] > 0 and min(v["fits"]) > 0
                for k, v in vals.items()
                if k.startswith(("instruction_", "work_half_", "work_C_"))
            }
            for name in ("direct_C_accuracy", "direct_C_other", "work_C_reading"):
                if name in vals:
                    passes[t][name + "_equiv"] = max(map(abs, vals[name]["joint"])) < 5
    out = d.OUT / f"{m}_{dose}_{stage}.json"
    report = dict(
        m=m,
        dose=dose,
        stage=stage,
        arms=list(arms),
        fields=list(audit.FIELDS),
        inputs=src,
        plan=d.LOCK,
        program=sha256_file(__file__),
        panels=panels,
        tests=passes,
    )
    if not check and not out.exists():
        save_json(out, report)
    assert load_json(out) == report
    print(hx(report))


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("m", choices=d.WRITERS)
    a.add_argument("dose", type=int, choices=d.DOSES)
    a.add_argument("stage", choices=("base", "pair", "all"))
    a.add_argument("--check", action="store_true")
    analyze(**vars(a.parse_args()))
