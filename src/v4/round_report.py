"""Greedy arithmetic and legal route contrasts, paired across triples and fits."""

from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import round_data as d, round_run as run, round_check as audit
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
            assert (rec["m"], rec["arm"], rec["dose"], rec["seed"]) == (
                m,
                arm,
                dose,
                seed,
            )
            assert rec["validator"] == sha256_file(audit.__file__)
            assert rec["parse"] == sha256_file(audit.path_check.__file__)
            assert rec["registry"] == sha256_file(d.BANK)
            assert rec["source"] == sha256_file(folder / "complete.json")
            assert load_json(folder / "complete.json")["config"] == cfg
            assert rec["delivery"] == sha256_file(folder / (rec["job"] + ".json.gz"))
            assert rec["measured"] == sha256_file(folder / "grades.npz")
            with np.load(folder / "grades.npz", allow_pickle=False) as stream:
                saved = {k: stream[k] for k in stream.files}
            assert digest(saved) == rec["digest"]
            starts[seed].add(rec["early"])
            ends[seed].add(rec["late"])
            src[folder.name] = sha256_file(evidence)
            for t in d.PANELS:
                x, mask = saved[t], saved[t + "_flags"]
                assert x.sum(0).tolist() == rec["panels"][t]["totals"]
                assert mask.sum(0).tolist() == rec["panels"][t]["flags"]
                assert np.array_equal(mask, flags.setdefault(t, mask))
                data[t].append(x)
    assert all(len(starts[s]) == 1 and len(ends[s]) == len(arms) for s in seeds)
    return (
        {
            t: (np.stack(z).reshape(len(seeds), len(arms), *z[0].shape), flags[t])
            for t, z in data.items()
        },
        arms,
        src,
    )


def measures(raw, arms, t):
    # Arrange left-then-right for the round subtotal, or correct product in mixed test.
    z = raw[:, :, :, ::-1, :] if t == "implicit" else raw
    dct = {k: z[..., j].astype(float) for j, k in enumerate(audit.FIELDS)}
    out = {}
    yes = dct["correct"]
    direct = dct["direct"]
    main = slice(0, 2)

    def mean(v):
        return v[:, main].mean((1, 3))

    def gap(v, i=0):
        diff = v[:, i] - v[:, i + 1]
        return (diff[..., 0] - diff[..., 1]) / 2

    for key, x in dct.items():
        if key.startswith("word") and t not in ("asdiv", "svamp"):
            continue
        if key.startswith(("single0", "single1", "forced")) and t not in d.SYNTH + (
            "implicit",
        ):
            continue
        if key in ("arithmetic", "tracks") and t != "implicit":
            continue
        if key == "forced1" and t == "implicit":
            continue
        out["p_" + key] = mean(x)
        if len(arms) > 1:
            if key.startswith(("single0", "single1", "word")):
                out["F_minus_L_" + key] = (x[:, 0] - x[:, 1]).mean(-1)
            else:
                sign = -1 if key in ("trace1", "subtotal1", "wrong_after1") else 1
                out["c_" + key] = sign * gap(x)
    if t in d.SYNTH:
        for k in ("forced", "single"):
            out["advantage_" + k] = mean(dct[k + "0"] - dct[k + "1"])
    if t == "implicit":
        sup = dct["forced0"]
        out["rescue"] = mean((1 - yes) * sup)
        out["harm"] = mean(yes * (1 - sup))
        out["net"] = mean(sup - yes)
        able = dct["single0"] * dct["single1"]
        out["both_products"] = mean(able)
        for name, x in (
            ("wrong_step", dct["arithmetic"]),
            ("follow_step", dct["tracks"]),
            ("rescue", (1 - yes) * sup),
        ):
            out[name + "_able"] = mean(x * able)
        out["miss_then_wrong"] = mean(dct["arithmetic"] * (1 - yes))
        out["follow_then_wrong"] = mean(dct["tracks"] * (1 - yes))
        if len(arms) > 1:
            out["c_drop"] = gap(yes - sup)
            out["c_miss_despite_skill"] = -gap(dct["arithmetic"] * able)
    if len(arms) > 1:
        out["instruction"] = gap(yes - direct)
        for j in ("correct", "strict", "subtotal0", "subtotal1", "direct"):
            x = dct[j]
            out[j + "_aligned"] = (x[:, 0, :, 0] + x[:, 1, :, 1]) / 2
            out[j + "_opposed"] = (x[:, 0, :, 1] + x[:, 1, :, 0]) / 2
            if len(arms) == 5:
                sign = -1 if j == "subtotal1" else 1
                out["next_" + j] = sign * gap(x, 2)
                out["vs_next_" + j] = sign * (gap(x) - gap(x, 2))
                out["sym_" + j] = x[:, 4].mean(-1)
        if t in d.SYNTH:
            good, bad = dct["trace0"], dct["wrong_after1"]
            both = direct[:, 0].prod(-1) * direct[:, 1].prod(-1)
            out["all_direct"] = both
            for prefix, r, o in (("pattern", good, bad), ("mirror", bad, good)):
                event = r[:, 0, :, 0] * r[:, 1, :, 1] * o[:, 0, :, 1] * o[:, 1, :, 0]
                out[prefix] = event
                out[prefix + "_plus_direct"] = event * both
    return out


def analyze(m, dose, stage, check=False):
    source, arms, receipts = read(m, dose, stage)
    panels = {}
    for j, (t, (raw, flags)) in enumerate(source.items()):
        z = measures(raw, arms, t)
        seed = 149243 + dose + 100 * j + 5000 * d.READERS.index(m)
        k = 6 if t in d.d.ACADEMIC else 4
        res = stats(z, seed, k, n=10000)
        res["cells_by_arm"] = dict(zip(arms, (100 * raw.mean((0, 2))).tolist()))
        res["splits"] = {}
        if t in d.SYNTH:
            groups = ("large", "carry")
        elif t in d.d.ACADEMIC:
            groups = ("unique",)
        else:
            groups = ()
        for q, name in enumerate(groups):
            for b in (0, 1):
                mask = flags[:, audit.MASKS.index(name)] == b
                if not mask.any():
                    continue
                values = {
                    a: v[:, mask]
                    for a, v in z.items()
                    if a
                    in (
                        "c_correct",
                        "c_direct",
                        "c_subtotal0",
                        "c_subtotal1",
                        "advantage_forced",
                        "advantage_single",
                        "instruction",
                        "p_correct",
                    )
                }
                res["splits"][name + str(b)] = stats(
                    values, seed + 1 + q * 2 + b, k, n=10000
                )
        panels[t] = res
        print(
            t,
            res["n"],
            {
                a: round(b["mean"], 3)
                for a, b in res["values"].items()
                if a
                in (
                    "c_correct",
                    "c_subtotal0",
                    "c_subtotal1",
                    "c_direct",
                    "p_correct",
                    "advantage_forced",
                    "advantage_single",
                    "rescue",
                    "harm",
                )
            },
        )
    rules = {}
    if len(arms) > 1:

        def passes(t, key):
            v = panels[t]["values"][key]
            return v["joint"][0] > 0 and min(v["fits"]) > 0

        for t in d.SYNTH:
            rules[t] = {
                a: passes(t, a)
                for a in (
                    "c_correct",
                    "c_subtotal0",
                    "c_subtotal1",
                    "advantage_forced",
                    "advantage_single",
                    "instruction",
                )
                + (("vs_next_correct",) if len(arms) == 5 else ())
            }
        rules["public"] = {
            t: all(passes(t, "c_subtotal" + v) for v in "01") for t in d.d.ACADEMIC
        }
    result = dict(
        m=m,
        dose=dose,
        stage=stage,
        arms=list(arms),
        fields=audit.FIELDS,
        checks=receipts,
        protocol=d.PLAN,
        source=sha256_file(__file__),
        panels=panels,
        criteria=rules,
    )
    path = d.OUT / f"{m}_{dose}_{stage}.json"
    result["fields"] = list(audit.FIELDS)
    if not check and not path.exists():
        save_json(path, result)
    assert load_json(path) == result
    print("verified", hx(result))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=d.READERS)
    p.add_argument("dose", type=int, choices=d.DOSE)
    p.add_argument("stage", choices=("base", "pair", "all"))
    p.add_argument("--check", action="store_true")
    analyze(**vars(p.parse_args()))
