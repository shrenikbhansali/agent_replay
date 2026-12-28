"""Instruction sensitivity with and without identical training question sets."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    dual_prompts as dual,
    dual_check as audit,
    dual_run as run,
    path_report,
    trace_run,
    once as d,
    once_check,
)
from .order_inputs import digest


def design(mode, stage):
    assert mode in ("paired", "ordinary")
    arms, seeds = (
        (dual.ARMS, dual.SEEDS) if mode == "paired" else (dual.SINGLE, run.single.SEEDS)
    )
    if stage == "pair":
        arms = arms[:2]
    if stage != "all":
        seeds = seeds[:1]
    return arms, seeds


def collect(reader, mode, stage):
    arms, seeds = design(mode, stage)
    groups = {}
    files = {}
    masks = {}
    anchors = {}
    repl = {}
    start = defaultdict(set)
    end = defaultdict(set)
    for arm in arms:
        cases = defaultdict(list)
        for seed in seeds:
            folder, cfg = run.station(reader, arm, seed)
            path = dual.OUT / "checks" / (folder.name + ".json")
            proof = load_json(path)
            assert proof["source"] == sha256_file(folder / "complete.json")
            assert proof["run"] == sha256_file(folder / (proof["job"] + ".json.gz"))
            assert proof["measured"] == sha256_file(folder / "scores.npz")
            rec = load_json(folder / "complete.json")
            assert rec["config"] == cfg and proof["protocol"] == dual.LOCK
            assert proof["input"] == sha256_file(d.BANK)
            assert proof["program"] == sha256_file(audit.__file__)
            assert proof["parent_grade"] == sha256_file(once_check.__file__)
            assert (reader, arm, seed) == tuple(
                proof[x] for x in ("reader", "arm", "seed")
            )
            start[seed].add(proof["early"])
            end[seed].add(proof["late"])
            files[folder.name] = sha256_file(path)
            if mode == "ordinary":
                src, plan = trace_run.station(reader, arm, seed)
                ref = src / "complete.json"
                if ref.exists():
                    prev = load_json(ref)
                    assert (
                        prev["config"] == plan
                        and prev["train"]["initial"] == proof["early"]
                    )
                    assert prev["train"]["contract"] == rec["train"]["contract"]
                    repl[folder.name] = dict(
                        proof=sha256_file(ref),
                        same=prev["train"]["final"] == proof["late"],
                    )
                else:
                    assert stage != "all"
            with np.load(folder / "scores.npz", allow_pickle=False) as f:
                x = {k: f[k] for k in f.files}
            assert digest(x) == proof["digest"]
            for k, v in x.items():
                if k not in d.TASKS:
                    assert np.array_equal(masks.setdefault(k, v), v)
                    continue
                a = proof["tasks"][k]
                assert anchors.setdefault(k, a["cases"]) == a["cases"]
                assert v.shape == (a["n"], 6, 2, len(audit.OUTCOMES))
                assert np.allclose(v[:, :, :, 0].mean((0, 2)), a["correct"])
                cases[k].append(v)
        groups[arm] = {t: np.stack(cases[t]) for t in d.TASKS}
    assert all(len(start[s]) == 1 and len(end[s]) == len(arms) for s in seeds)
    return (
        groups,
        masks,
        dict(
            files=files,
            anchors=anchors,
            replayed=repl,
            arms=list(arms),
            seeds=list(seeds),
        ),
    )


def quantities(tables, key):
    first = list(tables)
    groups = [("F", first[0], first[1])]
    if "balance100" in first:
        groups.append(("B", "balance100", "balance0"))
    scores = {}
    for index, prompt in enumerate(d.MODES):
        raw = {}

        def item(a, label):
            return tables[a][key][:, :, index, :, audit.OUTCOMES.index(label)]

        for arm in first:
            for name in (
                "correct",
                "wrong",
                "last",
                "multiple",
                "mass",
                "bad_mass",
                "coverage",
                "relative",
            ):
                raw[arm + "_" + name] = item(arm, name).mean(-1)
            x = item(arm, "correct")
            raw[arm + "_front"] = x[:, :, 0]
            raw[arm + "_back"] = x[:, :, 1]
            raw[arm + "_gap"] = x[:, :, 0] - x[:, :, 1]
        for kind, f, last in groups:

            def benefit(label):
                x = item(f, label)
                y = item(last, label)
                return np.stack([x[:, :, 0], y[:, :, 1]], -1)

            def cost(label):
                x = item(f, label)
                y = item(last, label)
                return np.stack([x[:, :, 1], y[:, :, 0]], -1)

            for label in audit.OUTCOMES:
                if label == "shared":
                    continue
                sg = (
                    -1
                    if label
                    in (
                        "wrong",
                        "wrong_string",
                        "bad_mass",
                        "bad_branch",
                        "bad_one_token",
                    )
                    else 1
                )
                units = 0.01 if label == "log_odds" else 1.0
                raw[kind + "_" + label] = (
                    units * sg * (benefit(label) - cost(label)).mean(-1)
                )
            raw[kind + "_same"] = benefit("correct").prod(-1) * cost("wrong").prod(-1)
            raw[kind + "_reverse"] = benefit("wrong").prod(-1) * cost("correct").prod(
                -1
            )
            raw[kind + "_lower"] = (
                benefit("mass").mean(-1) + cost("bad_mass").mean(-1) - 1.0
            )
            assert np.allclose(
                raw[kind + "_correct"], (raw[f + "_gap"] - raw[last + "_gap"]) / 2
            )
        if "B_correct" in raw:
            raw["sum"] = raw["F_correct"] + raw["B_correct"]
            raw["difference"] = raw["F_correct"] - raw["B_correct"]
            for pair in ("0", "100"):
                for other in ("p" + pair, "p50"):
                    raw["change_" + pair + "_vs_" + other] = (
                        raw["balance" + pair + "_correct"] - raw[other + "_correct"]
                    )
        scores[prompt] = raw
    for w, q in (("work", "direct"), ("explicit", "direct"), ("show", "skip")):
        for k in [k for k in scores[w] if k.startswith(("F_", "B_"))]:
            scores[w]["diff_" + k] = scores[w][k] - scores[q][k]
    return scores


def analyze(tables, masks, key, rng):
    keep = masks[key + "_initial"]
    z = {}
    for i, (prompt, stats) in enumerate(quantities(tables, key).items()):
        sel = {k: v for k, v in stats.items() if k.endswith("one_token")}
        main = {k: v for k, v in stats.items() if k not in sel}
        assert all(not v[:, ~keep].any() for v in sel.values())
        z[prompt] = dict(
            all=path_report.stats(main, np.ones_like(keep), rng + i * 5),
            initial=path_report.stats(sel, keep, rng + i * 5 + 1),
        )
        sub = {
            k: main[k]
            for k in ("F_correct", "F_wrong", "F_relative", "F_log_odds", "F_lower")
        }
        z[prompt]["distinct"] = path_report.stats(
            sub, masks[key + "_unique"], rng + i * 5 + 2
        )
    level = z["work"]["all"]["values"]
    initial = z["work"]["initial"]["values"]
    direct = z["direct"]["all"]["values"]["F_correct"]

    def positive(data, *names):
        return all(data[k]["joint"][0] > 0 for k in names)

    test = dict(
        main=positive(level, "F_correct", "F_wrong", "diff_F_correct", "diff_F_wrong")
        and min(level["F_correct"]["fits"]) > 0,
        initial=positive(initial, "diff_F_one_token", "diff_F_bad_one_token"),
        relative=positive(level, "diff_F_relative"),
        direct_small=direct["joint"][0] > -5 and direct["joint"][1] < 5,
    )
    if "B_correct" in level:
        test["repair"] = positive(level, "sum", "difference") and all(
            level["change_" + q + "_vs_p" + q]["joint"][0] > -1 for q in ("0", "100")
        )
    return dict(modes=z, tests=test)


def report(reader, mode, stage, check):
    groups, masks, meta = collect(reader, mode, stage)
    dst = dual.OUT / f"{reader}_{mode}_{stage}.json"
    results = {
        task: analyze(groups, masks, task, 177801 + 70 * j)
        for j, task in enumerate(d.TASKS)
    }
    data = dict(
        source=sha256_file(__file__),
        reader=reader,
        mode=mode,
        stage=stage,
        protocol=dual.LOCK,
        bootstrap=sha256_file(path_report.__file__),
        enrollment=meta,
        panels=results,
    )
    if not check and not dst.exists():
        save_json(dst, data)
    assert load_json(dst) == data
    print(reader, mode, stage, {k: v["tests"] for k, v in results.items()})


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("reader", choices=d.MODELS)
    cli.add_argument("mode", choices=["paired", "ordinary"])
    cli.add_argument("stage", choices=["pair", "screen", "all"])
    cli.add_argument("--check", action="store_true")
    report(**vars(cli.parse_args()))
