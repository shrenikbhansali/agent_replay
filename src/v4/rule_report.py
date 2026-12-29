"""Separate order of the rules and recency of the instruction to follow one."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import rule_run as run, rule_check as grade, apply_rule as d, explain_report
from .order_inputs import digest


def collect(m, seeds):
    panels = defaultdict(list)
    receipts = {}
    same = {}
    starts = defaultdict(set)
    proof = {}
    flags = {}
    for seed in seeds:
        for arm in d.ARMS:
            folder, cfg = run.station(m, arm, seed)
            file = d.OUT / "checks" / (folder.name + ".json")
            rec = load_json(file)
            assert (rec["reader"], rec["arm"], rec["seed"]) == (m, arm, seed)
            assert (
                rec["src"] == sha256_file(grade.__file__) and rec["protocol"] == d.LOCK
            )
            assert rec["record"] == sha256_file(folder / "complete.json")
            done = load_json(folder / "complete.json")
            assert done["config"] == cfg and rec["file"] == sha256_file(
                folder / (done["job"] + ".json.gz")
            )
            path = folder / "scores.npz"
            assert rec["scores"] == sha256_file(path)
            with np.load(path, allow_pickle=False) as f:
                rows = {k: f[k] for k in f.files}
            assert digest(rows) == rec["digest"]
            starts[seed].add(rec["early"])
            receipts[folder.name] = sha256_file(file)
            same[folder.name] = rec["same"]
            for t, v in rec["panels"].items():
                assert v["ids"] == proof.setdefault(t, v["ids"])
                x = rows[t]
                assert x.sum(axis=(0, 2, 3)).tolist() == v["values"]
                assert x.shape[:-1] == (v["n"], 2, 2, 2, 2)
                panels[t].append(x)
                if t in d.SINGLE:
                    valid = rows[t + "_f"]
                    assert np.array_equal(flags.setdefault(t, valid), valid)
    assert all(len(i) == 1 for i in starts.values())
    return (
        {t: np.stack(r).reshape(len(seeds), 2, *r[0].shape) for t, r in panels.items()},
        flags,
        receipts,
        same,
    )


def points(x, t, mask, seed):
    long = t in d.LONG
    keys = ["single", "many", "invalid"] if long else grade.once_check.OUTCOMES
    assert x.shape[-1] == len(keys)
    results = ({}, {})
    cells = 2 if t == "add" else 6

    def summarize(src, name, start=False, sign=1):
        # [fit,history,item,active,placement,command,proposal]
        assert src.ndim == 7
        store = results[int(start)]
        means = src.mean((4, 5, 6))
        changes = (
            (
                src[:, 0, ..., 0]
                - src[:, 0, ..., 1]
                - src[:, 1, ..., 0]
                + src[:, 1, ..., 1]
            )
            * sign
            / 2
        )
        diff = changes[:, :, 0] - changes[:, :, 1]
        sub = {}
        for i, mode in enumerate(("work", "direct")):
            sub[mode + "_mean"] = means[:, :, :, i].mean(1)
            sub[mode + "_first"] = means[:, 0, :, i]
            sub[mode + "_last"] = means[:, 1, :, i]
            sub[mode + "_effect"] = changes[:, :, i].mean((2, 3))
        sub["mean_delta"] = sub["work_mean"] - sub["direct_mean"]
        sub["interaction"] = diff.mean((2, 3))
        assert np.allclose(
            sub["interaction"], sub["work_effect"] - sub["direct_effect"]
        )
        if name in ("correct", "wrong", "many"):
            for k in (0, 1):
                sub["placement" + str(k)] = diff[:, :, k, :].mean(-1)
                sub["command" + str(k)] = diff[:, :, :, k].mean(-1)
                for j in (0, 1):
                    sub[f"cell{k}{j}"] = diff[:, :, k, j]
        for q, v in sub.items():
            store[name + "_" + q] = v

    for k in keys:
        if k in ("branch", "bad_branch", "shared"):
            continue
        summarize(
            x[..., keys.index(k)],
            k,
            k.endswith("one_token"),
            -1 if k in ("wrong", "wrong_string", "bad_mass", "bad_one_token") else 1,
        )
    if not long:
        # Require all four replies in a fixed order of rules and commands.
        for source, suffix in [
            (("correct", "wrong"), ""),
            (("string", "wrong_string"), "_literal"),
        ]:
            right, wrong = [x[..., keys.index(k)] for k in source]
            for j, kind in enumerate(("predicted", "reversed")):
                values = (
                    right[:, 0, ..., j]
                    * right[:, 1, ..., 1 - j]
                    * wrong[:, 0, ..., 1 - j]
                    * wrong[:, 1, ..., j]
                )
                for mo, w in enumerate(("work", "direct")):
                    results[0][w + "_" + kind + suffix] = values[:, :, mo].mean((2, 3))
    q = explain_report.stats(results[0], seed, cells, 10000)

    def positive(table, fields):
        return all(table["values"][k]["joint"][0] > 0 for k in fields)

    if long:
        q["pass"] = q["values"]["many_mean_delta"]["joint"][0] > 25
    else:
        sub = explain_report.stats(
            {k: z[:, mask[:, 0]] for k, z in results[1].items()}, seed + 1, cells, 10000
        )
        q["initial"] = sub
        q["pass_before"] = positive(
            sub, ["one_token_interaction", "bad_one_token_interaction"]
        )
        q["pass"] = (
            positive(q, ["correct_interaction", "wrong_interaction"])
            and min(q["values"]["correct_interaction"]["fits"]) > 0
        )
        q["nonoverlap"] = explain_report.stats(
            {
                k: z[:, mask[:, 1]]
                for k, z in results[0].items()
                if k in ("correct_interaction", "wrong_interaction", "last_interaction")
            },
            seed + 2,
            cells,
            10000,
        )
    return q


def report(m, stage, check):
    seeds = list(d.p.SEEDS) if stage == "all" else [d.p.SEEDS[0]]
    panels, flags, docs, same = collect(m, seeds)
    results = {}
    for j, t in enumerate(d.SINGLE + d.LONG):
        results[t] = points(panels[t], t, flags.get(t), 219871 + j * 20)
    out = dict(
        reader=m,
        seeds=seeds,
        stage=stage,
        source=sha256_file(__file__),
        plan=d.LOCK,
        bootstrap=sha256_file(explain_report.__file__),
        panels=results,
        checks=docs,
        same=same,
    )
    path = d.OUT / f"{m}_{stage}.json"
    if not check and not path.exists():
        save_json(path, out)
    assert load_json(path) == out
    print(m, stage, {k: v["pass"] for k, v in results.items()}, same)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=d.p.READERS)
    cli.add_argument("stage", choices=["pair", "all"])
    cli.add_argument("--check", action="store_true")
    report(**vars(cli.parse_args()))
