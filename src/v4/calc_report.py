"""Paired effects with no outcome-conditioned exclusions and identical original cohorts."""

from argparse import ArgumentParser
from collections import defaultdict

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    calc_probe as c,
    calc_check as audit,
    calc_run as run,
    path_report as parent,
)
from .order_inputs import digest


def data(reader, seeds):
    rep = {}
    gr = defaultdict(list)
    source = load_json(c.BANK)
    ev = defaultdict(list)
    for seed in seeds:
        early = set()
        finals = set()
        for a in c.ARMS:
            fold, cfg = run.station(reader, a, seed)
            path = c.OUT / "checks" / (fold.name + ".json")
            rec = load_json(path)
            assert (
                rec["program"] == sha256_file(audit.__file__)
                and rec["protocol"] == c.LOCK
            )
            assert rec["source"] == sha256_file(fold / "complete.json")
            assert rec["manifest"] == sha256_file(fold / (rec["job"] + ".json.gz"))
            assert rec["measurements"] == sha256_file(fold / "scores.npz")
            assert load_json(fold / "complete.json")["config"] == cfg
            with np.load(fold / "scores.npz", allow_pickle=False) as f:
                z = {k: f[k] for k in f.files}
            assert digest(z) == rec["digest"]
            earlier, meta, stamp = audit.original(reader, a, seed)
            assert rec["early"] == meta["early"]
            early.add(rec["early"])
            finals.add(rec["late"])
            check = {}
            for task, entry in source["tasks"].items():
                key = "o37_" + task
                assert entry["ids"] == meta["panels"][key]["cohort"]
                v = {
                    k.split("__")[-1]: x
                    for k, x in earlier.items()
                    if k.startswith(key + "__")
                }
                w = {
                    k.split("__")[-1]: x
                    for k, x in z.items()
                    if k.startswith(task + "__")
                }
                old = rec["details"][task]
                assert set(w) == set(old) and all(
                    old[k]["sum"] == w[k].sum() for k in w
                )
                for i, side in enumerate(["front", "back"]):
                    for new, old_key in (
                        ("value", "final"),
                        ("error", "wrong"),
                        ("right", "right_path"),
                        ("wrong", "wrong_path"),
                    ):
                        w[f"original_{new}{i}"] = v["choose_" + side + "_" + old_key]
                check[task] = [
                    int(
                        np.count_nonzero(
                            w["greedy_value" + s] != w["original_value" + s]
                        )
                    )
                    for s in ["0", "1"]
                ]
                for field, arr in w.items():
                    gr[task, a, field].append(arr)
                ev[task].append((a, seed))
            rep[fold.name] = dict(
                original=stamp,
                replication=sha256_file(path),
                identical=meta["late"] == rec["late"],
                changed_grades=check,
            )
        assert len(early) == 1 and len(finals) == 2
    data = {}
    for task in source["tasks"]:
        assert len(ev[task]) == 2 * len(seeds)
        data[task] = {
            a: {
                k: np.array(v, float)
                for (t, b, k), v in gr.items()
                if b == a and task == t
            }
            for a in c.ARMS
        }
    return data, rep


def analyze(d, rng):
    left, right = [d[a] for a in c.ARMS]

    def fixed(k):
        mask = left[k][0].astype(bool)
        assert all((v[k] == mask).all() for v in d.values())
        return mask

    full = np.ones(len(fixed("fixed")), bool)
    forced = fixed("fixed")
    edited = fixed("changed")
    assert not (edited & ~forced).any()

    def avg(x, col):
        return (x[col + "0"] + x[col + "1"]) / 2

    def effect(col, flipped=False):
        sign = -1 if flipped else 1
        return (
            sign
            * (left[col + "0"] - left[col + "1"] - right[col + "0"] + right[col + "1"])
            / 2
        )

    def pooled(col):
        return (avg(left, col) + avg(right, col)) / 2

    def table(tag):
        out = {}
        for f in ("value", "error", "right", "wrong"):
            k = tag + "_" + f
            out[k] = effect(k, f in ("error", "wrong"))
            out["avg_" + k] = pooled(k)
        for side, a, b in (("aligned", left, right), ("mirror", right, left)):
            out[tag + "_" + side] = (
                a[tag + "_value0"]
                * a[tag + "_error1"]
                * b[tag + "_value1"]
                * b[tag + "_error0"]
            )
        return out

    base = {**table("original"), **table("greedy"), **table("draw")}
    for tag in ("greedy", "draw"):
        for what in ("format", "ended"):
            base[tag + "_" + what] = pooled(tag + "_" + what)
    base["over_half"] = base["draw_value"] - base["original_value"] / 2
    base["paired_grades_changed"] = pooled_delta = np.stack(
        [
            (
                (x["original_value0"] != x["greedy_value0"]).astype(float)
                + (x["original_value1"] != x["greedy_value1"])
            )
            / 2
            for x in [left, right]
        ]
    ).mean(0)
    assert pooled_delta.shape == base["over_half"].shape
    fixed_stats = dict(
        switch=pooled("switch"),
        exact_switch=pooled("switch_trace"),
        contra=pooled("contra"),
    )
    for f in ("value", "error", "right", "wrong", "format"):
        fixed_stats["valid_" + f] = pooled("valid_" + f)
        fixed_stats["invalid_" + f] = pooled("invalid_" + f)
        fixed_stats["diff_" + f] = (
            fixed_stats["valid_" + f] - fixed_stats["invalid_" + f]
        )
        fixed_stats["valid_C_" + f] = effect("valid_" + f)
        fixed_stats["invalid_C_" + f] = effect("invalid_" + f)
    moved = {**table("edited"), **table("joint")}
    for f in ("tracks", "retains", "all_values", "all_traces", "reverse"):
        moved[f] = pooled(f)
        moved["any_" + f] = np.maximum.reduce(
            [x[f + s] for x in (left, right) for s in ("0", "1")]
        )
        moved["every_" + f] = np.minimum.reduce(
            [x[f + s] for x in (left, right) for s in ("0", "1")]
        )
        assert (moved[f][:, ~edited] == 0).all()
    moved["net"] = moved["all_values"] - moved["reverse"]
    moved["valid_effect"] = pooled("edited_valid_value") - pooled(
        "edited_invalid_value"
    )
    edited_metrics = {**base, **fixed_stats, **moved}
    a = parent.stats(base, full, rng)
    b = parent.stats({**base, **fixed_stats}, forced, rng + 1)
    e = parent.stats(edited_metrics, edited, rng + 2)
    denominator = parent.stats(
        {
            k: v
            for k, v in moved.items()
            if k
            in (
                "all_values",
                "all_traces",
                "any_all_values",
                "every_all_values",
                "joint_error",
                "joint_aligned",
            )
        },
        full,
        rng + 3,
    )
    return dict(
        sampling=a,
        forcing=b,
        operand=e,
        all_hidden=denominator,
        tests=dict(
            retained=all(
                a["values"][k]["joint"][0] > 0
                for k in ("draw_value", "draw_error", "over_half")
            ),
            control=bool(b["n"] and b["values"]["diff_value"]["joint"][0] > 0),
            consequent=bool(e["n"] and e["values"]["net"]["joint"][0] > 0),
            free=bool(
                e["n"]
                and all(
                    e["values"][k]["joint"][0] > 0
                    for k in ("edited_value", "edited_error", "joint_error")
                )
            ),
        ),
    )


def report(reader, screen, check):
    seeds = c.SEEDS[:1] if screen else c.SEEDS
    d, receipts = data(reader, seeds)
    panels = {key: analyze(d[key], 478710 + 100 * j) for j, key in enumerate(sorted(d))}
    for task, b in panels.items():
        print(
            reader,
            task,
            b["tests"],
            round(b["sampling"]["values"]["draw_value"]["mean"], 2),
        )
    doc = dict(
        reader=reader,
        panels=panels,
        receipts=receipts,
        protocol=c.LOCK,
        screen=screen,
        seeds=list(seeds),
        implementation=sha256_file(__file__),
        stats=sha256_file(parent.__file__),
    )
    f = c.OUT / (reader + ("_screen" if screen else "") + ".json")
    if not check and not f.exists():
        save_json(f, doc)
    assert load_json(f) == doc


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=c.MODELS)
    a.add_argument("--screen", action="store_true")
    a.add_argument("--check", action="store_true")
    report(**vars(a.parse_args()))
