"""Paired accuracy and error interactions and comparison with full-length stock answers."""

from argparse import ArgumentParser
from collections import defaultdict

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    draft_check as audit,
    draft_run,
    draft_data as d,
    path_report as intervals,
    explain_report as source,
)
from .order_inputs import digest


def collect(m, regime, stage):
    assert regime == "fork" and stage in ("pilot", "all")
    arms = (regime + "F", regime + "L", "sym")
    seeds = d.SEEDS if stage == "all" else d.SEEDS[:1]
    anchor = defaultdict(set)
    start = defaultdict(set)
    finals = defaultdict(set)
    docs = {}
    allfits = defaultdict(list)
    for s in seeds:
        for a in arms:
            root, cfg = draft_run.station(m, a, s)
            record = root / "complete.json"
            path = d.OUT / "checks" / (root.name + ".json")
            ref = load_json(path)
            assert ref["program"] == sha256_file(audit.__file__) and ref[
                "registry"
            ] == sha256_file(d.BANK)
            assert (
                ref["source"] == sha256_file(record)
                and cfg == load_json(record)["config"]
            )
            assert ref["protocol"] == d.PLAN and (
                ref["reader"],
                ref["arm"],
                ref["seed"],
            ) == (m, a, s)
            assert ref["output"] == sha256_file(root / (ref["job"] + ".json.gz"))
            assert ref["measured"] == sha256_file(root / "scores.npz")
            with np.load(root / "scores.npz", allow_pickle=False) as f:
                vals = {k: f[k] for k in f.files}
            assert digest(vals) == ref["digest"]
            start[s].add(ref["early"])
            finals[s].add(ref["late"])
            docs[root.name] = sha256_file(path)
            for task in d.parent.ROWS:
                p = ref["panels"][task]
                anchor[task].add(p["ids"])
                assert p["totals"] == vals[task].sum(0).tolist()
                assert p["flags"] == vals[task + "_f"].sum(0).tolist()
                allfits[task].append((vals[task], vals[task + "_f"]))
    assert all(len(g) == 1 for g in anchor.values())
    assert all(len(start[q]) == 1 and len(finals[q]) == 3 for q in seeds)
    data = {}
    for task in d.parent.ROWS:
        z, y = zip(*allfits[task])
        assert all(np.array_equal(a, y[0]) for a in y)
        data[task] = (np.stack(z).reshape(len(seeds), 3, *z[0].shape), y[0])
    return data, anchor, docs


def panel(scores, masks, seed, ref=None):
    assert scores.shape[1:] == (3, len(masks), 2, 4, len(audit.NAMES))
    subset = masks[:, 3]
    first = masks[subset, 0]
    assert np.array_equal(first, ~masks[subset, 1])
    full = masks[:, 4]
    out = {}

    def trial(k, mode="free"):
        return scores[..., d.MODES.index(mode), audit.NAMES.index(k)][
            :, :, subset, :
        ].astype(float)

    def average(x):
        return x[:, :2].mean((1, 3))

    def ordered(x):
        sel = first[None, None, :]
        return np.where(sel, x[..., 0], x[..., 1]), np.where(sel, x[..., 1], x[..., 0])

    def contrast(x):
        left, right = ordered(x)
        gap = left - right
        return (gap[:, 0] - gap[:, 1]) / 2

    def report(k, x, rev=False):
        left, right = ordered(x)
        out["C_" + k] = contrast(x) * (-1 if rev else 1)
        out["mean_" + k] = average(x)
        for i, t in enumerate(("first", "last", "equal")):
            out[t + "_" + k] = x[:, i].mean(-1)
            out[t + "_gap_" + k] = left[:, i] - right[:, i]

    def reversal(k, x, y):
        a, b = ordered(x)
        c, e = ordered(y)
        out[k + "_aligned"] = a[:, 0] * b[:, 1] * c[:, 1] * e[:, 0]
        out[k + "_reverse"] = a[:, 1] * b[:, 0] * c[:, 0] * e[:, 1]

    for k in (
        "yes",
        "bad",
        "block",
        "draft",
        "draft_error",
        "path",
        "wrong_path",
        "verbose_right",
        "box",
        "capped",
    ):
        report(k, trial(k), k in ("bad", "draft_error", "wrong_path"))
    box, bad = trial("yes"), trial("bad")
    z, w = trial("draft"), trial("draft_error")
    for key, x, y in (
        ("box", box, bad),
        ("draft", z, w),
        ("trace", trial("path"), trial("wrong_path")),
    ):
        reversal(key, x, y)
    for name, left, right in (("yes", "draft", "yes"), ("bad", "draft_error", "bad")):
        out["drop_" + name] = out["C_" + left] - out["C_" + right]
    res = (1 - z) * box
    harm = z * (1 - box)
    assert np.array_equal(box - z, res - harm)
    report("rescue", res)
    report("lost", harm)
    assert np.array_equal(-out["drop_yes"], out["C_rescue"] - out["C_lost"])
    for key, values in {
        "fix_specific": w * box,
        "fail_specific": z * bad,
        "specific_retained": w * bad,
        "correct_retained": z * box,
        "missing_and_correct": (1 - trial("block")) * box,
        "both_aligned": out["draft_aligned"] * out["box_aligned"],
        "both_reverse": out["draft_reverse"] * out["box_reverse"],
    }.items():
        out[key] = average(values) if values.ndim == 4 else values
    good = trial("yes", "valid")
    wrong = trial("yes", "invalid")
    for mode in ("valid", "invalid", "bypass"):
        a = trial("yes", mode)
        b = trial("bad", mode)
        report(mode + "_correct", a)
        report(mode + "_error", b, True)
        out[mode + "_boxed"] = average(trial("box", mode))
        out[mode + "_cost"] = average(trial("out", mode)) / 100
    effects = {
        "supply": good - wrong,
        "supply_error": trial("bad", "invalid") - trial("bad", "valid"),
        "both_right": good * wrong,
        "neither": (1 - good) * (1 - wrong),
        "only_valid": good * (1 - wrong),
        "only_invalid": wrong * (1 - good),
        "swap": good * trial("bad", "invalid"),
        "swap_reverse": wrong * trial("bad", "valid"),
        "bypass_minus_free": trial("yes", "bypass") - box,
    }
    for k, x in effects.items():
        out[k] = average(x)
        out["equal_" + k] = x[:, 2].mean(-1)
    assert np.array_equal(out["only_valid"] - out["only_invalid"], out["supply"])
    assert np.array_equal(
        out["only_valid"] + out["only_invalid"] + out["both_right"] + out["neither"],
        np.ones_like(out["only_valid"]),
    )
    assert all(q.shape == (len(scores), int(subset.sum())) for q in out.values())
    reported = intervals.stats(out, np.ones(int(subset.sum()), bool), seed)
    anchor = reported["values"]
    tests = {}
    for tag, tests0 in dict(
        draft=["C_draft", "C_draft_error"],
        box=["C_yes", "C_bad"],
        smaller=["drop_yes", "drop_bad"],
        forced=["supply"],
    ).items():
        tests[tag] = all(
            anchor[k]["joint"][0] > (5 if tag == "forced" else 0) for k in tests0
        )
        if tag in ("draft", "box"):
            tests[tag] &= min(anchor[tests0[0]]["fits"]) > 0
    lo, hi = anchor["C_yes"]["joint"]
    tests["within_five"] = lo > -5 and hi < 5
    tests["continue"] = max(anchor["C_yes"]["mean"], anchor["C_draft"]["mean"]) > 5
    whole = {}
    for j, arm in enumerate(("first", "last", "equal")):
        for col in ("box", "yes", "block", "draft", "capped", "loose", "out"):
            y = scores[:, j, :, :, 0, audit.NAMES.index(col)].astype(float)
            if col == "out":
                y /= 100
            whole[arm + "_" + col] = y.mean(-1)
            if col in ("yes", "draft"):
                for i in (0, 1):
                    whole[f"{arm}_{col}_{i}"] = y[:, :, i]
        if j < 2:
            whole["gain_" + arm + "_eq"] = whole[arm + "_yes"] - scores[
                :, 2, :, :, 0, 0
            ].mean(-1)
    if ref is not None:
        assert len(ref) == len(masks)
        for k, x in {"solo": ref[:, 0, 0], "pair": ref[:, 1:, 0].mean(-1)}.items():
            fullref = np.broadcast_to(x, (len(scores), len(masks)))
            whole["stock_" + k] = fullref
            for arm in ("first", "last", "equal"):
                whole["gain_" + arm + "_" + k] = whole[arm + "_yes"] - fullref
    return dict(
        hidden=reported, tests=tests, full=intervals.stats(whole, full, seed + 1)
    )


def summarize(m, stage, check, stock):
    data, anchor, checks = collect(m, "fork", stage)
    reference, extra = source.reference(m, anchor) if stock else ({}, {})
    metrics = {
        task: panel(*data[task], 206700 + 20 * i, reference.get(task))
        for i, task in enumerate(d.parent.ROWS)
    }
    result = dict(
        reader=m,
        stage=stage,
        seeds=list(d.SEEDS[:1] if stage == "pilot" else d.SEEDS),
        protocol=d.PLAN,
        source=sha256_file(__file__),
        checker=sha256_file(audit.__file__),
        bootstrap=sha256_file(intervals.__file__),
        checks=checks,
        reference=extra,
        advance=sum(z["tests"]["continue"] for z in metrics.values()) >= 2,
        panels=metrics,
    )
    filename = m + "_" + stage + ("_stock" if stock else "") + ".json"
    path = d.OUT / filename
    if not check and not path.exists():
        save_json(path, result)
    assert load_json(path) == result
    print(filename, result["advance"], {k: z["tests"] for k, z in metrics.items()})


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=d.p.READERS)
    cli.add_argument("stage", choices=("pilot", "all"))
    cli.add_argument("--stock", action="store_true")
    cli.add_argument("--check", action="store_true")
    summarize(**vars(cli.parse_args()))
