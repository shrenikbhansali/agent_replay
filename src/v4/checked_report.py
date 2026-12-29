"""Frozen readout of cross-family transfers on the original orders and cases."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    checked_sources as src,
    checked_data as d,
    checked_grade as g,
    explain_report as boot,
)
from .order_inputs import digest

TALLIES = ("aligned", "mirror", "all_steps", "opposite_steps")


def collect(m, stage):
    seeds = src.SEEDS if stage == "all" else src.SEEDS[:1]
    assert stage in ("pilot", "all")
    docs = {}
    anchor = {}
    flags = {}
    scores = defaultdict(list)
    for s in seeds:
        start = set()
        final = {}
        for a in src.ARMS:
            root, cfg = g.student.station(m, a, s)
            receipt = root / "complete.json"
            path = g.CHECKS / (root.name + ".json")
            ref = load_json(path)
            assert ref["program"] == sha256_file(g.__file__) and ref["fields"] == list(
                g.NAMES
            )
            assert (
                ref["source"] == sha256_file(receipt)
                and cfg == load_json(receipt)["config"]
            )
            assert ref["bank"] == cfg["bank"]
            assert ref["plan"] == src.verify() and (
                ref["reader"],
                ref["teacher"],
                ref["arm"],
                ref["seed"],
            ) == (cfg["reader"], m, a, s)
            assert ref["response_digest"] == sha256_file(
                root / (ref["attempt"] + ".json.gz")
            )
            assert ref["measured"] == sha256_file(root / "scores.npz")
            with np.load(root / "scores.npz", allow_pickle=False) as f:
                val = dict(f)
            assert digest(val) == ref["digest"]
            start.add(ref["initial"])
            final[a] = ref["final"]
            docs[root.name] = sha256_file(path)
            for t in d.DOMAINS:
                p = ref["panels"][t]
                assert anchor.setdefault(t, p["ids"]) == p["ids"]
                assert np.array_equal(flags.setdefault(t, val[t + "_f"]), val[t + "_f"])
                assert (
                    p["totals"] == val[t].sum(0).tolist()
                    and p["flags"] == flags[t].sum(0).tolist()
                )
                scores[t].append(val[t])
        assert (
            len(start) == 1
            and final["F"] != final["L"]
            and not start.intersection(final.values())
        )
    return {
        t: (np.stack(z).reshape(len(seeds), 3, *z[0].shape), flags[t])
        for t, z in scores.items()
    }, docs


def measures(x, flags):
    # fit, arm, problem, original display order, outcome
    assert x.ndim == 5 and x.shape[1] == 3 and x.shape[3:] == (2, len(g.NAMES))
    keep = flags[:, 2]
    first = flags[keep, 0]
    assert np.array_equal(first, ~flags[keep, 1])
    z = x.astype(float)
    sub = z[:, :, keep]
    aligned = np.where(first[None, None, :, None, None], sub, sub[:, :, :, ::-1])
    y = {}
    full = {}
    for i, arm in enumerate(src.ARMS):
        for j, name in enumerate(g.NAMES):
            key = arm + "_" + name
            if name in ("correct", "parsed", "cap"):
                full[key] = z[:, i, :, :, j].mean(-1)
            grades = aligned[:, i, :, :, j]
            y[key] = grades.mean(-1)
            if name in ("correct", "error", "exact_path", "wrong_path"):
                y[key + "_gap"] = grades[..., 0] - grades[..., 1]
                y[key + "_first"] = grades[..., 0]
                y[key + "_last"] = grades[..., 1]
    for k, field, sign in [
        ("C", "correct", 1),
        ("E", "error", -1),
        ("P", "exact_path", 1),
        ("W", "wrong_path", -1),
    ]:
        y[k] = sign * (y["F_" + field + "_gap"] - y["L_" + field + "_gap"]) / 2

    def joint(reverse, exact):
        i = int(reverse)
        a, b = (2, 3) if exact else (0, 1)
        return (
            aligned[:, 0, :, i, a]
            * aligned[:, 1, :, 1 - i, a]
            * aligned[:, 1, :, i, b]
            * aligned[:, 0, :, 1 - i, b]
        )

    y["aligned"] = joint(False, False)
    y["mirror"] = joint(True, False)
    y["all_steps"] = joint(False, True)
    y["opposite_steps"] = joint(True, True)
    assert (y["all_steps"] <= y["aligned"]).all() and (
        y["opposite_steps"] <= y["mirror"]
    ).all()
    y["net"] = y["aligned"] - y["mirror"]
    y["net_paths"] = y["all_steps"] - y["opposite_steps"]
    assert (y["C"][y["aligned"] == 1] == 1).all() and (
        y["E"][y["mirror"] == 1] == -1
    ).all()
    return y, full


def summary(x, flags, seed):
    y, full = measures(x, flags)
    main = boot.stats(y, seed, 6, 10000)
    full = boot.stats(full, seed + 1, 6, 10000)
    tally = {
        k: dict(
            per=y[k].sum(1).astype(int).tolist(),
            any=int(y[k].any(0).sum()),
            every=int(y[k].all(0).sum()),
        )
        for k in TALLIES
    }
    vals = main["values"]
    pass_screen = (
        min(vals[k]["mean"] for k in ("C", "E")) > 0
        and max(vals[k]["mean"] for k in ("C", "E")) > 3
    )
    pass_main = (
        min(vals[k]["joint"][0] for k in ("C", "E")) > 0 and min(vals["C"]["fits"]) > 0
    )
    return dict(
        main=main, full=full, tallies=tally, screen=pass_screen, criterion=pass_main
    )


def measure(m, stage, verify):
    data, docs = collect(m, stage)
    panels = {}
    for j, t in enumerate(d.DOMAINS):
        x, flags = data[t]
        modes = ("choose",) if t in d.PRIMARY else ("work", "direct")
        assert x.shape[3] == len(modes)
        for i, mode in enumerate(modes):
            key = t if t in d.PRIMARY else t + "_" + mode
            panels[key] = summary(x[:, :, :, i], flags, 247000 + j * 10 + 2 * i)
            print(
                key,
                panels[key]["criterion"],
                [
                    (k, round(panels[key]["main"]["values"][k]["mean"], 3))
                    for k in ("C", "E")
                ],
                flush=True,
            )
    advance = sum(panels[t]["screen"] for t in d.PRIMARY) >= 2
    success = stage == "all" and sum(panels[t]["criterion"] for t in d.PRIMARY) >= 2
    doc = dict(
        plan=src.verify(),
        program=sha256_file(__file__),
        estimator=sha256_file(boot.__file__),
        teacher=m,
        reader=g.student.bank.other(m),
        stage=stage,
        checks=docs,
        advance=advance,
        success=success,
        panels=panels,
    )
    out = src.OUT / (m + "_" + stage + ".json")
    if not verify and not out.exists():
        save_json(out, doc)
    assert load_json(out) == doc
    print(out.name, advance, success)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=src.MODELS)
    cli.add_argument("stage", choices=("pilot", "all"))
    cli.add_argument("--verify", action="store_true")
    measure(**vars(cli.parse_args()))
