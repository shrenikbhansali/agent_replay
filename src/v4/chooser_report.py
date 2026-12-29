"""Adjudication contrast with all models and no changes to case selection."""

from argparse import ArgumentParser
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import (
    chooser as c,
    chooser_plan as d,
    chooser_student as run,
    chooser_metrics as metrics,
)
from .order_inputs import digest


def collected(m, r, kind, n):
    assert n in (1, 3)
    panels = {}
    sources = {}
    common = {}
    anchors = {}
    signatures = {}
    sign = load_json(d.receipt(m, r))["sign"]
    for s in d.SEEDS[:n]:
        starts = set()
        ends = set()
        for arm in d.ARMS:
            p, stamp, cfg = run.station(m, r, kind, arm, s)
            record = load_json(stamp)
            assert record["record"] == sha256_file(p / "complete.json")
            job = load_json(p / "complete.json")
            assert record["job"] == job["job"] != record["checked"]
            assert job["config"] == cfg
            assert cfg["pos"] == sign
            assert record["plan"] == cfg["plan"]
            assert record["grading"] == [
                sha256_file(q.__file__)
                for q in (run.trace_check, run.trace_check.grader)
            ]
            assert record["initial"] == job["train"]["initial"]
            assert record["final"] == job["train"]["final"]
            starts.add(record["initial"])
            ends.add(record["final"])
            for task, detail in record["summary"].items():
                pair = detail["enrollment"], detail["cohort"]
                assert anchors.setdefault(task, pair) == pair
            file = p / "scores.npz"
            assert record["score"] == sha256_file(file)
            sources[p.name] = sha256_file(stamp)
            with np.load(file, allow_pickle=False) as stats:
                assert record["arrays"] == digest(stats)
                for tag, values in stats.items():
                    task, key = tag.split("__")
                    if key in ("solver_a", "solver_b", "conflict", "hidden"):
                        assert np.array_equal(common.setdefault(tag, values), values)
                    panels.setdefault(task, {}).setdefault(arm, {}).setdefault(
                        key, []
                    ).append(values)
        assert len(starts) == 1 and not starts.intersection(ends)
        signatures[str(s)] = dict(initial=starts.pop(), distinct=len(ends))
    data = {}
    for task, x in panels.items():
        data[task] = {
            arm: {k: np.stack(v) for k, v in panel.items()} for arm, panel in x.items()
        }
    return data, sources, sign, signatures


def table(m, r, kind, n, check=False):
    data, refs, sign, sig = collected(m, r, kind, n)
    assert set(data) == {"gsm", "svamp", "tab"}
    replies = {}
    for j, (t, expected, shown) in enumerate(
        [("gsm", 247, 1319), ("svamp", 181, 1000), ("tab", 496, 5710)]
    ):
        for x in data[t].values():
            assert int(x["hidden"][0].sum()) == expected and x["hidden"].shape == (
                n,
                shown,
            )
            ok = (
                x["solver_a"]
                .astype(bool)[x["hidden"].astype(bool)]
                .reshape(n, expected)
            )
            front = x["full0"][x["hidden"].astype(bool)].reshape(n, expected)
            back = x["full1"][x["hidden"].astype(bool)].reshape(n, expected)
            assert np.array_equal(x["value_0"], np.where(ok, front, back))
            assert np.array_equal(x["value_1"], np.where(ok, back, front))
        replies[t] = metrics.summarize(data[t], sign, 188512 + 10 * j)
    decisions = {
        k: sum(p["decision"][k] for p in replies.values())
        for k in replies["gsm"]["decision"]
    }
    doc = dict(
        judge=m,
        writer=r,
        study=kind,
        n=n,
        plan=c.LOCK,
        reports=refs,
        sign=sign,
        seeds=sig,
        program=sha256_file(__file__),
        metrics=sha256_file(metrics.__file__),
        panels=replies,
        counts=decisions,
        advance=bool(decisions["advance"] >= 2),
        success=bool(decisions["signal"] >= 2),
    )
    file = c.DIR / "results" / f"{m}_{r}_{kind}_{n}.json"
    if not check and not file.exists():
        save_json(file, doc)
    assert doc == load_json(file)
    print(
        file.stem,
        decisions,
        [
            round(x["effects"]["values"]["signed_accuracy"]["mean"], 2)
            for x in replies.values()
        ],
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=c.MAINS)
    p.add_argument("r", choices=d.WRITERS)
    p.add_argument("kind", choices=d.KINDS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--check", action="store_true")
    table(**vars(p.parse_args()))
