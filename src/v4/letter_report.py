"""Paired analysis of the sole upstream A/B label change."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import (
    judge_letters as d,
    letter_student as new,
    chooser_student as base,
    letter_effects as analysis,
)
from .order_inputs import digest

TASKS = {"gsm": (1319, 247), "svamp": (1000, 181), "tab": (5710, 496)}


def collected(m, r, n):
    assert 1 <= n <= 3 and n != 2 and d.ARMS == analysis.ARMS
    spec = load_json(d.receipt(m, r))
    assert spec["source"] == d.source(m, r)
    proofs = {}
    initials = {}
    panels = {t: {k: defaultdict(list) for k in d.ARMS} for t in TASKS}
    cohorts = {}
    for seed in d.p.SEEDS[:n]:
        seen = set()
        for name in d.ARMS:
            arm = spec["copy"][name]
            if arm == "AB":
                folder, result, cfg = base.station(m, r, "paired", "Shared", seed)
            else:
                folder, result, cfg = new.station(m, r, arm, seed)
            assert spec["schedule"][str(seed)][name] == cfg["training"]
            job = load_json(folder / "complete.json")
            audit = load_json(result)
            assert audit["key"] == folder.name
            assert audit["record"] == sha256_file(folder / "complete.json")
            assert audit["plan"] == cfg["plan"]
            assert (
                job["config"] == cfg and job["job"] == audit["job"] != audit["checked"]
            )
            assert audit["grading"] == [
                sha256_file(z.__file__)
                for z in (new.trace_check, new.trace_check.grader)
            ]
            assert job["train"]["contract"] == cfg["training"]
            for k in ("initial", "final"):
                assert audit[k] == job["train"][k]
            assert audit["initial"] != audit["final"]
            assert initials.setdefault(str(seed), audit["initial"]) == audit["initial"]
            seen.add(cfg["training"]["contract"])
            for t, y in audit["summary"].items():
                keys = (y["enrollment"], y["cohort"])
                assert cohorts.setdefault(t, keys) == keys
            file = folder / "scores.npz"
            assert sha256_file(file) == audit["score"]
            proofs[folder.name] = sha256_file(result)
            with np.load(file, allow_pickle=False) as f:
                assert digest(f) == audit["arrays"]
                for field, v in f.items():
                    tag, k = field.split("__")
                    panels[tag][name][k].append(v)
        assert len(seen) == len(set(spec["copy"].values()))
    data = {}
    for t, arms in panels.items():
        x = {a: {k: np.stack(v) for k, v in p.items()} for a, p in arms.items()}
        size, subset = TASKS[t]
        for g in x.values():
            assert g["hidden"].shape == (n, size)
            assert g["hidden"].sum() == n * subset
            keep = g["hidden"][0].astype(bool)
            for k in ("solver_a", "solver_b", "hidden", "conflict"):
                assert (g[k] == x["AB"][k][0]).all()
            for order in (0, 1):
                good = g["solver_a"][0, keep] == (1 - order)
                expected = np.where(good, g["full0"][:, keep], g["full1"][:, keep])
                assert np.array_equal(g["value_" + str(order)], expected)
                assert (g["true_steps_" + str(order)] <= expected).all()
                assert (
                    g["false_steps_" + str(order)] <= g["wrong_" + str(order)]
                ).all()
        data[t] = x
    signs = [spec["assignment"][k] for k in ("d", "e")]
    return data, dict(
        receipts=proofs,
        init=initials,
        assigned=sha256_file(d.receipt(m, r)),
        signs=signs,
    )


def summarize(m, r, n, verify=False):
    data, inputs = collected(m, r, n)
    result = {
        t: analysis.compute(data[t], inputs["signs"], seed=189841 + 10 * j)
        for j, t in enumerate(TASKS)
    }
    counts = {
        k: {
            q: sum(result[t]["decision"][k][q] for t in TASKS)
            for q in ("advance", "supported")
        }
        for k in ("total", "matched")
    }
    doc = dict(
        judge=m,
        writer=r,
        n=n,
        plan=d.PLAN,
        chain=inputs,
        program=sha256_file(__file__),
        estimator=sha256_file(analysis.__file__),
        panels=result,
        checks=counts,
        advance=any(v["advance"] >= 2 for v in counts.values()),
    )
    file = d.DIR / "summary" / f"{m}_{r}_{n}.json"
    if not verify and not file.exists():
        save_json(file, doc)
    assert doc == load_json(file)
    print(
        m,
        r,
        n,
        counts,
        [
            (
                t,
                *[
                    round(z["contrast"]["correct_" + k]["mean"], 2)
                    for k in ("raw", "matched", "remainder")
                ],
            )
            for t, z in result.items()
        ],
    )


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=d.c.MAINS)
    cli.add_argument("r", choices=d.p.WRITERS)
    cli.add_argument("n", type=int, choices=[1, 3])
    cli.add_argument("--verify", action="store_true")
    summarize(**vars(cli.parse_args()))
