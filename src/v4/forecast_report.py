"""Rebuild training, check paired scores and compare the frozen forecasts."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import (
    forecast_plan as d,
    forecast_fit as new,
    chooser_student as base,
    forecast_metrics as analysis,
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
            arm = name
            if arm == "AB" and m in d.fc.PREVIOUS:
                folder, result, cfg = base.station(m, r, "single", "Shared", seed)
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
                keys = [y["enrollment"], y["cohort"]]
                assert cohorts.setdefault(t, keys) == keys
            file = folder / "scores.npz"
            assert sha256_file(file) == audit["score"]
            proofs[folder.name] = sha256_file(result)
            with np.load(file, allow_pickle=False) as f:
                assert digest(f) == audit["arrays"]
                for field, v in f.items():
                    tag, k = field.split("__")
                    panels[tag][name][k].append(v)
        assert len(seen) == len(
            {q["contract"] for q in spec["schedule"][str(seed)].values()}
        )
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
    return data, dict(
        receipts=proofs,
        init=initials,
        assigned=sha256_file(d.receipt(m, r)),
        test=spec["test"],
        cohorts=cohorts,
    )


def inputs(pack, judges):
    # Keep the matrix definitions independent of the training code.
    out = {}
    for t in TASKS:
        byjudge = []
        full = []
        for m in judges:
            byreader = []
            levels = []
            for r in d.fc.READERS:
                grabs = pack[m, r][t]
                subset = np.stack(
                    [
                        np.stack(
                            [
                                np.stack(
                                    [grabs[a][outcome + "_" + str(i)] for i in (0, 1)],
                                    -1,
                                )
                                for outcome in analysis.ENDPOINTS
                            ],
                            -2,
                        )
                        for a in analysis.ARMS
                    ],
                    -3,
                )
                byreader.append(subset)
                levels.append(
                    np.stack(
                        [
                            np.stack([grabs[a]["full" + str(i)] for i in (0, 1)], -1)
                            for a in analysis.ARMS
                        ],
                        -2,
                    )
                )
            byjudge.append(np.stack(byreader, 2))
            full.append(np.stack(levels, 2))
        z = np.stack(byjudge, 2).swapaxes(0, 1)
        w = np.stack(full, 2).swapaxes(0, 1)
        assert (len(w), len(z)) == TASKS[t]
        out[t] = (z, w)
    return out


def analyze(kind, n, verify=False):
    assert tuple(TASKS) == analysis.TASKS == d.fc.TASKS
    assert d.fc.READERS == analysis.READERS and d.fc.MEASURES == analysis.ENDPOINTS
    assert analysis.BASES == d.fc.POLICIES
    primary = kind == "new"
    judges = d.fc.TEST if primary else d.fc.PREVIOUS
    proof = {}
    models = {}
    init = {}
    tests = {}
    for m in judges:
        for r in d.fc.READERS:
            z, rec = collected(m, r, n)
            for k in ("init", "test"):
                assert init.setdefault((r, k), rec[k]) == rec[k]
            assert tests.setdefault("cohort", rec["cohorts"]) == rec["cohorts"]
            models[m, r] = z
            proof[m + "/" + r] = rec
    data = inputs(models, judges)
    frozen = d.locked()
    result = analysis.study(data, frozen, judges, n, primary)
    assert result["n"] == 8029
    doc = dict(
        kind=kind,
        study=d.PLAN,
        inputs=proof,
        script=sha256_file(__file__),
        analysis=sha256_file(analysis.__file__),
        forecast=sha256_file(d.fc.RECEIPT),
        result=result,
    )
    path = d.DIR / "reports" / f"{kind}_{n}.json"
    if not verify and not path.exists():
        save_json(path, doc)
    assert load_json(path) == doc
    print(kind, n, result["success"])
    for k, v in result["tests"].items():
        print(
            k,
            v["criteria"],
            {
                p: round(x["mae"]["mean"], 2)
                for p, x in v["results"]["combined"].items()
            },
        )
    for k, cell in result["panels"].items():
        u = cell["value"]
        print(
            k,
            *[
                round(v, 2)
                for v in (
                    u["expected"]["scaled"],
                    u["H"]["mean"],
                    u["residual"]["mean"],
                )
            ],
        )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("kind", choices=["new", "original"])
    p.add_argument("n", type=int, choices=[1, 3])
    p.add_argument("--verify", action="store_true")
    analyze(**vars(p.parse_args()))
