"""Check each archived fit, pair all controls, and keep the chosen denominators."""

from argparse import ArgumentParser
import numpy as np
from tiebench import hx, sha256_file, load_json
from . import (
    line_data as d,
    line_run as run,
    line_check as grade,
    line_metrics as score,
)
from .order_inputs import digest


def read(m, seeds):
    refs = {}
    equality = {}
    panels = {t: [] for t in d.TASKS}
    names = {}
    for seed in seeds:
        early = set()
        late = set()
        for a in d.ARMS:
            loc, config = run.station(m, a, seed)
            path = d.OUT / "checks" / (loc.name + ".json")
            q = load_json(path)
            assert (m, seed, a) == (q["reader"], q["seed"], q["arm"])
            assert q["protocol"] == d.PLAN and q["program"] == sha256_file(
                grade.__file__
            )
            assert sha256_file(loc / "complete.json") == q["output"]
            assert load_json(loc / "complete.json")["config"] == config
            assert sha256_file(loc / "scores.npz") == q["measurement"]
            refs[loc.name] = sha256_file(path)
            equality[loc.name] = q["same"]
            early.add(q["early"])
            late.add(q["late"])
            with np.load(loc / "scores.npz", allow_pickle=False) as z:
                assert digest(dict(z)) == q["digest"]
                for t in d.TASKS:
                    r = q["panels"][t]
                    assert r["cases"] == names.setdefault(t, r["cases"])
                    assert r["totals"] == z[t].sum(0).tolist()
                    assert r["flags"] == z[t + "_flags"].sum(0).tolist()
                    panels[t].append((z[t], z[t + "_flags"], z[t + "_raw"]))
        assert len(early) == 1 and len(late) == 3
    out = {}
    for t in d.TASKS:
        x, f, z = zip(*panels[t])
        assert all(np.array_equal(f[0], q) for q in f)
        out[t] = (
            np.stack(x).reshape(len(seeds), 3, *x[0].shape),
            f[0],
            np.stack(z).reshape(len(seeds), 3, *z[0].shape),
        )
    return out, refs, equality


def decision(result, primary):
    def pos(table, k):
        z = result[table]["values"][k]
        return bool(z["joint"][0] > 0 and min(z["fits"]) > 0)

    out = {}
    for arm in score.POLICIES:
        out[arm] = all(pos(q, arm + "_diff") for q in ("all", "isolated"))
    for k in ("line", "raw"):
        out["upgrade_" + k] = bool(
            primary["stats"]["values"][k]["joint"][0] > 0
            and pos("replacement", k + "_R")
        )
    for k in ("old", "new"):
        out[k + "_conflict"] = bool(
            pos(k, "C") and result[k]["values"]["W"]["joint"][0] > 0
        )
    return out


def report(m, n, check=False):
    seeds = d.SEEDS[:n]
    data, refs, same = read(m, seeds)
    baseline = load_json(d.OUT / "solvers.json")
    tables = {}
    for i, t in enumerate(d.TASKS):
        a, f, z = data[t]
        grade1 = baseline["panels"][t]
        for j, solver in enumerate(d.SOLVERS):
            count = grade1["composition"][solver]
            assert [f[:, k, j].sum() for k in (0, 1)] == [
                count["initial_success"],
                count["after_success"],
            ]
        values = score.values(a, f, z)
        current = {}
        for j, (group, arr) in enumerate(values.items()):
            # Split the matrix to cap memory; reset seed to pair every contrast.
            pairs = list(arr.items())
            summary = {}
            for start in range(0, len(pairs), 18):
                rec = d.explain_report.stats(
                    dict(pairs[start : start + 18]), 192510 + i * 20 + j, 6, 10000
                )
                summary.update(rec["values"])
            current[group] = dict(rec, values=summary)
        flag = decision(current, grade1)
        tables[t] = dict(results=current, passed=flag)
        print(m, t, flag, round(current["replacement"]["values"]["line_R"]["mean"], 2))
    rec = dict(
        protocol=d.PLAN,
        reader=m,
        seeds=list(seeds),
        references=refs,
        program=sha256_file(__file__),
        analysis=sha256_file(score.__file__),
        sampling=sha256_file(d.explain_report.__file__),
        panels=tables,
        initial_replay=same,
    )
    d.save(d.OUT / f"{m}_{n}.json", rec, check)
    print(m, n, hx(rec))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=d.p.READERS)
    cli.add_argument("n", type=int, choices=(1, 3))
    cli.add_argument("--check", action="store_true")
    report(**vars(cli.parse_args()))
