"""Compare a sealed pair of checkpoints on tests edited using the earlier release.

All rows and assignment vectors stay local. Arithmetic over the mean uses a
common integer denominator before taking differences and ordering controls.
"""

import argparse
from math import lcm

import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import refresh_lock as lock, refresh_score as gpu, refresh_data as source
from . import report_swap as raw

refresh = lock.refresh
TASKS = source.TASKS
ORIENTATION = np.array([1, -1], np.int8)
CHECKPOINTS = dict(future=source.PRIMARY, qwen=("qwen3", "q314"), olmo=("o37", "o332"))
RULES = ("released", *refresh.CODES)
N = refresh.N
OUT = source.ROOTOUT
HERE = OUT / "scores"


def diagonal(c):
    assert c.ndim == 5 and c.shape[1:4] == (5, 5, 2)
    a = np.arange(5)
    return c[:, a, a]


def independent(x, data, credits, pick):
    # Start from slot identifiers on the released rows. A repeated endpoint
    # must have identical scores wherever displayed. Test both orientations.
    signs = diagonal(credits)
    original = signs.sum((0, 1))
    found = np.zeros_like(original)
    for i, (good, bad, side, legal) in enumerate(x.rows):
        v = sorted(legal)[pick[i]]
        for j, d in enumerate(v):
            match = [k for k, e in enumerate(bad) if e == d]
            assert len(match) > 0
            block = credits[i, j, match]
            assert np.array_equal(block.min(0), block.max(0))
            found += block[-1]
            assert data["y"][i, good[j]] and not data["y"][i, d]
    return found, original


def packed(data, x, credits, selections):
    assert credits.shape == (x.n, 5, 5, 2, 2)
    active = {"released": x.original, **selections}
    counts = refresh.measure(data, credits, np.stack(list(active.values())))
    for i, (code, u) in enumerate(active.items()):
        new, old = independent(x, data, credits, u)
        assert np.array_equal(counts[i], new)
        assert np.array_equal(counts[0], old)
    assert np.all((counts >= 0) & (counts <= 10 * x.n))
    return {k: a.tolist() for k, a in zip(active, counts, strict=True)}


def diagnostics(earlier, credits):
    new = diagonal(credits)[..., 0]
    past = 1 + earlier * ORIENTATION
    diff = past != new
    return dict(
        n=int(new.size),
        signs=int(diff.sum()),
        strict=int((abs(new - past) == 2).sum()),
        prior=past.sum((0, 1)).tolist(),
        fresh=new.sum((0, 1)).tolist(),
        old_ties=int((past == 1).sum()),
        fresh_ties=int((new == 1).sum()),
    )


def prior_profile(x, earlier, pick):
    units = (1 + earlier * ORIENTATION).sum(2)
    chosen = x.changed[x.starts + pick]
    n = np.bincount(units.ravel(), minlength=5)
    counts = np.bincount(units[chosen], minlength=5)
    assert int(counts.sum()) == int(chosen.sum())
    return dict(total=n.tolist(), changed=counts.tolist())


def panel(task):
    bound = source.authority("zs")
    doc = load_json(source.design_root())
    x, card, active = lock.design(task, True)
    proof, sham = lock.controls(task)
    item = doc["policies"][task]
    assert proof == item["batches"] and sha256_file(lock.path(task)) == item["active"]
    earlier, original = lock.based_on_release(task)
    data = lock.getdata(task)
    columns = []
    trials = {"prior": original}
    for who in source.PRIMARY:
        v, ok, sig = gpu.check(who, task)
        assert ok.all() and np.isfinite(v).all()
        columns.append(1 + np.sign(v).astype(np.int8) * ORIENTATION)
        trials[who] = sig
    grid = np.stack(columns, axis=4)
    assert grid.shape == (x.n, 5, 5, 2, 2)
    ordinary = packed(data, x, grid, active)
    controls = {}
    for rule in lock.RULES:
        tot = refresh.measure(data, grid, sham[rule])
        assert tot.shape == (N, 2, 2)
        for n in (0, N // 2, N - 1):
            independent_count, _ = independent(x, data, grid, sham[rule][n])
            assert np.array_equal(independent_count, tot[n])
        edits = x.edits[x.starts + sham[rule]].sum(1)
        assert np.all(edits == card["objectives"][rule]["budget"])
        controls[rule] = tot.tolist()
    return dict(
        plan=source.PROTOCOL,
        lock=bound,
        trials=trials,
        data=task,
        n=x.n,
        checkpoints=list(source.PRIMARY),
        policy={k: prior_profile(x, earlier, u) for k, u in active.items()},
        replay=diagnostics(earlier, grid),
        counts=ordinary,
        controls=controls,
        implementation=sha256_file(__file__),
    )


def historical(task):
    # Only read the prespecified development judges. Their previous aggregate
    # comparisons have already been seen. The prospective pair is separate.
    data = lock.getdata(task)
    x = refresh.Trial(task, data)
    evidence = {}
    for k in raw.d.PRIMARY:
        v, ok, key = raw.s.check(k, task)
        assert ok.all()
        evidence[k] = (1 + np.sign(v).astype(np.int8) * ORIENTATION, key)
    out = {}
    for tag, (before, after) in CHECKPOINTS.items():
        if tag == "future":
            continue
        path = source.RAW / "past" / (tag + "_" + task + ".npz")
        grid = np.stack([evidence[k][0] for k in (before, after)], axis=4)
        earlier = (diagonal(grid)[..., 0] - 1) * ORIENTATION
        values = x.values(earlier)
        info = HERE / ("selection_" + tag + "_" + task + ".json")
        if not info.exists():
            fits = {}
            selections = {}
            for k in lock.RULES:
                chosen, stamp = x.solve(values[k])
                selections[k] = chosen
                fits[k] = dict(**stamp, choice=hx(chosen.tolist()))
            if path.exists():
                archived = lock.obtain(path)
                assert all(
                    np.array_equal(u, archived[k]) for k, u in selections.items()
                )
            else:
                lock.archive(path, selections)
            save_json(
                info,
                dict(
                    checksum=sha256_file(path), choices=fits, inputs=lock.provenance()
                ),
            )
        record = load_json(info)
        assert (
            record["checksum"] == sha256_file(path)
            and record["inputs"] == lock.provenance()
        )
        selections = lock.obtain(path)
        assert set(selections) == set(lock.RULES)
        for k, p in selections.items():
            saved = record["choices"][k]
            check = x.assess(p, values[k], rebuild=True)
            assert all(saved[m] == v for m, v in check.items())
            assert saved["choice"] == hx(p.tolist())
            assert (
                x.bound(values[k], np.array(saved["weights"]))
                == saved["bound"]
                >= saved["value"]
                >= 0
            )
        out[tag] = dict(
            n=x.n,
            plan=source.PROTOCOL,
            selection=sha256_file(info),
            checkpoints=[before, after],
            data=task,
            trials={k: y for k, (_, y) in evidence.items()},
            counts=packed(data, x, grid, selections),
        )
    return dict(implementation=sha256_file(__file__), retrospective=out)


def report_row(counts, den):
    assert den > 0 and all(len(x) == 2 for x in counts.values())
    before = counts["released"]
    row = {}
    for name, v in counts.items():
        assert all(0 <= a <= den for a in v)
        gap = int(v[1] - v[0])
        change = [int(i - j) for i, j in zip(v, before, strict=True)]
        row[name] = dict(
            totals=[int(i) for i in v],
            points=gap,
            accuracy=[100 * int(i) / den for i in v],
            growth=100 * gap / den,
            relative_to_release=[100 * i / den for i in change],
        )
    effects = {}
    for suffix in ("", "_bit"):
        miss = "miss" + suffix
        win = "win" + suffix
        if miss in row:
            a = row[miss]["points"]
            b = row[win]["points"]
            effects["primary" if not suffix else "one_bit"] = dict(
                points=b - a,
                contrast=100 * (b - a) / den,
                absolute=100 * abs(b - a) / den,
                reversal=bool(a * b < 0),
            )
    return dict(den=int(den), policies=row, effects=effects)


def reference(r, s, den):
    y = sorted(int(k) for k in s)
    assert len(y) == 199 and den > 0
    n = sum(v >= r for v in y)
    return dict(
        at_least=n,
        upper_tail=(n + 1) / 200,
        clears=bool(r > y[189]),
        movement=100 * int(r) / den,
        distribution={
            k: 100 * y[i] / den
            for k, i in zip(
                ("low", "median", "p95", "high"), (0, 99, 189, 198), strict=True
            )
        },
    )


def assess(rows, direction="both"):
    assert set(rows) == set(TASKS)
    names = rows[TASKS[0]]["counts"]
    assert all(set(v["counts"]) == set(names) for v in rows.values())
    controlled = all("controls" in v for v in rows.values())
    assert controlled or not any("controls" in v for v in rows.values())
    both = direction == "both"
    side = {"left": 0, "right": 1, "both": None}[direction]

    def select(x):
        a = np.asarray(x)
        assert a.dtype.kind in "iu" and a.shape[-2:] == (2, 2)
        return a.sum(-2) if both else a[..., side, :]

    by_task = {
        t: {k: select(m) for k, m in b["counts"].items()} for t, b in rows.items()
    }
    denom = {t: r["n"] * (20 if both else 10) for t, r in rows.items()}
    common = lcm(*denom.values())
    weights = {t: common // n for t, n in denom.items()}
    assert all(denom[t] * weights[t] == common for t in TASKS)
    macro = {k: sum(v[k] * weights[t] for t, v in by_task.items()) for k in names}
    panels = {t: report_row(r, denom[t]) for t, r in by_task.items()}
    den = common * len(rows)
    base = report_row(macro, den)
    for name in names:
        gap = base["policies"][name]["growth"]
        assert (
            abs(
                gap
                - sum(v["policies"][name]["growth"] for v in panels.values())
                / len(rows)
            )
            < 1e-10
        )
    if not controlled:
        return dict(tasks=panels, mean=base)
    placebo = []
    for t in TASKS:
        sham = rows[t]["controls"]
        change = select(sham["win"]) - select(sham["miss"])
        assert change.shape == (N, 2)
        placebo.append((change[:, 1] - change[:, 0]) * weights[t])
    grid = np.stack(placebo)
    largest = abs(grid).max(0)
    for t, rep in panels.items():
        observed = rep["effects"]["primary"]
        r = reference(abs(observed["points"]) * weights[t], largest, common)
        rep["adjusted"] = r
        rep["claim"] = bool(observed["reversal"] and r["clears"])
    obs = base["effects"]["primary"]
    comparison = reference(obs["points"], grid.sum(0), den)
    base["comparison"] = comparison
    base["success"] = obs["points"] > 0 and comparison["clears"]
    base["claim"] = base["success"] and obs["reversal"]
    return dict(tasks=panels, mean=base)


def combine(kind):
    allrows = {}
    seals = {}
    future = kind == "future"
    for t in TASKS:
        f = HERE / (("prospective_" if future else "retrospective_") + t + ".json")
        z = load_json(f)
        assert z["implementation"] == sha256_file(__file__)
        if future:
            assert z["lock"] == source.authority("zd")
            assert z["trials"] == {
                w: sha256_file(gpu.destination(w, t)) for w in source.PHASES
            }
            r = z
        else:
            r = z["retrospective"][kind]
        assert r["checkpoints"] == list(CHECKPOINTS[kind])
        assert r["data"] == t and r["plan"] == source.PROTOCOL
        seals[t] = sha256_file(f)
        allrows[t] = r
    analyses = {k: assess(allrows, k) for k in ("both", "left", "right")}
    return dict(
        checkpoints=list(CHECKPOINTS[kind]),
        prospective=future,
        design=source.PROTOCOL,
        software=sha256_file(__file__),
        evidence=seals,
        studies=analyses,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prospective", "retrospective", "report"])
    p.add_argument("key")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.stage == "report":
        r = combine(args.key)
        print(args.key, r["studies"]["both"]["mean"]["effects"])
        f = HERE / (args.key + ".json")
    else:
        assert args.key in TASKS
        if args.stage == "prospective":
            r = panel(args.key)
        else:
            r = historical(args.key)
        f = HERE / (args.stage + "_" + args.key + ".json")
    if args.check or f.is_file():
        assert load_json(f) == r
    else:
        print(save_json(f, r))
    print("checked", f.name, sha256_file(f))


if __name__ == "__main__":
    main()
