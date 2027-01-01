"""CPU-only verification and paired analysis of advice collection policies."""

import argparse
import os
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import (
    signed_advice as a,
    signed_data as data,
    signed_run as train,
    signed_apply as transfer,
    signed_adviser as adviser,
    suggestion_stats as stats,
    suggestion_data as d,
)


def resample(panels, family, draws=10000):
    """Within-stratum question draws paired over policies and seeds. Shared seed draws."""
    # scipy.stats.t.ppf(1 - .025 / family, n - 1) for the registered sizes.
    # The compute-node runtime has NumPy only.
    critical = {
        (5, 4): 4.314656048909503,
        (5, 6): 4.851008443248053,
        (10, 2): 2.685010846004532,
        (10, 4): 3.1109348158223287,
        (10, 6): 3.3642034324399916,
        (20, 4): 2.7585858990473007,
        (20, 6): 2.9438951534415985,
    }

    arrays = {k: 100 * np.asarray(x, float) for k, x in panels.items()}
    n = len(next(iter(arrays.values())))
    assert n >= 2 and all(
        x.ndim == 2 and len(x) == n and x.shape[1] > 0 and np.isfinite(x).all()
        for x in arrays.values()
    )
    rng = np.random.default_rng(270225)
    means = np.stack([x.mean(axis=1) for x in arrays.values()])
    each = means.mean(axis=0)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    joint = np.zeros(draws)
    questions = np.zeros(draws)
    for x in arrays.values():
        q = x.shape[1]
        for start in range(0, draws, 128):
            w = weights[start : start + 128]
            idx = rng.integers(q, size=(len(w), q))
            v = x.T[idx].mean(axis=1)
            joint[start : start + len(w)] += (v * w).sum(axis=1) / len(arrays)
            questions[start : start + len(w)] += v.mean(axis=1) / len(arrays)

    def interval(values, alpha=0.05):
        return np.quantile(values, [alpha / 2, 1 - alpha / 2]).tolist()

    half = critical[n, family] * each.std(ddof=1) / np.sqrt(n)
    return dict(
        pp=float(each.mean()),
        by_seed=each.tolist(),
        by_stratum={k: float(x.mean()) for k, x in arrays.items()},
        seed_sd=float(each.std(ddof=1)),
        seed95=interval(weights @ each),
        questions95=interval(questions),
        seed_t_adjusted=[each.mean() - half, each.mean() + half],
        both90=interval(joint, 0.1),
        both95=interval(joint),
        adjusted=interval(joint, 0.05 / family),
        draws=draws,
        family=family,
    )


def utility(outputs, item, decisions):
    _, uid, q, y, (s, x), (t, z) = item
    good = [bool(d.td.g.success(e, y)) for e in (x, z)]
    a0, b0 = d.display(uid)
    codes = [decisions[m][uid] for m in data.ADVISERS]
    solved = [good[c ^ a0 ^ b0] for c in codes]
    picked = [stats.score(outputs[f"u:{uid}:{c+1}"], y) for c in codes]
    left, right = [int(r["correct"]) for r in picked]
    out = dict(
        proposal0=good[0],
        proposal1=good[1],
        coverage=any(good),
        disagreement=codes[0] != codes[1],
        direct7=solved[0],
        direct32=solved[1],
        direct_upgrade=int(solved[1]) - int(solved[0]),
        upgrade=right - left,
        gain=right > left,
        loss=left > right,
        solver_gain=solved[1] > solved[0],
        solver_loss=solved[1] < solved[0],
    )
    for key, row in zip(
        ("advisor7", "advisor32", "no", "solo"),
        [
            *picked,
            stats.score(outputs[f"u:{uid}:0"], y),
            stats.score(outputs[f"u:{uid}:3"], y),
        ],
        strict=True,
    ):
        for k, v in row.items():
            out[key + "_" + k] = v
    return out


def fit_check(r, s, arm, seed, inputs):
    pool, ref, grid, book = inputs
    where = train.station(r, s, arm, seed)
    job = load_json(where / "complete.json")
    proof = a.assign(pool, s, arm, seed, grid)[1]
    assert proof == book["packs"][r][s][str(seed)][arm] == job["train"]["contract"]
    assert job["config"] == train.config(r, s, arm, seed, ref, proof)
    assert job["job"] != os.environ["SLURM_JOB_ID"]
    assert job["train"]["initial"] != job["train"]["final"]
    losses = job["train"]["losses"]
    assert len(losses) == proof["steps"] and np.isfinite(losses).all()
    folder = where / job["job"]
    for name, sig in job["adapter"].items():
        assert sha256_file(folder / name) == sig
    return folder, job


def read_values(path, job, ev, cap=96):
    assert sha256_file(path) == job["outputs"] and len(ev) == job["n"]
    out = {}
    for (uid, enc), row in zip(ev, d.td.cache.decode(path), strict=True):
        assert row["id"] == uid and row["n_in"] == len(enc)
        assert 1 <= row["n_out"] <= cap and (row["ended"] or row["n_out"] == cap)
        assert isinstance(row["raw"], str) and isinstance(row["ended"], bool)
        out[uid] = row
    assert len(out) == len(ev)
    return out


def collect(r, s, arm, seed, training, ev, meta):
    folder, job = fit_check(r, s, arm, seed, training)
    receipt = dict(
        fit=job["job"],
        train=hx(job),
        seconds=job["seconds"],
        gpu=job["gpu"],
        initial=job["train"]["initial"],
    )
    if meta is None:
        out = read_values(folder / "values.gz", job, ev)
    else:
        target = transfer.station(r, s, arm, seed)
        test = load_json(target / "complete.json")
        assert test["fit"] == hx(job) and test["bank"] == hx(meta)
        assert test["program"] == sha256_file(transfer.__file__)
        assert test["job"] != os.environ["SLURM_JOB_ID"]
        out = read_values(target / (test["job"] + ".gz"), test, ev)
        receipt.update(
            test=test["job"], inference=hx(test), test_seconds=test["seconds"]
        )
    return out, receipt


def training_inputs(reader, s):
    tr, old, ref = d.load(reader)
    book = load_json(a.FREEZE)
    assert book["protocol"] == sha256_file(a.PLAN) and book[
        "assignment"
    ] == sha256_file(a.__file__)
    pool = tr["sole"]
    if s == "common":
        pool = a.add_mentions(reader, pool)
    return (pool, ref, a.joint(s), book), old


def smoke(r):
    ev, meta = data.packed(r)
    conflicts, sample, bank = data.panels()
    assert [u for u, x in ev] == [u for u, x in data.evaluation(conflicts, sample)]
    receipts = []
    for s, arm in [("ms24", "keep"), ("common", "low")]:
        inputs, _ = training_inputs(r, s)
        out, rec = collect(r, s, arm, 270206, inputs, ev, meta)
        for task, items in conflicts.items():
            for item in items:
                assert np.isfinite(list(stats.conflict(out, item).values())).all()
        receipts.append(rec)
    assert receipts[0]["initial"] == receipts[1]["initial"]
    save_json(
        a.HOME / f"verified-{r}.json",
        dict(
            reader=r,
            bank=hx(bank),
            n=len(ev),
            receipt=receipts,
            program=sha256_file(__file__),
            job=os.environ["SLURM_JOB_ID"],
        ),
    )
    print("Structural checks passed", r, len(ev))


def grouped(by_task, join):
    if not join:
        return by_task
    return {
        name: np.concatenate(
            [v for k, v in by_task.items() if data.PANEL[k] == name], axis=1
        )
        for name in data.STRATA
    }


def means(rows, join):
    combined = {}
    for field in next(iter(rows.values())):
        panels = grouped({k: x[field] for k, x in rows.items()}, join)
        combined[field] = float(100 * np.mean([v.mean() for v in panels.values()]))
    return dict(
        macro=combined,
        by_task={
            k: {f: float(v.mean() * 100) for f, v in x.items()} for k, x in rows.items()
        },
    )


def contrasts(arms, coeff, join, field, family):
    n = min(len(next(iter(next(iter(arms[a0].values())).values()))) for a0 in coeff)
    by_task = {
        k: sum(w * arms[arm][k][field][:n] for arm, w in coeff.items())
        for k in arms[next(iter(coeff))]
    }
    est = resample(grouped(by_task, join), family)
    est.update(
        weights=coeff, by_task={t: float(v.mean() * 100) for t, v in by_task.items()}
    )
    return est


def analysis(hidden, whole, source, independent):
    planned = (
        dict(
            slope=dict(high=1, low=-1),
            excess=dict(max=1, mention=-1),
            negative=dict(min=1),
            low_fair=dict(low=1, fair=-1),
            high_fair=dict(high=1, fair=-1),
            fair_mention=dict(fair=1, mention=-1),
            fair_remove=dict(fair=1, remove=-1),
            max_remove=dict(max=1, remove=-1),
        )
        if source == "common"
        else dict(
            logged=dict(keep=1, redraw=-1),
            # Use a zero weight to limit this contrast to the matched-control seeds.
            logged_matched=dict(keep=1, redraw=-1, permute=0),
            residual=dict(keep=1, permute=-1),
            rate=dict(permute=1, redraw=-1),
            without=dict(keep=1, remove=-1),
            suppression=dict(redraw=1, remove=-1),
            absolute=dict(keep=1),
        )
    )
    changes = {}
    measures = (
        "bad_wrong",
        "good_wrong",
        "bad_correct",
        "good_correct",
        "no_correct",
        "bad_valid",
        "good_valid",
        "no_valid",
        "para",
        "full_trace",
        "random_accuracy",
    )
    for name, coefs in planned.items():
        comp = contrasts(
            hidden, coefs, independent, "primary", 6 if source == "common" else 4
        )
        n = len(comp["by_seed"])
        comp["components"] = {}
        for field in measures:
            delta = {
                k: sum(w * hidden[arm][k][field][:n] for arm, w in coefs.items())
                for k in hidden[next(iter(coefs))]
            }
            comp["components"][field] = float(
                100 * np.mean([v.mean() for v in grouped(delta, independent).values()])
            )
        changes[name] = comp
    if source != "common":
        np.testing.assert_allclose(
            changes["logged_matched"]["by_seed"],
            np.add(changes["residual"]["by_seed"], changes["rate"]["by_seed"]),
            atol=1e-10,
            rtol=0,
        )
    if independent and source != "common":
        changes["upgrade"] = contrasts(whole, planned["logged"], False, "upgrade", 4)
    return changes


def stack(rows):
    return {
        t: {key: np.stack([r[t][key] for r in rows]) for key in fields}
        for t, fields in rows[0].items()
    }


def report(r, s, mode):
    independent = mode == "transfer"
    training, old = training_inputs(r, s)
    if independent:
        conflicts, sample, bank = data.panels()
        ev, meta = data.packed(r)
        assert (
            hx([u for u, x in data.evaluation(conflicts, sample)]) == meta["population"]
        )
        votes = {m: adviser.decisions(m, sample, bank) for m in data.ADVISERS}

        def grade(out, row):
            return utility(out, row, votes)
    else:
        conflicts, sample, _ = d.cases()
        ev, meta = old, None
        grade = stats.utility
    jobs = {}
    hidden, whole = {}, {}
    absolute = {}
    for arm in a.ARMS[s]:
        stamps = []
        h, w = [], []
        for seed in a.seeds(s, arm)[: (20 if independent else 5)]:
            out, stamp = collect(r, s, arm, seed, training, ev, meta)
            stamps.append(stamp)
            h.append(
                {
                    k: stats.table(out, rows, stats.conflict)
                    for k, rows in conflicts.items()
                    if rows
                }
            )
            w.append({k: stats.table(out, rows, grade) for k, rows in sample.items()})
        jobs[arm] = stamps
        hidden[arm] = stack(h)
        whole[arm] = stack(w)
        absolute[arm] = dict(
            conflicts=means(hidden[arm], independent), broad=means(whole[arm], False)
        )
        print("graded", r, s, mode, arm, len(stamps), flush=True)
    for i in range(max(map(len, jobs.values()))):
        assert len({v[i]["initial"] for v in jobs.values() if i < len(v)}) == 1
    estimates = analysis(hidden, whole, s, independent)
    result = dict(
        source=s,
        reader=r,
        mode=mode,
        protocol=sha256_file(a.PLAN),
        bank=hx(meta) if independent else None,
        n={k: len(x) for k, x in conflicts.items()},
        sample={k: len(x) for k, x in sample.items()},
        minimum_met=bank["minimum_met"] if independent else None,
        analysis=sha256_file(__file__),
        job=os.environ["SLURM_JOB_ID"],
        jobs=jobs,
        estimates=estimates,
        absolute=absolute,
        modules={
            m.__name__: sha256_file(m.__file__)
            for m in (stats, adviser, data, d, d.path_check)
        },
    )
    save_json(a.HOME / f"{r}-{s}-{mode}.json", result)
    print({k: v["pp"] for k, v in estimates.items()})


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("reader", choices=d.READERS)
    cli.add_argument("source", choices=(*a.ARMS, "check"))
    cli.add_argument("mode", nargs="?", choices=("development", "transfer"))
    args = cli.parse_args()
    if args.source == "check":
        smoke(args.reader)
    else:
        assert args.mode
        report(args.reader, args.source, args.mode)
