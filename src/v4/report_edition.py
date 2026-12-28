"""Verify both update tests, their complements and their conditional reference laws."""

import argparse

import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import edition_data as d, edition_verify as score, edition_lock as freeze
from . import report_refresh as r

bit = freeze.bit


def out(arm, key):
    return d.PUBLIC / arm / "evaluated" / (key + ".json")


def implementation():
    return [
        sha256_file(m)
        for m in (__file__, r.__file__, freeze.__file__, bit.__file__, score.__file__)
    ]


def measure(data, x, grid, active, controls):
    named = r.packed(data, x, grid, active)
    neutral = {}
    all_options = bit.local(x, grid)
    for name, p in controls.items():
        counts = r.refresh.measure(data, grid, p)
        assert counts.shape == (199, 2, 2)
        assert np.array_equal(counts, all_options[x.starts + p].sum(1))
        neutral[name] = counts.tolist()
    return dict(n=x.n, counts=named, controls=neutral)


def checkbit(data, x, early, grid, literal):
    active, perm = bit.opposing(x, literal)
    scores = measure(data, x, grid, active, perm)
    expected = bit.expectation(x, early, grid)
    v = scores["counts"]
    c = scores["controls"]
    constant = np.array(expected["alternate"]) + np.array(expected["original"])
    assert np.array_equal(np.array(v["win"]) + np.array(v["miss"]), constant)
    assert np.all(np.array(c["win"]) + np.array(c["miss"]) == constant)
    assert v["released"] == expected["original"]
    assert (
        int(np.diff((np.array(v["win"]) - np.array(v["miss"])).sum(0))[0])
        == expected["observed"]
    )
    return dict(**scores, expectation=expected)


def diagnostic(arm, t):
    current = d.authority(arm, "later")
    frozen = load_json(d.PUBLIC / arm / "locked.json")
    assert frozen["inputs"] == {k: sha256_file(d.manifest(k)) for k in d.PAIRS[arm]}
    proof = frozen["choices"][t]
    data = freeze.base.getdata(t)
    x, record, active, literal, sign = freeze.policy(arm, t, True)
    batches, controls = freeze.controls(arm, t, x)
    assert batches == proof["batches"] and proof["policy"] == sha256_file(
        freeze.file(arm, t)
    )
    evidence = dict(prior=record["prior"])
    scored = []
    for name in ("earlier", "later"):
        a, key = score.check(arm, name, t)
        evidence[name] = key
        assert np.isfinite(a).all()
        scored.append(1 + np.sign(a).astype(np.int8) * r.ORIENTATION)
    grid = np.stack(scored, axis=4)
    assert grid.shape == (x.n, 5, 5, 2, 2)
    earlier = r.diagnostics(sign, grid)
    full = measure(data, x, grid, active, controls)
    simple = checkbit(data, x, sign, grid, literal)
    assert full["counts"]["released"] == simple["counts"]["released"]
    prior = {}
    if arm == "boundary":
        previous, _, choices = freeze.base.design(t, True)
        assert np.array_equal(previous.target, x.target)
        old, seal = freeze.base.based_on_release(t)
        prior = dict(
            assignment=sha256_file(freeze.base.path(t)),
            source=seal,
            old_and_new_letters=changed(old, sign),
            counts=r.packed(data, x, grid, choices),
            n=x.n,
        )
    return dict(
        arm=arm,
        lock=current,
        checks=evidence,
        task=t,
        n=x.n,
        readout=earlier,
        primary=full,
        one_bit=simple,
        original_assignment=prior,
        implementation=implementation(),
    )


def changed(before, now):
    assert before.shape == now.shape
    return dict(
        n=int(now.size),
        signs=int((now != before).sum()),
        strict=int((abs(now - before) == 2).sum()),
    )


def four_effects(controls):
    return {k: r.assess(controls, k) for k in ("both", "left", "right")}


def literal_expectation(rows):
    all_tasks = {}
    for t, x in rows.items():
        f = x["expectation"]
        den = 20 * x["n"]

        def gap(label):
            return float(np.diff(np.array(f[label]).sum(0))[0] * 100 / den)

        win, miss = gap("win"), gap("miss")
        all_tasks[t] = dict(
            win=win,
            miss=miss,
            average=win - miss,
            observed=f["observed"] * 100 / den,
            permutation_mean=f["permutation_mean"] * 100 / den,
            centered=f["covariance"] * 100 / den,
        )
        assert abs(f["observed"] - f["permutation_mean"] - f["covariance"]) < 1e-8
    aggregate = {
        k: sum(a[k] for a in all_tasks.values()) / len(all_tasks)
        for k in next(iter(all_tasks.values()))
    }
    return dict(tasks=all_tasks, mean=aggregate)


def report(arm):
    files = {}
    raw = {}
    bound = d.authority(arm, "later")
    for t in d.TASKS:
        f = out(arm, t)
        data = load_json(f)
        assert data["task"] == t and data["arm"] == arm and data["lock"] == bound
        assert data["implementation"] == implementation()
        assert data["checks"] == {
            k: sha256_file(score.destination(arm, k, t)) for k in d.PHASES
        }
        raw[t] = data
        files[t] = sha256_file(f)
    targets = ["primary", "one_bit"] + (
        ["original_assignment"] if arm == "boundary" else []
    )
    panels = {k: {t: v[k] for t, v in raw.items()} for k in targets}
    analysis = {k: four_effects(z) for k, z in panels.items()}
    exp = literal_expectation(panels["one_bit"])
    observed = analysis["one_bit"]["both"]["mean"]["effects"]["primary"]["contrast"]
    assert abs(observed - exp["mean"]["observed"]) < 1.0e-9
    return dict(
        plan=d.PROTOCOL,
        arm=arm,
        inputs=files,
        lock=bound,
        checkpoints=list(d.PAIRS[arm]),
        analysis=analysis,
        average_literal=exp,
        implementation=implementation(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=d.PAIRS)
    cli.add_argument("key", choices=[*d.TASKS, "summary"])
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    path = out(a.arm, a.key)
    record = report(a.arm) if a.key == "summary" else diagnostic(a.arm, a.key)
    if a.check or path.exists():
        assert load_json(path) == record
    else:
        print(save_json(path, record))
    print("checked", a.arm, a.key, sha256_file(path))
