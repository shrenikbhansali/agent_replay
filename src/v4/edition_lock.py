"""Commit every adaptive test before obtaining the replacement model's scores."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import edition_data as d, edition_verify as scorer, refresh_lock as base
import one_bit as bit

N = base.N
PARTS = base.PARTS
RULES = base.RULES


def provenance():
    return dict(
        protocol=d.PROTOCOL,
        base=base.provenance(),
        implementation=[
            sha256_file(f)
            for f in (__file__, scorer.__file__, d.__file__, bit.__file__)
        ],
    )


def file(arm, t, part=None, public=True):
    s = "policy" if part is None else "controls"
    suffix = "" if part is None else "_" + str(part)
    return (
        (d.PUBLIC if public else d.LOCAL)
        / arm
        / s
        / (t + suffix + (".json" if public else ".npz"))
    )


def prior(arm, t):
    v, seal = scorer.check(arm, "prior", t)
    assert v.shape[1:] == (5, 1, 2)
    return np.sign(v[:, :, 0, :]).astype(np.int8), seal


def record(path, values):
    if not path.exists():
        base.archive(path, values)
    else:
        keep = base.obtain(path)
        assert set(keep) == set(values)
        assert all(np.array_equal(v, keep[k]) for k, v in values.items())


def policy(arm, t, check):
    x = base.refresh.Trial(t, base.getdata(t))
    z, sig = prior(arm, t)
    cost = x.values(z)
    artifact = file(arm, t, public=False)
    out = file(arm, t)
    literal = bit.use(x, z)
    pair, perms = bit.opposing(x, literal)
    movement = bit.edits(x, pair, perms)
    design = dict(
        arm=arm,
        task=t,
        n=x.n,
        prior=sig,
        bits=hx(z.tolist()),
        reference=x.target.tolist(),
        literal=movement,
        **provenance(),
    )
    if not (out.exists() or check):
        optimal = {}
        targets = {}
        for k, c in cost.items():
            ids, info = x.solve(c)
            optimal[k] = ids
            targets[k] = dict(**info, assignment=hx(ids.tolist()))
        record(artifact, {**optimal, **literal})
        save_json(out, dict(**design, targets=targets, checksum=sha256_file(artifact)))
    r = load_json(out)
    assert all(r[k] == v for k, v in design.items()) and r["checksum"] == sha256_file(
        artifact
    )
    keep = base.obtain(artifact)
    assert all(np.array_equal(v, keep[k]) for k, v in literal.items())
    chosen = {}
    for k, c in cost.items():
        p = keep[k]
        chosen[k] = p
        meta = r["targets"][k]
        assert all(meta[m] == v for m, v in x.assess(p, c, rebuild=True).items())
        assert (
            x.bound(c, np.array(meta["weights"])) == meta["bound"] >= meta["value"] >= 0
        )
        assert meta["assignment"] == hx(p.tolist())
    print("checked policy", arm, t, sha256_file(out), flush=True)
    return x, r, chosen, literal, z


def batch(arm, t, part, check, reuse=None):
    assert 0 <= part < PARTS
    plan = load_json(file(arm, t))
    assert all(plan[k] == v for k, v in provenance().items())
    x = base.refresh.Trial(t, base.getdata(t)) if reuse is None else reuse
    indices = list(range(part, N, PARTS))
    budget = {k: plan["targets"][k]["budget"] for k in RULES}
    path = file(arm, t, part, False)
    out = file(arm, t, part)
    if not (check or out.exists()):
        groups = {k: [] for k in RULES}
        settings = {k: [] for k in RULES}
        for i in indices:
            for k in RULES:
                c = x.placebo(k, i)
                ids, meta = x.solve(c, budget[k])
                groups[k].append(ids)
                settings[k].append(meta)
        groups = {k: np.stack(v) for k, v in groups.items()}
        record(path, groups)
        save_json(
            out,
            dict(
                **provenance(),
                arm=arm,
                t=t,
                part=part,
                indices=indices,
                scores=settings,
                design=sha256_file(file(arm, t)),
                checksum=sha256_file(path),
            ),
        )
    rec = load_json(out)
    assert all(rec[k] == v for k, v in provenance().items())
    assert (
        rec["arm"] == arm
        and rec["t"] == t
        and rec["part"] == part
        and rec["indices"] == indices
    )
    assert rec["design"] == sha256_file(file(arm, t)) and rec[
        "checksum"
    ] == sha256_file(path)
    picks = base.obtain(path)
    for k in RULES:
        assert picks[k].shape == (len(indices), x.n)
        for i, ids, meta in zip(indices, picks[k], rec["scores"][k], strict=True):
            observed = x.assess(ids, x.placebo(k, i), budget[k], rebuild=check)
            assert all(meta[m] == v for m, v in observed.items())
    print("checked", arm, t, part, len(indices), flush=True)
    return indices, picks, dict(public=sha256_file(out), private=rec["checksum"])


def controls(arm, t, x):
    packets = {}
    results = {k: {} for k in RULES}
    for p in range(PARTS):
        indices, selections, doc = batch(arm, t, p, True, reuse=x)
        packets[str(p)] = doc
        for k in RULES:
            assert not set(indices).intersection(results[k])
            results[k].update(dict(zip(indices, selections[k], strict=True)))
    assert all(set(p) == set(range(N)) for p in results.values())
    return packets, {k: np.stack([v[i] for i in range(N)]) for k, v in results.items()}


def lock(arm, check):
    trials = {}
    for t in d.TASKS:
        x, plan, choices, literal, z = policy(arm, t, True)
        batches, contrast = controls(arm, t, x)
        trials[t] = dict(
            policy=sha256_file(file(arm, t)),
            choices=plan["checksum"],
            batches=batches,
            n=N,
            coins=len(literal["perm"]),
            unique={k: len(np.unique(v, axis=0)) for k, v in contrast.items()},
        )
    result = dict(
        arm=arm,
        choices=trials,
        inputs={k: sha256_file(d.manifest(k)) for k in d.PAIRS[arm]},
        **provenance(),
    )
    f = d.PUBLIC / arm / "locked.json"
    if not (check or f.exists()):
        for k in ("earlier", "later"):
            assert not (d.JOBS / arm / k).exists()
        save_json(f, result)
    assert result == load_json(f)
    assert sha256_file(f) == d.authority(arm, "earlier") == d.authority(arm, "later")
    print("sealed", arm, sha256_file(f))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["policy", "batch", "lock"])
    cli.add_argument("arm", choices=d.PAIRS)
    cli.add_argument("task", nargs="?", choices=d.TASKS)
    cli.add_argument("--part", type=int)
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    if a.action == "batch":
        batch(a.arm, a.task, a.part, a.check)
    elif a.action == "policy":
        policy(a.arm, a.task, a.check)
    else:
        lock(a.arm, a.check)
