"""Rebuild every input assignment and check stopped and raw answers in the same fit."""

from collections import defaultdict
from fractions import Fraction
import gzip
import json
import numpy as np
from tiebench import sha256_file, hx, load_json
from . import line_data as d, line_run as run
from .order_inputs import digest

FAX = ("correct", "wrong", "format", "end")


def check(m, arm, seed, check=False):
    loc, cfg = run.station(m, arm, seed)
    done = loc / "complete.json"
    receipt = load_json(done)
    assert receipt["config"] == cfg
    raw = loc / (receipt["job"] + ".json.gz")
    assert sha256_file(raw) == receipt["file"]
    original, _ = d.parent.station(m, arm, seed)
    actual = load_json(original / "complete.json")["train"]
    assert all(receipt["train"][k] == actual[k] for k in ("initial", "contract"))
    same = receipt["train"]["final"] == actual["final"]
    assert receipt["same"] == same
    oldfile = d.p.OUT / "checks" / (original.name + ".json")
    ref = load_json(oldfile)
    assert ref["source"] == cfg["previous"] and ref["late"] == actual["final"]
    assert sha256_file(original / "scores.npz") in ref.values()
    with np.load(original / "scores.npz", allow_pickle=False) as bag:
        prev = dict(bag)
    assert digest(prev) == ref["digest"]
    inputs, record = d.read(m)
    with gzip.open(raw, "rt") as f:
        generations = json.load(f)
    assert len(generations) == record["n"] == receipt["n"]
    cursor = iter(generations)
    stats = defaultdict(list)
    flag = defaultdict(list)
    cases = defaultdict(list)
    for t, i, g, flags, other, idx, prompts in inputs:
        answers = []
        gold = Fraction(g)
        assert len(idx) == 8 and set(idx) == set(range(len(prompts)))
        for pos, prompt in enumerate(prompts):
            z = next(cursor)
            assert z["id"] == f"{i}#{pos}" and z["n_in"] == len(prompt)
            assert 1 <= z["n_out"] <= 96 and (z["ended"] or z["n_out"] == 96)
            nums, _ = d.path_check.parse(z)
            answers.append((nums[-1] if nums else None, z["ended"]))
        results = np.zeros((2, 2, 2, len(FAX)), np.uint8)
        for r, j in enumerate(idx):
            k, ab, o = r // 4, (r // 2) % 2, r % 2
            choice, ended = answers[j]
            bad = other[k][ab]
            assert bool(bad) == flags[k][6 + ab]
            if bad:
                assert Fraction(bad) != gold
            results[k, ab, o] = (
                choice == gold,
                bool(bad) and choice == Fraction(bad),
                choice is not None,
                ended,
            )
            if not (flags[k][8 + ab] or flags[k][10]):
                assert j == idx[r % 4]
        stats[t].append(results)
        flag[t].append(flags)
        cases[t].append(i)
    assert next(cursor, None) is None
    panels = {}
    arrays = {}
    for t in d.TASKS:
        assert len(set(cases[t])) == len(cases[t])
        x = arrays[t] = np.stack(stats[t])
        f = arrays[t + "_flags"] = np.array(flag[t], bool)
        assert f.shape == (len(x), 2, len(d.FLAGS))
        assert (x[..., 0] + x[..., 1] <= x[..., 2]).all() and (
            x[..., 2] <= x[..., 3]
        ).all()
        old = []
        for j, src in enumerate(("o37", "ms24")):

            def prior(key, source=src):
                return prev[f"{source}_{t}__{key}"]

            assert np.array_equal(prior("s0"), f[:, 0, j])
            assert np.array_equal(prior("s1"), f[:, 0, 2])
            assert np.array_equal(prior("hidden"), f[:, 0, 6 + j])
            assert np.array_equal(prior("both"), f[:, 0, 3 + j] & f[:, 0, 5])
            old.append(np.stack([prior("full0"), prior("full1")], -1))
        replay = np.stack(old, 1)
        arrays[t + "_raw"] = replay.astype(np.uint8)
        mismatch = x[:, 0, :, :, 0] != replay
        panels[t] = dict(
            cases=hx(cases[t]),
            n=len(x),
            mismatch=mismatch.sum(0).tolist(),
            totals=x.sum(0).tolist(),
            flags=f.sum(0).tolist(),
        )
    dst = loc / "scores.npz"
    if not check and not dst.exists():
        np.savez_compressed(dst, **arrays)
    with np.load(dst, allow_pickle=False) as f:
        assert digest(dict(f)) == digest(arrays)
    data = dict(
        reader=m,
        arm=arm,
        seed=seed,
        job=receipt["job"],
        program=sha256_file(__file__),
        protocol=d.PLAN,
        output=sha256_file(done),
        measurement=sha256_file(dst),
        digest=digest(arrays),
        replay=sha256_file(oldfile),
        panels=panels,
        same=same,
        early=actual["initial"],
        late=receipt["train"]["final"],
    )
    d.save(d.OUT / "checks" / (loc.name + ".json"), data, check)
    print(m, arm, seed, same, {t: np.sum(r["mismatch"]) for t, r in panels.items()})


if __name__ == "__main__":
    check(**run.cli(True))
