"""Replay two teachers' successful trials at identical display-level acceptance rates."""

import argparse
from collections import Counter
import os
from time import monotonic
import numpy as np

from tiebench import hx, save_json, load_json, sha256_file, git_head_sha
from . import (
    signed_report as s,
    signed_advice as a,
    signed_data as data,
    signed_run as train,
)

d = a.d
ROOT = a.HOME / "matched"
PLAN = a.ROOT / "prereg/v4_same_acceptance.md"
FREEZE = a.FREEZE.parent / "paired_teachers.json"
TEACHERS = ("o332", "ms24")
ARMS = (*TEACHERS, "fair")
SEEDS = tuple(range(270301, 270311))


def couple(left, right, draw):
    """Each teacher gets the same fair-cue marginal among eligible displays."""
    assert draw in (0, 1)
    if sum(left) != sum(right) or not sum(left):
        return
    if sum(left) == 2:
        return draw, draw
    if draw:
        return
    return int(left[1]), int(right[1])


def build(pool, masks, seed):
    selected = []
    for uid, targets, views in sorted(
        pool, key=lambda row: a.rank(seed, "ordered", row[0])
    ):
        x, y = d.display(uid, seed)
        pair = [m[str(uid)][x, y] for m in masks]
        accepted = couple(*pair, d.bit(uid, "acceptance", seed))
        if accepted is None:
            continue
        assert all(g[c] for g, c in zip(pair, accepted, strict=True))
        assert sum(map(bool, targets)) == 1
        selected.append((uid, x, y, int(bool(targets[1])), accepted, targets, views))
    selected = selected[: len(selected) // 16 * 16]
    fair = set(
        sorted([z[0] for z in selected], key=lambda u: a.rank(seed, "fair", u))[
            : len(selected) // 2
        ]
    )
    assert selected and len(fair) == len(selected) // 2
    rows = {k: [] for k in ARMS}
    counts = {k: Counter() for k in ARMS}
    ids = []
    for uid, x, y, k, (o, m), t, v in selected:
        correct = k ^ x ^ y
        ids.append([uid, x, y])
        if o != m:
            assert o == correct
        for arm, cue in zip(ARMS, [o, m, correct ^ int(uid not in fair)], strict=True):
            rows[arm].append((v[2 * x + y][cue], t[k], None))
            counts[arm].update(
                dict(
                    used=1,
                    helpful=int(cue == correct),
                    first=int(cue == y),
                    letter_A=int(cue == 0),
                    different=int(o != m),
                )
            )
    assert counts["fair"]["helpful"] * 2 == len(ids)
    assert (
        counts["o332"]["helpful"] - counts["ms24"]["helpful"]
        == counts["fair"]["different"]
    )
    assert len({hx([t for x, t, z in row]) for row in rows.values()}) == 1
    proof = {
        arm: dict(
            displays=hx(ids),
            targets=hx([t for x, t, z in row]),
            steps=len(ids) // 16,
            batch=16,
            counts=dict(counts[arm]),
            contract=hx(row),
        )
        for arm, row in rows.items()
    }
    return rows, proof


def inputs(r):
    source, _, ref = d.load(r)
    return source["sole"], [a.mask(k) for k in TEACHERS], hx(ref)


def header():
    return dict(
        plan=sha256_file(PLAN),
        program=sha256_file(__file__),
        modules={
            m.__name__: sha256_file(m.__file__)
            for m in (
                a,
                d,
                train.trace_optimizer,
                train.crossover,
                train.math_generate,
                train.name_run,
            )
        },
    )


def enroll():
    manifest = header()
    for r in d.READERS:
        pool, masks, pack = inputs(r)
        book = {str(i): build(pool, masks, i)[1] for i in SEEDS}
        manifest[r] = dict(pack=pack, book=book)
    for key in map(str, SEEDS):
        for arm in ARMS:
            for field in ("counts", "displays"):
                assert (
                    len({hx(manifest[r]["book"][key][arm][field]) for r in d.READERS})
                    == 1
                )
    if not FREEZE.exists():
        save_json(FREEZE, manifest)
    assert load_json(FREEZE) == manifest


def folder(r, arm, i):
    assert i in SEEDS and arm in ARMS and r in d.READERS
    return ROOT / f"{r}-{arm}-{i}"


def check(r):
    ref = load_json(FREEZE)
    assert all(ref[k] == v for k, v in header().items())
    pool, masks, pack = inputs(r)
    assert pack == ref[r]["pack"]
    return pool, masks, ref[r]["book"]


def run(r, arm, i):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    job = os.environ["SLURM_JOB_ID"]
    dest = folder(r, arm, i)
    assert not (dest / "complete.json").exists()
    pool, masks, book = check(r)
    rows, proof = build(pool, masks, i)
    assert proof == book[str(i)]
    ev, meta = data.packed(r)
    net, tok = train.math_generate.load_model(r)
    model, fit = train.trace_optimizer.fit(
        net, tok, rows[arm], proof[arm], i, train.name_run.weights
    )
    model.eval()
    base = dest / job
    base.mkdir(parents=True)
    model.save_pretrained(base, safe_serialization=True, save_embedding_layers=False)
    cfg = dict(probe=False, limit=4096, batch=96, cap=96, budget=20000)
    values = train.crossover.infer(
        model, tok, [u for u, x in ev], [x for u, x in ev], cfg
    )
    path = base / "values.gz"
    d.td.cache.write(path, values)
    save_json(
        dest / "complete.json",
        dict(
            job=job,
            fit=fit,
            reader=r,
            arm=arm,
            seed=i,
            n=len(ev),
            outputs=sha256_file(path),
            adapter=sha256_file(base / "adapter_model.safetensors"),
            bank=hx(meta),
            commit=git_head_sha(),
            enrollment=sha256_file(FREEZE),
            seconds=monotonic() - start,
        ),
    )


def report(r):
    pool, masks, book = check(r)
    ev, meta = data.packed(r)
    conflicts, sample, bank = data.panels()
    assert [u for u, x in ev] == [u for u, x in data.evaluation(conflicts, sample)]
    measurements = {arm: [] for arm in ARMS}
    records = {}
    for i in SEEDS:
        proof = build(pool, masks, i)[1]
        assert proof == book[str(i)]
        initial = set()
        for arm in ARMS:
            where = folder(r, arm, i)
            receipt = load_json(where / "complete.json")
            job = receipt["job"]
            assert job != os.environ["SLURM_JOB_ID"] and job not in records
            assert (r, arm, i) == (receipt["reader"], receipt["arm"], receipt["seed"])
            assert receipt["bank"] == hx(meta) and receipt["enrollment"] == sha256_file(
                FREEZE
            )
            fit = receipt["fit"]
            initial.add(fit["initial"])
            assert fit["contract"] == proof[arm] and fit["initial"] != fit["final"]
            assert (
                np.isfinite(fit["losses"]).all()
                and len(fit["losses"]) == proof[arm]["steps"]
            )
            assert receipt["adapter"] == sha256_file(
                where / job / "adapter_model.safetensors"
            )
            records[job] = hx(receipt)
            out = s.read_values(where / job / "values.gz", receipt, ev)
            measurements[arm].append(
                {
                    k: s.stats.table(out, v, s.stats.conflict)
                    for k, v in conflicts.items()
                    if v
                }
            )
        assert len(initial) == 1
    raw = {k: s.stack(v) for k, v in measurements.items()}
    contrasts = {
        k: s.contrasts(raw, dict(o332=1, ms24=-1), True, k, 2)
        for k in (
            "primary",
            "full_trace",
            "para",
            "bad_wrong",
            "bad_correct",
            "good_wrong",
            "good_correct",
            "no_correct",
            "no_valid",
        )
    }
    checks = {
        k: s.contrasts(raw, {k: 1, "fair": -1}, True, "primary", 2) for k in TEACHERS
    }
    save_json(
        ROOT / f"{r}.json",
        dict(
            reader=r,
            bank=hx(meta),
            records=records,
            enrollment=sha256_file(FREEZE),
            report=sha256_file(s.__file__),
            minimum_met=bank["minimum_met"],
            relative=checks,
            estimates=contrasts,
            absolute={k: s.means(v, True) for k, v in raw.items()},
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("enroll", "report", "run"))
    p.add_argument("r", nargs="?", choices=d.READERS)
    p.add_argument("arm", nargs="?", choices=ARMS)
    p.add_argument("i", nargs="?", type=int, choices=SEEDS)
    c = p.parse_args()
    if c.task == "enroll":
        enroll()
    elif c.task == "run":
        run(c.r, c.arm, c.i)
    else:
        report(c.r)
