"""Freeze and reassemble the supplementary score panels for uniform-row tests."""

from itertools import permutations
import argparse
from hashlib import sha256

import numpy as np

from . import (
    ROOT,
    reference_totals as ref,
    report_swap as grids,
    leader_transfer,
    style_data,
)
from tiebench import sha256_file, save_json, load_json
import exchanges
import style
import ppe

PLAN = ROOT / "prereg/v4_champion_scope.md"
DEST = ROOT / "results/v4/matching/majority"
LOCAL = ROOT / ".bench/oral/choices/majority"
ROOT_PPE = style_data.PPE
PAPERS = ("joint", "scalar", "repeat", "instruction")


def stamp(data):
    h = sha256()
    for k, a in sorted(data.items()):
        h.update(str((k, a.shape, str(a.dtype))).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def enroll(key, v, names, den, controls, check, real=True):
    assert all(z.shape[1] == len(names) and z.dtype == np.int64 for z in v)
    c = np.concatenate(v)
    width = np.array(list(map(len, v)), dtype=np.int64)
    assert 0 <= c.min() and c.max() * len(v) <= den
    assert all(len(z) > 0 for z in v)
    mass = np.array([np.mean(x, axis=0) for x in v]).sum(0)
    if real:
        old = np.array(controls, dtype=np.int64)
        reference = sum(r[s] for r, s in zip(v, old, strict=True))
    else:
        old = np.full(len(v), -1, np.int64)
        assert len(set(width)) == 1
        reference = c.sum(axis=0) / len(v[0])
        np.testing.assert_allclose(reference, mass, atol=1e-9, rtol=0)
    raw = dict(options=c, sizes=width, index=old)
    assert all(np.isfinite(r).all() for r in raw.values())
    order = np.argsort(-reference, kind="stable")
    proof = dict(
        plan=sha256_file(PLAN),
        program=sha256_file(__file__),
        grid=stamp(raw),
        denominator=den,
        key=key,
        records=len(v),
        units=len(c),
        fixed=int((width == 1).sum()),
        names=list(names),
        file=real,
        reference=reference.tolist(),
        expectation=mass.tolist(),
        order=order.tolist(),
        top_ties=[int(sum(reference == reference[x])) for x in order[:2]],
    )
    path = DEST / "grids" / (key + ".json")
    cache = LOCAL / (key + ".npz")
    if not check and not path.exists():
        LOCAL.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(cache, **raw)
        save_json(path, proof)
    assert proof == load_json(path)
    with np.load(cache, allow_pickle=False) as reader:
        assert set(reader) == set(raw) and all(
            np.array_equal(reader[k], a) for k, a in raw.items()
        )
    print(
        "verified", key, len(v), len(c), proof["fixed"], proof["top_ties"], flush=True
    )


def load(key):
    meta = load_json(DEST / "grids" / (key + ".json"))
    assert meta["plan"] == sha256_file(PLAN) and meta["program"] == sha256_file(
        __file__
    )
    with np.load(LOCAL / (key + ".npz"), allow_pickle=False) as f:
        raw = {k: f[k] for k in f.files}
    assert meta["grid"] == stamp(raw)
    rows = np.split(raw["options"], np.cumsum(raw["sizes"])[:-1])
    return rows, meta


def style_grids(v, names, label, scale, check):
    n = len(v)
    assert n == 1327 and v.shape == (n, 3, 3, len(names))
    for prefix, patterns in [
        ("all", list(permutations(range(3)))),
        ("balanced", style.swaps()),
    ]:
        counts = np.stack([v[:, np.arange(3), per].sum(1) for per in patterns], axis=1)
        assert np.array_equal(3 * counts.sum(1), v.sum((1, 2)) * len(patterns))
        enroll(
            label + "_rmb_" + prefix,
            list(counts),
            names,
            3 * scale * n,
            None,
            check,
            False,
        )


def collect(study, check):
    if study == "scalar":
        extra = leader_transfer.scores()
        for task in ppe.TASKS:
            rules = ["expanded"] + (["clean", "half"] if task == "gpqa" else [])
            for rule in rules:
                rows, names, den = ref.cc.matrices(
                    ROOT_PPE, task, rule, extra if rule == "expanded" else None
                )
                if rule == "clean":
                    _, exclude = exchanges.fields(ROOT_PPE, task)
                    rows = [
                        (v[i : i + 1], 0, None) if z else (v, i, h)
                        for z, (v, i, h) in zip(exclude, rows, strict=True)
                    ]
                enroll(
                    rule + "_" + task,
                    [x[0] for x in rows],
                    names,
                    den,
                    [x[1] for x in rows],
                    check,
                )
        x = np.stack(
            [
                grids.style_score.evidence(k, "rmb", verify=True)[0]["rmb"]
                for k in style_data.SUBJECTS
            ],
            axis=1,
        )
        score, _ = style.grid(x, "strict")
        style_grids(
            (score // 2).transpose(0, 2, 3, 1), style_data.SUBJECTS, study, 1, check
        )
        return
    if study == "joint":
        tables, names, _, proof = grids.joint()
        assert sha256_file(ref.d.VISIBLE / "joint.json") == ref.GRID
        assert proof == load_json(ref.d.VISIBLE / "joint.json")["source"]
        choice = grids.apply(tables, "primary")
        style_grids(
            np.rint(2 * choice["rmb"].sum(3)).astype(np.int64), names, study, 4, check
        )
        selection = ppe.TASKS
    elif study in ("repeat", "instruction"):
        from . import report_repeat as rr

        selection = ["gpqa"]
        names = rr.NAMES
        before, after, _, _ = rr.grids(study)
        choice = {"gpqa": after}
        x = ppe.load(ROOT_PPE, "gpqa")[0]
        z = ref.j.pack(x, before)
        baseline, _ = load("joint_gpqa")
        assert all(
            np.array_equal(a, v) for (a, _, _), v in zip(z, baseline, strict=True)
        )
    else:
        raise KeyError(study)
    for t in selection:
        x = ppe.load(ROOT_PPE, t)[0]
        rows = ref.j.pack(x, choice[t])
        enroll(
            study + "_" + t,
            [z[0] for z in rows],
            names,
            20 * len(x["y"]),
            [z[1] for z in rows],
            check,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("group", choices=PAPERS)
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    collect(args.group, args.check)
