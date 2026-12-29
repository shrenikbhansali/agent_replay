"""Recover every decision and four joint completion masses without seeing other histories."""

from collections import defaultdict
import gzip
import json
from math import exp
from fractions import Fraction
import numpy as np
from tiebench import sha256_file, load_json, save_json, hx
from . import head_math as d, head_math_run as run, path_check
from .order_inputs import digest

FIELDS = (
    "right",
    "other_value",
    "last",
    "format",
    "multi",
    "cap",
    "answer_title",
    "solution_title",
    "right_mass",
    "other_mass",
    "header",
    "answer_mass",
    "solution_mass",
)


def read_header(row, pre):
    body = row["raw"]
    if pre:
        index = pre
    else:
        head, newline, body = body.partition("\n")
        index = d.hp.HEADS.index(head) + 1 if newline and head in d.hp.HEADS else 0
    nums = path_check.parse(dict(raw=body, ended=row["ended"]))[0] if index else ()
    return nums, index


def grade(row, item, pre, masses):
    nums, index = read_header(row, pre)
    yes, no = item["right"], item["wrong"]
    assert yes != no
    return [
        nums == (yes,),
        nums == (no,),
        bool(nums and nums[-1] == yes),
        len(nums) == 1,
        len(nums) > 1,
        not row["ended"],
        index == 1,
        index == 2,
        *masses[pre],
    ]


def distribution(targets, paths):
    assert len(paths) == len(targets) == 4
    assert [x[:2] for x in paths] == [paths[0][:2]] * 2 + [paths[2][:2]] * 2
    assert all(len(y) == len(x) >= 4 for x, y in zip(targets, paths))
    assert targets[0][:2] == targets[1][:2] and targets[2][:2] == targets[3][:2]
    assert targets[0][0] != targets[2][0]
    a, b = (exp(sum(paths[j][:2])) for j in (0, 2))
    r, w, t, u = [exp(sum(x[2:])) for x in paths]
    assert 0 < a + b <= 1 + 1e-7 and r + w <= 1 + 1e-7 and t + u <= 1 + 1e-7
    total = [exp(sum(x)) for x in paths]
    assert np.allclose([r * a, w * a, t * b, u * b], total, rtol=0, atol=1e-10)
    return [
        (total[0] + total[2], total[1] + total[3], a + b, a, b),
        (r, w, a, a, b),
        (t, u, b, a, b),
    ]


def trial():
    item = dict(right=22, wrong=4)
    for h in (0, 1, 2):
        raw = ["Answer\n22", "22", "22"][h]
        assert read_header(dict(raw=raw, ended=True), h)[0] == (Fraction(22),)
        assert not read_header(dict(raw=raw, ended=False), h)[0]
    assert not read_header(dict(raw="22", ended=True), 0)[0]
    assert read_header(dict(raw="Solution\n4\n22", ended=True), 0)[0] == (4, 22)
    targets = [[a, 2, b, 3] for a in (0, 1) for b in (5, 6)]
    z = distribution(
        targets,
        [
            [np.log(h), 0, np.log(v), 0]
            for h, v in zip([0.625, 0.625, 0.375, 0.375], [0.8, 0.2, 1e-12, 1 - 1e-12])
        ],
    )
    assert (
        np.allclose(z[0], (0.5, 0.5, 1.0, 0.625, 0.375)) and abs(z[1][0] - 0.8) < 1e-10
    )
    assert grade(dict(raw="Solution\n4", ended=True), item, 0, z)[:2] == [False, True]


def check(m, arm, seed, check):
    trial()
    folder, cfg = run.station(m, arm, seed)
    done = folder / "complete.json"
    meta = load_json(done)
    assert meta["config"] == cfg
    proof = load_json(d.station(m)[0])
    assert meta["train"]["contract"] == proof["schedules"][str(seed)][arm]
    raw = folder / (meta["job"] + ".json.gz")
    assert sha256_file(raw) == meta["saved"]
    with gzip.open(raw, "rt") as f:
        data = json.load(f)
    tok = d.p.tokenizers([m])[m]
    items, _, _ = d.inputs()
    assert proof["items"] == hx(items)
    queries = d.encode(m, tok, items)
    assert queries == list(d.cache.decode(d.station(m)[2]))
    assert len(data["rows"]) == len(queries) == proof["queries"] == meta["n"]
    idx = iter(zip(queries, data["rows"], strict=True))
    scores = defaultdict(list)
    ids = defaultdict(list)
    for item in items:
        t = item["id"].split("-")[0]
        ids[t].append(item["id"])
        values = []
        for mode in ("choose", "only"):
            for order in (0, 1):
                for pre in (0, 1, 2):
                    (tag, s, paths), r = next(idx)
                    assert tag == r["id"] == f'{item["id"]}:{mode}:{order}:{pre}' and r[
                        "n_in"
                    ] == len(s)
                    assert 1 <= r["n_out"] <= 96 and (r["ended"] or r["n_out"] == 96)
                    if not pre:
                        z = distribution(paths, data["lp"].pop(tag))
                    else:
                        assert not paths
                    values.append(grade(r, item, pre, z))
        scores[t].append(values)
    assert next(idx, None) is None and not data["lp"]
    arrays = {}
    stats = {}
    for t in d.TESTS:
        z = np.array(scores[t], float).reshape(-1, 2, 2, 3, len(FIELDS))
        assert z.shape[0] == len(set(ids[t]))
        assert np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1 + 1e-7
        assert (z[..., :2].sum(-1) <= z[..., 3]).all() and (
            z[..., 8:10].sum(-1) <= 1 + 1e-7
        ).all()
        arrays[t] = z
        stats[t] = dict(n=len(z), ids=hx(ids[t]), cells=z.sum(0).tolist())
    artifact = folder / "scores.npz"
    if not check and not artifact.exists():
        np.savez_compressed(artifact, **arrays)
    with np.load(artifact, allow_pickle=False) as p:
        assert digest(dict(p)) == digest(arrays)
    report = dict(
        reader=m,
        seed=seed,
        arm=arm,
        source=sha256_file(done),
        outputs=meta["saved"],
        scores=sha256_file(artifact),
        digest=digest(arrays),
        panels=stats,
        early=meta["train"]["initial"],
        late=meta["train"]["final"],
        recipe=cfg["recipe"],
        protocol=d.PLAN,
        program=sha256_file(__file__),
        parser=sha256_file(path_check.__file__),
        job=meta["job"],
    )
    loc = d.OUT / "checks" / (folder.name + ".json")
    if not check and not loc.exists():
        save_json(loc, report)
    assert load_json(loc) == report
    print(folder.name, hx(report))


if __name__ == "__main__":
    check(**run.args(True))
