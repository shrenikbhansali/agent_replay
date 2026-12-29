"""Verify the two-label swap and reconstruct all outputs from per-trajectory logs."""

from collections import defaultdict
import gzip
import json
import numpy as np
from tiebench import save_json, load_json, sha256_file, hx
from . import apply_rule as d, rule_run as run, once_check, path_check
from .order_inputs import digest


def grade(m, arm, seed, check):
    folder, cfg = run.station(m, arm, seed)
    done = folder / "complete.json"
    saved = load_json(done)
    assert saved["config"] == cfg
    raw = folder / (saved["job"] + ".json.gz")
    assert sha256_file(raw) == saved["saved"]
    inputs, paper = d.retrieve(m)
    tok = d.p.tokenizers([m])[m]
    examples, stats = d.cohort()
    assert paper["examples"] == hx(examples) and paper["panels"] == stats
    with gzip.open(raw, "rt") as stream:
        data = json.load(stream)
    assert (
        len(inputs) == len(data["rows"]) == saved["n"] and len(data["lp"]) == 1348 * 16
    )
    base = d.d.PRIVATE / f"{m}_{arm}_{seed}" / "complete.json"
    original = load_json(base)["train"]
    trained = saved["train"]
    assert (
        trained["initial"] == original["initial"]
        and trained["contract"] == original["contract"]
    )
    seq = iter(zip(inputs, data["rows"], strict=True))
    groups = defaultdict(list)
    masks = defaultdict(list)
    ids = defaultdict(list)
    for item in examples:
        task = item["id"].split("-")[0]
        values = []
        for expected in d.encode(m, tok, item):
            (k, inp, paths), r = next(seq)
            assert (
                [k, inp, paths] == expected and r["id"] == k and r["n_in"] == len(inp)
            )
            assert 1 <= r["n_out"] <= 96 and (r["ended"] or r["n_out"] == 96)
            if task in d.SINGLE:
                assert all(
                    tok.decode(y[:-1]) == str(item[tag]) and y[-1] == tok.eos_token_id
                    for y, tag in zip(paths, ("right", "wrong"), strict=True)
                )
                values.append(once_check.point(r, item, paths, data["lp"].pop(k)))
            else:
                assert task in d.LONG and not paths
                y = path_check.parse(r)[0]
                values.append([len(y) == 1, len(y) > 1, not y])
        groups[task].append(np.array(values, float).reshape(2, 2, 2, 2, -1))
        if task in d.SINGLE:
            masks[task].append([paths[0][0] != paths[1][0], item["unique"]])
        ids[task].append(item["id"])
    assert next(seq, None) is None and not data["lp"]
    tables = {}
    stats = {}
    for task in d.SINGLE + d.LONG:
        arr = np.stack(groups[task])
        assert len(set(ids[task])) == len(arr)
        tables[task] = arr
        sums = arr.sum(axis=(0, 2, 3))
        stats[task] = dict(ids=hx(ids[task]), n=len(arr), values=sums.tolist())
        if task in d.SINGLE:
            assert (arr[..., :6].sum(-1) == 1).all()
            tables[task + "_f"] = np.asarray(masks[task], bool)
        else:
            assert (arr.sum(-1) == 1).all()
    path = folder / "scores.npz"
    if not check and not path.exists():
        np.savez_compressed(path, **tables)
    with np.load(path, allow_pickle=False) as z:
        assert sorted(z.files) == sorted(tables) and all(
            np.array_equal(z[k], tables[k]) for k in tables
        )
    proof = dict(
        protocol=d.LOCK,
        src=sha256_file(__file__),
        record=sha256_file(done),
        file=saved["saved"],
        scores=sha256_file(path),
        digest=digest(tables),
        panels=stats,
        original=sha256_file(base),
        early=trained["initial"],
        late=trained["final"],
        same=trained["final"] == original["final"],
        reader=m,
        arm=arm,
        seed=seed,
    )
    loc = d.OUT / "checks" / (folder.name + ".json")
    if not check and not loc.exists():
        save_json(loc, proof)
    assert load_json(loc) == proof
    print(folder.name, proof["digest"], proof["same"])


if __name__ == "__main__":
    grade(**run.args(True))
