"""Assemble anonymous multiple-choice permutation tables from completed score checks."""

from hashlib import sha256
import argparse
import numpy as np
from tiebench import load_json, sha256_file

from . import order_bench as b, order_inputs as d, order_score as evals

SETS = ("arc", "openbook", "mmlu", "csqa", "mmlu_all")
DEST = b.BASE / "panels"
FILES = b.HIDDEN / "panels"
EXTENSION = "5b6c186d19faf0dd7b69d03e5fe5c8fc7a6e4f78659aff55294752f8a5f6a04a"


def grouping(key):
    assert key in SETS
    if key == "mmlu_all":
        assert sha256_file(b.ROOT / "prereg/v4_answer_order_complete.md") == EXTENSION
        return ["core", *b.SPLITS[2:]]
    return ["common"] if key == "csqa" else ["core"]


def verify_mapping(task, items):
    # A direct check on the parsed source that never accesses a score.
    from itertools import permutations
    from math import factorial
    import pyarrow.parquet as pq

    f = load_json(b.ROOT / "env" / ("qa_" + task + ".json"))
    (key,) = [
        k
        for k in f["files"]
        if k.startswith(b.SETS[task][0]) and k.endswith(".parquet")
    ]
    raw = (
        pq.ParquetFile(b.ARCHIVE / "external/qa" / task / key)
        .read(use_threads=False)
        .to_pylist()
    )
    position = []
    fixed = []
    for _, i, v in items:
        x = raw[i]
        if task == "mmlu":
            pairs = list(enumerate(x["choices"]))
            solution = x["answer"]
            q = x["question"]
        else:
            pairs = list(zip(x["choices"]["label"], x["choices"]["text"], strict=True))
            solution = x["answerKey"]
            q = x["question_stem"] if task == "openbook" else x["question"]
        assert q.strip() == v[0] and [s.strip() for _, s in pairs] == v[1]
        assert pairs[v[2]][0] == solution
        codes = list(permutations([k for k, _ in pairs]))
        assert len(set(codes)) == factorial(len(pairs))
        position.extend(y.index(solution) for y in codes)
        fixed.extend(y[v[2]] == solution for y in codes)
    return np.asarray(position), np.asarray(fixed)


def collect(key, wide, check):
    task = "mmlu" if key == "mmlu_all" else key
    names = b.MODELS if wide else b.PRIMARY
    tag = key + ("_ten" if wide else "_six")
    sources = {}
    rows = []
    data = []
    for part in grouping(key):
        block = b.select(part)
        indices, starts = b.indices(block)
        selected = np.array([r[0] == task for r in block])
        mask = np.repeat(selected, np.diff(np.r_[starts, len(indices)]))
        rows.extend(x for x, s in zip(block, selected, strict=True) if s)
        cols = {k: [] for k in ("hit", "gap", "tie", "allowed")}
        for name in names:
            file = evals.public(name, part)
            rec = load_json(file)
            assert rec["source"] == sha256_file(evals.done(name, part))
            sources[name + "_" + part] = sha256_file(file)
            plan, y, _, _ = evals.checked(name, part, True)
            assert plan == rec["measurement"]["config"]
            by = evals.parse(y, indices, plan["letters"])
            l = indices[:, 0]
            # A letter wins if it strictly exceeds all earlier letters and at
            # least ties all later ones, ignoring letters beyond K.
            true = indices[:, 1]
            gold = y[np.arange(len(y)), true]
            j = np.arange(5)
            okay = np.all(
                (j[None, :] >= l[:, None])
                | (y[:, :5] < gold[:, None])
                | ((j[None, :] >= true[:, None]) & (y[:, :5] == gold[:, None])),
                axis=1,
            )
            assert np.array_equal(by["hit"], okay)
            assert int(okay[starts[selected]].sum()) == rec["by_task"][task]["original"]
            for k in cols:
                cols[k].append(by[k][mask])
        data.append({k: np.stack(z, axis=1) for k, z in cols.items()})
    flat, first = b.indices(rows)
    if key == "mmlu":
        assert len(rows) == 1425 and len(set(item[1] for item in rows)) == 1425
    else:
        assert sorted(x[1] for x in rows) == list(range(b.SETS[task][1]))
    position, fixed = verify_mapping(task, rows)
    assert np.array_equal(flat[:, 1], position)
    sizes = np.diff(np.r_[first, len(flat)])
    assert fixed[first].all()
    assert np.all(np.add.reduceat(fixed.astype(int), first) * flat[first, 0] == sizes)
    payload = {k: np.concatenate([x[k] for x in data]) for k in data[0]}
    assert all(v.shape == (len(fixed), len(names)) for v in payload.values())
    assert np.array_equal(payload["gap"] == 0, payload["tie"])
    # Metadata is indexed by whole questions. All score arrays by presentations.
    payload.update(
        fixed=fixed, sizes=sizes, flag=np.array([any(v[3:]) for _, _, v in rows])
    )
    if key == "mmlu_all":
        # Restore source order once. A global lexicographic draw is unaffected.
        order = np.argsort(np.array([r[1] for r in rows]))
        assert (sizes == 24).all()
        for k, v in payload.items():
            payload[k] = (
                v[order]
                if len(v) == len(rows)
                else v.reshape(len(rows), 24, *v.shape[1:])[order].reshape(v.shape)
            )
        rows = [rows[i] for i in order]
    ref = load_json(b.INVENTORY)
    detail = (
        ref["data"][task]["total"]
        if key != "mmlu"
        else ref["sets"]["core"]["per_task"]["mmlu"]
    )
    assert b.details(rows) == detail
    record = dict(
        key=key,
        panel=tag,
        roster=list(names),
        lengths=detail,
        inputs=sources,
        plan=b.HASH,
        extension=EXTENSION if key == "mmlu_all" else None,
        implementation=sha256_file(__file__),
        digest=d.digest(payload),
    )
    out = FILES / (tag + ".npz")
    if not out.exists() and not check:
        FILES.mkdir(parents=True, mode=0o700, exist_ok=True)
        np.savez_compressed(out, **payload)
    with np.load(out, allow_pickle=False) as f:
        assert set(payload) == set(f.files) and all(
            np.array_equal(a, f[k]) for k, a in payload.items()
        )
    record["archive"] = sha256(out.read_bytes()).hexdigest()
    b.record(DEST / (tag + ".json"), record, check)
    print("assembled", tag, len(rows), len(fixed), record["digest"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roster", choices=["six", "ten"])
    p.add_argument("task", nargs="+", choices=SETS)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for file in args.task:
        collect(file, args.roster == "ten", args.check)
