"""Read the published PPE score files without extracting any member to disk."""

from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import os
import shutil
import urllib.request
import zipfile

import numpy as np

try:
    import orjson

    loads = orjson.loads
except ImportError:
    loads = json.loads

SOURCES = {
    "data.zip": (
        "https://huggingface.co/datasets/lmarena-ai/ppe-result-data/resolve/e12638f5e3751057068947cae94afa75a6511cbe/data.zip",
        "2eaafe748c193139675888f94a7e10537bb165b2b700c51f9521255163c2ed4d",
    ),
    "board.json": (
        "https://huggingface.co/spaces/lmarena-ai/preference-proxy-evaluations/resolve/ebb58d8d8e5927d6ca61e5a381d8ba8d9dcef9a8/results.json",
        "ae28c2edf5bc9e0585cbc70ceabfca822bddc3b3de5cdd2f6ae4e8900160e43c",
    ),
}
TASKS = ("math", "mmlu_pro", "gpqa", "mbpp_plus", "ifeval")
CONTROL = "NaiveVerbosityModel"
ERROR = "$ERROR$"
TOL = 1.0e-10
FIRST = "Skywork-Reward-Gemma-2-27B"


def digest(path):
    h = sha256()
    with open(path, "rb") as f:
        for s in iter(lambda: f.read(1048576), b""):
            h.update(s)
    return h.hexdigest()


def ensure(path, download=False):
    path = Path(path)
    for name, (url, ref) in SOURCES.items():
        target = path / name
        if download and not target.exists():
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            temp = target.with_suffix(".partial." + str(os.getpid()))
            with urllib.request.urlopen(url, timeout=160) as r, temp.open("xb") as h:
                shutil.copyfileobj(r, h)
            if digest(temp) != ref:
                raise ValueError("Published file changed")
            temp.replace(target)
        if digest(target) != ref:
            raise ValueError(f"Unexpected {name}")
    return json.loads((path / "board.json").read_bytes())


def choices(labels, opponents, score):
    """Use strict left-greater for both ground truth and prediction, as in PPE."""
    i, j = np.moveaxis(opponents, 2, 0)
    k = np.arange(len(labels))[:, None]
    assert (labels[k, i] != labels[k, j]).all()
    left, right = score[k, i], score[k, j]
    return (left > right) == labels[k, i], left == right


def tag(x):
    return (x["question_id"], x["model_name"])


def standardize(records, keys):
    table = {tag(row): row for row in records}
    assert len(table) == len(records) == len(keys) and set(table) == set(keys)
    ordered = [table[key] for key in keys]
    assert all(all(type(y) is bool for y in row["scores"]) for row in ordered)
    labels = np.array([r["scores"] for r in ordered], bool)
    pair = np.array([r["sampled_conflict_pairs"] for r in ordered], dtype=int)
    assert labels.shape == (len(keys), 32) and pair.shape == (len(keys), 5, 2)
    assert pair.min() >= 0 and pair.max() < 32
    errors = np.zeros((len(keys), 32), bool)
    x = np.full_like(errors, np.nan, dtype=float)
    text = []
    for j, row in enumerate(ordered):
        if "response_1" in row:
            docs = [row.get(f"response_{i}") for i in range(1, 33)]
            assert all(type(a) is str for a in docs)
            text.append((row["prompt"], docs))
        for i in range(32):
            value = row[f"score_{i+1}"]
            if value == ERROR:
                errors[j, i] = True
                continue
            if type(value) not in (float, int):
                raise ValueError("Unknown score representation")
            x[j, i] = float(value)
    assert len(text) in (0, len(keys))
    assert np.isfinite(x[~errors]).all() and not errors.all()
    x[errors] = x[~errors].min()
    return labels, pair, x, text, errors


def parse(archive, board, task):
    key = f"{task}_best_of_k"
    ranking = board[key]
    files = {
        Path(name).stem: name
        for name in archive.namelist()
        if name.startswith("data/" + key + "/") and name.endswith(".json")
    }
    assert len(files) == 14 and all(path in ranking for path in files.values())
    missing = sorted(
        Path(k).stem for k in ranking if k.endswith(".json") and k not in files.values()
    )
    assert missing == (["Qwen2.5-Math-RM-72B"] if task == "math" else [])
    names = sorted(files.keys() - {CONTROL}) + [CONTROL]
    assert len(names) == 14
    known = None
    chars = None
    raw = None
    outputs = {}
    metrics = {}
    for name in [FIRST] + [k for k in names if k != FIRST]:
        filename = files[name]
        buf = archive.read(filename)
        rows = loads(buf)
        ids = sorted(tag(r) for r in rows)
        if known is None:
            known = ids
            assert len(known) == (507 if task == "mbpp_plus" else 512)
        if known != ids:
            raise ValueError(
                f"{task}: differing coverage for {name}, {len(ids)} vs {len(known)}"
            )
        y, p, x, t, err = standardize(rows, known)
        if not outputs:
            labels, opponents = y, p
        if not (np.array_equal(y, labels) and np.array_equal(p, opponents)):
            raise ValueError(f"{task}: mismatched labels or pairs for {name}")
        if t:
            if raw is None:
                raw = t
                chars = np.array(
                    [[len(a) for a in doc] for _, doc in t], dtype=np.int32
                )
            if raw != t:
                raise ValueError(
                    f"{task}: differing prompt or response texts in {name}"
                )
        truth, ties = choices(labels, opponents, x)
        published = ranking[filename]["all"]["accuracy"]
        # A separate row-by-row implementation checks the vectorized scorer.
        literal = sum(
            bool((bool(y[i, j]) > bool(y[i, k])) == (x[i, j] > x[i, k]))
            for i, row in enumerate(opponents)
            for j, k in row
        )
        assert literal == int(truth.sum())
        delta = abs(float(truth.mean()) - published)
        if delta > TOL:
            raise ValueError(
                f"{task} {name}: recovered {truth.mean()}, published {published}"
            )
        metrics[name] = dict(
            digest=sha256(buf).hexdigest(),
            text=bool(t),
            pairs=truth.size,
            wins=int(truth.sum()),
            ties=int(ties.sum()),
            errors=int(err.sum()),
            error_rows=int(err.any(1).sum()),
            published=published,
            gap=delta,
        )
        outputs[name] = x
        del rows, buf, t
    assert raw and chars is not None
    repeated = sum(len(set(map(tuple, np.sort(row, axis=1)))) < 5 for row in opponents)
    group = {}
    cluster = np.array(
        [group.setdefault(" ".join(q.split()), len(group)) for q, _ in raw], int
    )
    raw_duplicates = sum(len(set(doc)) < 32 for _, doc in raw)
    meta = dict(
        task=task,
        n=len(known),
        files=metrics,
        missing=missing,
        models=names,
        repeated_pairs=repeated,
        shared_text_rows=raw_duplicates,
        prompts=len(group),
        generators=dict(Counter(k[1] for k in known)),
    )
    data = dict(
        y=labels,
        original=opponents,
        length=chars,
        groups=cluster,
        scores=np.stack([outputs[n] for n in names], axis=-1),
    )
    return data, meta


def cache(path, tasks=TASKS, download=False):
    root = Path(path)
    board = ensure(root, download)
    with zipfile.ZipFile(root / "data.zip") as archive:
        for task in tasks:
            data, meta = parse(archive, board, task)
            target = root / (task + ".npz")
            stamp = target.with_suffix(".json")
            if target.exists():
                with np.load(target, allow_pickle=False) as ready:
                    assert set(ready.files) == set(data)
                    for key in data:
                        assert np.array_equal(ready[key], data[key])
            else:
                np.savez(target, **data)
            meta.update(index=digest(target), program=digest(__file__))
            if stamp.exists():
                if json.loads(stamp.read_bytes()) != meta:
                    raise ValueError(
                        f"Stale cache for {task}. Rebuild in a new private directory."
                    )
            else:
                stamp.write_text(
                    json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n"
                )
            print(
                task,
                meta["n"],
                "verified",
                len(meta["files"]),
                "max difference",
                max(r["gap"] for r in meta["files"].values()),
                flush=True,
            )


def load(path, task):
    target = Path(path) / (task + ".npz")
    meta = json.loads(target.with_suffix(".json").read_bytes())
    assert (
        task == meta["task"]
        and meta["program"] == digest(__file__)
        and meta["index"] == digest(target)
    )
    with np.load(target, allow_pickle=False) as data:
        arrays = dict(data)
    assert arrays["scores"].shape == (meta["n"], 32, len(meta["models"]))
    return arrays, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    arg = parser.parse_args()
    os.umask(0o077)
    cache(arg.cache, arg.tasks, arg.download)
