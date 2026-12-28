"""Pre-release test. Use the portable instructions to recover the original gradients' inputs."""

# ruff: noqa: E402
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import os
import sys

import numpy as np

import sources

HERE = sources.HERE
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiebench import load_json, model_path, hx, sha256_file
from v4 import (
    equation_bank as bank,
    once,
    path_pack,
    dual_prompts,
    path_values as p,
    RUN,
)


def mount(folder):
    for token, (name, _, _) in once.SRC.items():
        target = folder / "data" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(once.HOME / name)
    (folder / "data/gsmtrain.jsonl").symlink_to(bank.SOURCES["train"][0])
    (folder / "models").mkdir()
    (folder / "offers").mkdir()
    for m in p.READERS:
        (folder / "models" / m).symlink_to(model_path(m))
        root = bank.PRIVATE / (m + "_train")
        rec = load_json(root / "complete.json")
        source = root / (rec["job"] + ".json")
        assert sha256_file(source) == rec["file"]
        (folder / "offers" / (m + ".json")).symlink_to(source)


def compare(m, kind, copy):
    folder = Path(copy)
    sys.path.insert(0, str(folder))
    os.chdir(folder)
    import replicate as rep

    items = rep.questions()
    expected = load_json(once.BANK)
    assert hx(items) == expected["examples"]
    start = 174001 if kind == "mixed" else 178001
    rows, contract, queries, meta = rep.prepare(m, kind, "forkF", start, items)
    assert {k: y for k, y in expected["model"][m].items() if k != "parent"} == meta
    source = (
        path_pack.paths(m, "train")[0] if kind == "mixed" else dual_prompts.paths(m)[0]
    )
    portable = list(path_pack.decode(source))
    module = rep.mixed if kind == "mixed" else rep.paired
    reference = module.build(portable, start, "forkF")
    assert reference == (rows, contract)
    if kind == "mixed":
        grid, _ = module.census(module.tokenizers(p.READERS))
        new, _ = module.encode_grid(m, module.tokenizers([m])[m], grid)
    else:
        pairs, _ = module.paired(m)
        new = [list(x) for x in pairs]
    assert new == portable
    directory = once.PRIVATE if kind == "mixed" else dual_prompts.LOCAL / "fits"
    compared = 0
    for arm in module.ARMS:
        if arm == "base":
            continue
        for seed in module.SEEDS:
            with_seed, session = module.build(new, seed, arm)
            original = (
                load_json(path_pack.paths(m, "train")[1])["summary"]["seeds"][str(seed)]
                if kind == "mixed"
                else load_json(dual_prompts.paths(m)[1])["schedules"][str(seed)]
            )
            assert session == original
            assert sum(len(t) for x, t, w in with_seed) == sum(
                sum(w) for x, t, w in with_seed
            )
            base = directory / f"{m}_{arm}_{seed}"
            if not (base / "scores.npz").is_file():
                continue
            receipt = load_json(base / "complete.json")
            path = base / (receipt["job"] + ".json.gz")
            assert sha256_file(path) == receipt["saved"]
            with gzip.open(path, "rt") as f:
                dataset = json.load(f)
            scores = rep.score(items, queries, dataset["rows"], dataset["lp"])
            with np.load(base / "scores.npz", allow_pickle=False) as data:
                for t in once.TASKS:
                    x = data[t]
                    y = np.array(
                        [vals for k, vals in scores.items() if k.startswith(t + "-")]
                    )
                    np.testing.assert_array_equal(
                        y[:, : x.shape[-1]].reshape(x.shape), x
                    )
            compared += 1
    assert compared >= 2
    print(
        "Cohorts, tokenizer results, all policies and response grades agree.",
        m,
        kind,
        compared,
        flush=True,
    )
    return compared


def test(m, kind):
    blobs = sources.modules()
    blobs["replicate.py"] = (HERE / "replicate.py").read_bytes()
    signature = sha256(b"".join(blobs[k] for k in sorted(blobs))).hexdigest()
    parent = RUN / "calculation_release"
    parent.mkdir(exist_ok=True)
    prev = Path.cwd()
    with TemporaryDirectory(dir=parent) as temp:
        folder = Path(temp)
        for k, v in blobs.items():
            (folder / k).write_bytes(v)
        mount(folder)
        try:
            n = compare(m, kind, temp)
        finally:
            os.chdir(prev)
    out = parent / f"{m}_{kind}_{signature}_{n}.json"
    out.write_text(json.dumps(dict(kind=kind, model=m, grades=n, hash=signature)))
    print(out.name)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("writer", choices=p.READERS)
    parser.add_argument("recipe", choices=("mixed", "paired"))
    args = parser.parse_args()
    test(args.writer, args.recipe)
