"""Train directly from the anonymous package and verify in separate CPU jobs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import math
import json
import os
import sys
import subprocess

import numpy as np
from tiebench import ROOT, git_head_sha, sha256_file, save_json, load_json

STUDY = ROOT / "prereg/v4_wild_factorial.md"
ARCHIVE = ROOT / "paper/branch/lists.zip"
CACHE = ROOT / ".bench/oral/wild/sample.json"
PUBLIC = ROOT / "results/v4/wild_factorial"
LOCAL = ROOT / "runs/v4/wild_factorial"
SCRIPTS = ROOT / "models"
READERS = ("o37", "qwen3")
SEEDS = tuple(range(162101, 162104))
NEW = ("Restore", "Whole", "Shared")
PINS = {
    "o37_162101": "3a961f6053f28622c34b19e272dfa7754dd83b3b4a7705d12309821effb9b610",
    "o37_162102": "34da24d96a7cb1dcdefa407d4aa563b0bd46230d0327bb334689e1dbba29b7ad",
    "o37_162103": "215ce6c8ece12f335b8f59ed9f911d652e8765d17bb18ce5a665131f73b9a492",
    "qwen3_162101": "eb6bf97603a4a21a72547520006ce4525859c73c71b8d9240f5b9dc75c0f6c40",
    "qwen3_162102": "fb1bd56b86718ba23cbab8992d46eb9e31e5b44aea420028c2df7e7aa81e2c8d",
    "qwen3_162103": "347d7fbd683f1346bfa9ca1b70536332889108e53f6d352f1838d01f449e980d",
}


def lock():
    result = {
        k: sha256_file(p)
        for k, p in dict(
            archive=ARCHIVE, protocol=STUDY, sample=CACHE, runner=Path(__file__)
        ).items()
    }
    assert (
        result["archive"]
        == "39edb9ff33215c2828a84b72ecba1ecc1c613d097920aa87844efe7993483f5c"
    )
    assert (
        result["protocol"]
        == "1fa82f8d64cf1593961aeafe7c7b80bb7a885e1360faa4fd491554748eca5b1a"
    )
    assert (
        result["sample"]
        == "e4a6daf49f18ba0b4be685910f54bfab2649e1ff2d34eb8ba114bcc8cb833799"
    )
    return result


def execute(path, reader, *args, gpu=False):
    lock()
    with ZipFile(ARCHIVE) as z:
        assert all(Path(k).name == k for k in z.namelist())
        z.extractall(path)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=path, check=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = env["PYTHONPATH"].split(os.pathsep)[0]
    env.update(
        {
            k: "1"
            for k in (
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "RAYON_NUM_THREADS",
            )
        }
    )
    if not gpu:
        env["USE_TORCH"] = "0"
    subprocess.run(
        [sys.executable, "writer.py", CACHE, reader, *map(str, args)],
        cwd=path,
        check=True,
        env=env,
    )


def prepared(reader, seed):
    tag = f"{reader}_{seed}"
    path = PUBLIC / "enrolled" / f"{tag}.json"
    assert sha256_file(path) == PINS[tag]
    return path


def folder(reader, arm, seed):
    assert reader in READERS and seed in SEEDS and arm in NEW
    tag = f"{reader}_{arm}_{seed}"
    return LOCAL / tag, tag, PUBLIC / "checks" / f"{tag}.json"


def run(reader, arm, seed):
    base, tag, _ = folder(reader, arm, seed)
    start = lock()
    protocol = prepared(reader, seed)
    job = os.environ["SLURM_JOB_ID"]
    dest = base / job
    assert not (base / "complete.json").exists() and job.isdecimal()
    head = git_head_sha()
    with TemporaryDirectory() as tmp:
        execute(
            tmp,
            reader,
            "score",
            SCRIPTS,
            dest,
            arm,
            seed,
            "--enrolled",
            protocol,
            "--save",
            gpu=True,
        )
    assert lock() == start and prepared(reader, seed) == protocol
    info = load_json(dest / (tag + ".json"))
    rec = dict(
        job=job,
        head=head,
        lock=start,
        trace=sha256_file(dest / (tag + ".local.json")),
        stats=sha256_file(dest / (tag + ".json")),
        arrays=sha256_file(dest / (tag + ".npz")),
    )
    assert info["digest"] == rec["trace"]
    save_json(base / "complete.json", rec)
    print("sealed", tag, info["generated"], info["elapsed"], flush=True)


def material(reader, arm, seed):
    base, tag, _ = folder(reader, arm, seed)
    rec = load_json(base / "complete.json")
    assert rec["lock"] == lock() and rec["job"].isdecimal()
    dest = base / rec["job"]
    for s, key in [(".local.json", "trace"), (".json", "stats"), (".npz", "arrays")]:
        assert sha256_file(dest / (tag + s)) == rec[key]
    return dest, rec


def check(reader, arm, seed, write):
    from transformers import AutoTokenizer
    from . import wild_run as w, wild_bank

    base, tag, path = folder(reader, arm, seed)
    dest, rec = material(reader, arm, seed)
    job = os.environ["SLURM_JOB_ID"]
    assert job != rec["job"]
    info = load_json(dest / (tag + ".json"))
    assert info["config"] == dict(
        reader=reader,
        seed=seed,
        arm=arm,
        probe=False,
        limit=8192,
        cap=1536,
        budget=63500,
        batch=32,
    )
    fit = info["train"]
    assert fit["contract"] == load_json(prepared(reader, seed))
    assert fit["initial"] != fit["final"] and len(fit["losses"]) == 512
    assert all(math.isfinite(x) and x >= 0 for x in fit["losses"])
    tok = AutoTokenizer.from_pretrained(SCRIPTS / reader, local_files_only=True)
    _, enc, order, mapping = w.resolve(info["config"], tok)
    assert all(info[k] == mapping[k] for k in ("encodings", "ordering", "unique"))
    saved = dest / (tag + ".local.json")
    raw = json.loads(saved.read_bytes())
    assert info["generated"] == sum(x["n_out"] for x in raw)
    assert info["digest"] == rec["trace"]
    for i, (x, p) in enumerate(zip(raw, enc, strict=True)):
        assert x["id"] == i and x["n_in"] == len(p)
        assert isinstance(x["raw"], str) and 1 <= x["n_out"] <= 1536
        assert x["ended"] or x["n_out"] == 1536
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        execute(tmp, reader, "score", SCRIPTS, out, arm, seed, "--read", saved)
        with np.load(dest / (tag + ".npz"), allow_pickle=False) as a, np.load(
            out / (tag + ".npz"), allow_pickle=False
        ) as b:
            assert set(a) == set(b)
            assert all(np.array_equal(a[k], b[k]) for k in a)
            from .report_derivations import scores

            z = scores(wild_bank.load()[1], raw, order)
            assert set(z) == set(a) - {"metadata"} and all(
                np.array_equal(a[k], z[k]) for k in z
            )
    card = {k: v for k, v in info.items() if k != "train"}
    card.update(
        rec,
        initial=fit["initial"],
        final=fit["final"],
        training_seconds=fit["training_seconds"],
        enrollment=sha256_file(prepared(reader, seed)),
        capped=sum(not r["ended"] for r in raw),
        empty=sum(not r["raw"] for r in raw),
    )
    if write:
        save_json(path, dict(card, verifier=job))
    else:
        old = load_json(path)
        assert old.pop("verifier") != rec["job"] and old == card
    print("checked", tag, len(raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run", "check", "read"])
    p.add_argument("reader", choices=READERS)
    p.add_argument("arm", choices=NEW)
    p.add_argument("seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.action == "run":
        run(a.reader, a.arm, a.seed)
    else:
        check(a.reader, a.arm, a.seed, a.action == "check")
