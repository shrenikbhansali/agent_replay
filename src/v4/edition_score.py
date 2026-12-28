"""Fresh scoring of release-only and frozen full panels with context-checked letters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import monotonic

import numpy as np
from tiebench import git_head_sha, hx, load_json, save_json, sha256_file
from . import edition_data as d, swap_score as s, repeat_score as r

SEED = 552309
CAP = 12288


@contextmanager
def staged(name):
    """Verify every model shard. Keep large replicas inside this job's scratch."""
    spec = load_json(d.config(name))
    src = d.path(name)
    node = name in d.PAIRS["scale"]
    if node:
        assert os.environ.get("SLURM_JOB_ID")
    with tempfile.TemporaryDirectory(prefix="v4-weights-") as tmp:
        base = Path(tmp) if node else src
        if node:
            assert shutil.disk_usage(tmp).free > sum(
                v["bytes"] for v in spec["files"].values()
            ) + (2 << 30)

        def pin(item):
            k, v = item
            assert Path(k).name == k and k not in (".", "..")
            dst = base / k
            if node and (src / k).is_file():
                shutil.copyfile(src / k, dst)
            elif node:
                assert k.endswith(".safetensors")
                uri = "https://huggingface.co/{}/resolve/{}/{}".format(
                    spec["repo"], spec["revision"], k
                )
                subprocess.run(
                    [
                        "curl",
                        "-fLsS",
                        "--retry",
                        "3",
                        "--connect-timeout",
                        "12",
                        "--max-time",
                        "1500",
                        "-o",
                        str(dst),
                        uri,
                    ],
                    check=True,
                )
            assert dst.is_file() and dst.stat().st_size == v["bytes"], k
            assert sha256_file(dst) == v["sha256"], k

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(pin, spec["files"].items()))
        print("all weight hashes verified", name, flush=True)
        yield base


def prepare(arm, phase, task):
    auth = d.authority(arm, phase)
    name = d.prior_name(arm, phase)
    raw, meta = d.read(name, task)
    if phase == "prior":
        raw = d.parent.diagonal(raw)
    size = np.diff(raw["offset"])
    rank = np.argsort(size, kind="stable")
    j = len(rank)
    batches = []
    while j:
        batch = max(1, min(18, CAP // int(size[rank[j - 1]])))
        ids = rank[max(j - batch, 0) : j].tolist()
        batches.append(ids)
        j -= len(ids)
    assert sorted(i for b in batches for i in b) == list(range(len(rank)))
    sample = np.random.default_rng(SEED).choice(len(rank), 32, replace=False).tolist()
    plan = dict(
        name=name,
        arm=arm,
        phase=phase,
        task=task,
        mode=task,
        assignment_lock=auth,
        protocol=d.PROTOCOL,
        enrolled=sha256_file(d.manifest(name)),
        implementation=[
            sha256_file(p) for p in (__file__, s.__file__, r.__file__, d.__file__)
        ],
        schedule=hx(batches),
        sample=hx(sample),
        batches=len(batches),
        limit=CAP,
        choices=meta["continuation"]["ids"],
        length=len(rank),
    )
    return raw, plan, d.JOBS / arm / phase / task, batches, sample


def run(arm, phase, tasks):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    auth = d.authority(arm, phase)
    name = d.prior_name(arm, phase)
    assert len(tasks) == len(set(tasks)) and set(tasks) <= set(d.TASKS)
    assert not all((d.JOBS / arm / phase / t / "complete.json").exists() for t in tasks)
    assert sha256_file(d.PLAN) == d.PROTOCOL
    start = monotonic()
    torch.backends.cuda.enable_cudnn_sdp(False)
    with staged(name) as folder:
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            folder,
            device_map={"": 0},
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
        ).eval()
        print("ready", arm, phase, round(monotonic() - start, 1), flush=True)
        for task in tasks:
            x, plan, dest, batches, sample = prepare(arm, phase, task)
            assert auth == plan["assignment_lock"]
            assert (
                d.continuation(tok, name, [("test", "left", "right")])["ids"]
                == plan["choices"]
            )
            out = dest / "complete.json"
            if out.exists():
                assert load_json(out)["config"] == plan
                continue
            torch.cuda.reset_peak_memory_stats()
            t = monotonic()
            n = 0
            print(task, "batches", len(batches), len(x["tokens"]), flush=True)
            with torch.inference_mode():
                for f, groups, ids in s.chunks(dest, batches):
                    if f.exists():
                        s.opened(f, ids, plan)
                    else:
                        z = np.vstack(
                            [r.measure(model, tok, x, g, plan) for g in groups]
                        )
                        s.save(f, ids, z, plan)
                    n += len(ids)
                    print(task, n, round(monotonic() - t, 1), flush=True)
                q = dest / "anchors.npz"
                if not q.exists():
                    y = np.vstack(
                        [s.score(model, tok, x, [i], plan, True) for i in sample]
                    )
                    s.save(q, sample, y, plan)
            _, ok, meta, metrics = s.assemble(x, dest, plan, batches, sample)
            assert ok.all() and len(ok) in (507, 512)
            save_json(
                out,
                dict(
                    config=plan,
                    metrics=metrics,
                    job=os.environ["SLURM_JOB_ID"],
                    head=git_head_sha(),
                    peak=torch.cuda.max_memory_allocated(),
                    torch=torch.__version__,
                    transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(0),
                    seconds=monotonic() - t,
                    **meta,
                ),
            )
            print("completed", task, round(monotonic() - start, 1), flush=True)


def destination(arm, phase, task):
    return d.PUBLIC / arm / "checks" / f"{phase}_{task}.json"


def check(arm, phase, task, writing=False):
    x, plan, folder, batches, sample = prepare(arm, phase, task)
    f = folder / "complete.json"
    saved = load_json(f)
    assert saved["config"] == plan
    v, ok, meta, metrics = s.assemble(x, folder, plan, batches, sample)
    assert saved["metrics"] == metrics and all(saved[k] == m for k, m in meta.items())
    assert ok.all() and v.shape == (len(ok), 5, 1 if phase == "prior" else 5, 2)
    src = np.full(plan["length"], np.nan)
    for p, groups, ids in s.chunks(folder, batches):
        with np.load(p, allow_pickle=False) as a:
            ix = a["doc"]
            assert np.isnan(src[ix]).all()
            src[ix] = a["values"][:, 0] - a["values"][:, 1]
        for g in groups:
            tokens, mask, pos = r.padded(x, g, -1)
            for j, i in enumerate(g):
                expect = x["tokens"][x["offset"][i] : x["offset"][i + 1]]
                assert np.array_equal(tokens[j, mask[j] == 1], expect)
                assert np.array_equal(pos[j, -len(expect) :], np.arange(len(expect)))
    assert np.isfinite(src).all() and np.array_equal(v, src[x["ref"]])
    info = dict(
        config=plan,
        completion=sha256_file(f),
        metrics=metrics,
        anchors=meta["comparison"],
        jobs=meta["jobs"],
        producer=saved["job"],
        chunks=hx(meta["files"]),
    )
    path = destination(arm, phase, task)
    if writing and not path.exists():
        job = os.environ["SLURM_JOB_ID"]
        assert job != saved["job"] and job not in meta["jobs"]
        save_json(path, dict(**info, verifier=job))
    doc = load_json(path)
    witness = doc.pop("verifier")
    assert witness != saved["job"] and witness not in meta["jobs"] and doc == info
    print("verified", arm, phase, task, sha256_file(path))
    return v, sha256_file(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "check", "stage"])
    p.add_argument("arm", choices=d.PAIRS)
    p.add_argument("phase", choices=d.PHASES)
    p.add_argument("tasks", nargs="+", choices=d.TASKS)
    a = p.parse_args()
    if a.action == "run":
        run(a.arm, a.phase, a.tasks)
    elif a.action == "stage":
        with staged(d.prior_name(a.arm, a.phase)):
            pass
    else:
        for t in a.tasks:
            check(a.arm, a.phase, t, True)
