"""Teacher-force public Tülu checkpoints with pinned shards in job-local scratch."""

import argparse
import contextlib
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, git_head_sha

from . import tulu_data as bank
from . import uf_network as net
from .tulu_data import heads, LOCAL

CAP = 12288
CHUNK = 1024
ANCHORS = 24


def stage_one(folder, model, name):
    path = folder / name
    rec = model["files"][name]
    if rec["bytes"] < 10**7:
        original = heads.small(
            bank.STORAGE, next(k for k, v in heads.models().items() if v == model), name, False
        )
        shutil.copyfile(original, path)
    else:
        # Only the public, pinned source. No credentials, config, remote code or persistent cache.
        subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "2",
                "--connect-timeout",
                "20",
                "--speed-time",
                "90",
                "--speed-limit",
                "200000",
                "--max-time",
                "900",
                "--max-filesize",
                str(rec["bytes"]),
                "--output",
                str(path),
                heads.url(model, name),
            ],
            check=True,
        )
    if path.stat().st_size != rec["bytes"] or sha256_file(path) != rec["sha256"]:
        raise ValueError(f"Invalid staged {name}")


def verify(folder, m):
    files = set()
    for f in folder.iterdir():
        if f.name.endswith((".safetensors", ".bin", ".json", ".model", ".py")):
            files.add(f.name)
    if files != set(m["files"]):
        raise ValueError("Provide only pinned files")
    for name, r in m["files"].items():
        p = folder / name
        if p.stat().st_size != r["bytes"] or sha256_file(p) != r["sha256"]:
            raise ValueError(f"Invalid local {name}")


@contextlib.contextmanager
def staged(name, local=None):
    m = heads.models()[name]
    if local is not None:
        verify(local, m)
        yield local
        return
    # On ICE the job may stage a single model in ephemeral local storage. No
    # 26 GB shard copies under the permanent user quota.
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use a compute allocation or supply verified local shards")

    def stop(*_):
        raise SystemExit("Interrupted")

    signal.signal(signal.SIGTERM, stop)
    total = sum(e["bytes"] for e in m["files"].values())
    places = [Path(os.environ.get("TMPDIR", "/tmp")), Path("/tmp"), Path("/dev/shm")]
    tmp = next(
        (
            p
            for p in places
            if p.is_dir()
            and p.resolve().is_relative_to(("/tmp"))
            and shutil.disk_usage(p).free > total + 15 * 2**30
        ),
        None,
    )
    if tmp is None and places[-1].is_dir() and shutil.disk_usage(places[-1]).free > total + 20 * 2**30:
        tmp = places[-1]
    if tmp is None:
        raise RuntimeError("Insufficient job-local staging space")
    t = time.monotonic()
    with tempfile.TemporaryDirectory(dir=tmp, prefix="tulu-") as d:
        path = Path(d)
        for f in sorted(m["files"]):
            stage_one(path, m, f)
            print(name, f, round(time.monotonic() - t, 1), flush=True)
        yield path


def weight_digest(m):
    # Hash native bfloat16 bytes of the actual loaded projection.
    import torch

    weight = m.lm_head.weight.detach()
    if weight.dtype != torch.bfloat16 or tuple(weight.shape) != (heads.N, heads.D):
        raise ValueError("Unexpected output projection")
    h = hashlib.sha256()
    for x in weight.split(512):
        h.update(x.contiguous().view(torch.uint8).cpu().numpy().data)
    return h.hexdigest()


def model(name, local):
    import torch
    from transformers import LlamaForCausalLM

    with staged(name, local) as folder:
        m = LlamaForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            dtype=torch.bfloat16,
            weights_only=True,
            attn_implementation="sdpa",
            use_safetensors=heads.models()[name]["head"].endswith(".safetensors"),
        )
        m = m.to("cuda:0")
    m.eval()
    m.config.use_cache = False
    stamp = weight_digest(m)
    if stamp != heads.weights(bank.STORAGE, name, False)["sha256"]:
        raise ValueError("Output parameters disagree with the separate matrix audit")
    return m, stamp


def batch(m, table, prefix, sizes):
    """Return summed text log probability excluding EOS, then EOS separately."""
    import torch
    import torch.nn.functional as F

    ids = torch.as_tensor(table, dtype=torch.long, device=m.device)
    h = m.model(input_ids=ids, use_cache=False).last_hidden_state
    y = torch.cat([ids[i, q:n] for i, (q, n) in enumerate(zip(prefix, sizes, strict=True))])
    z = torch.cat([h[i, q - 1 : n - 1] for i, (q, n) in enumerate(zip(prefix, sizes, strict=True))])
    losses = []
    for x, a in zip(z.split(CHUNK), y.split(CHUNK), strict=True):
        losses.append(-F.cross_entropy(m.lm_head(x).float(), a, reduction="none"))
    parts = torch.cat(losses).split((sizes - prefix).tolist())
    return torch.stack([torch.stack([s[:-1].sum(), s[-1]]) for s in parts])


def anchor(m, row, prefix, size):
    """Independent, single, unpadded full forward with a different scoring path."""
    import torch

    ids = torch.as_tensor(row[:size], device=m.device, dtype=torch.long).view(1, -1)
    logits = m(input_ids=ids, use_cache=False).logits[0, prefix - 1 : -1].float()
    z = torch.log_softmax(logits, -1).gather(1, ids[0, prefix:, None]).squeeze(1)
    return torch.stack((z[:-1].sum(), z[-1])).cpu().numpy()


def schedule(data):
    lens = np.diff(data["offset"])
    return list(net.batches(range(len(lens)), lens, CAP, card=32))


def spec(name, phases):
    return dict(
        subject=name,
        model=heads.models()[name]["revision"],
        enrollment=sha256_file(bank.LOCK),
        source=sha256_file(__file__),
        batch_source=sha256_file(net.__file__),
        schedule=hx(phases),
        cap=CAP,
        chunk=CHUNK,
    )


def score(name, local=None):
    import torch
    import transformers

    folder = LOCAL / name
    data, _, cfg = bank.load(False)
    phases = schedule(data)
    tag = spec(name, phases)
    if (folder / "checked.json").is_file():
        print(load(name, data)[1]["elapsed"])
        return
    folder.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    m, stamp = model(name, local)
    start = time.monotonic()
    n = cfg["stats"]["docs"]
    scores = np.zeros((n, 2), np.float32)
    done = np.zeros(n, int)
    anchors = set(np.linspace(0, len(phases) - 1, ANCHORS).astype(int))
    checks = []
    with torch.inference_mode():
        for j, group in enumerate(phases):
            table, prefix, size = net.examples(data, np.asarray(group), 0)
            result = batch(m, table, prefix, size).cpu().numpy()
            scores[group] = result
            done[group] += 1
            if j in anchors:
                z = anchor(m, table[0], prefix[0], size[0])
                counts = np.array([size[0] - prefix[0] - 1, 1])
                checks.append([int(group[0]), *z.tolist(), *np.abs((result[0] - z) / counts).tolist()])
            if j % 200 == 0:
                print(name, j, len(phases), round(time.monotonic() - start, 1), flush=True)
    assert np.all(done == 1) and np.all(np.isfinite(scores)) and np.max(scores) <= 1e-5
    paths = folder / "scores.npy"
    np.save(paths, scores, allow_pickle=False)
    meta = dict(
        spec=tag,
        head=stamp,
        source=git_head_sha(),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        checks=checks,
        elapsed=time.monotonic() - start,
        staged=start - t,
        digest=sha256_file(paths),
        docs=n,
    )
    save_json(folder / "complete.json", meta, overwrite=True)
    load(name, data, allow=True)
    save_json(folder / "checked.json", dict(complete=sha256_file(folder / "complete.json")))
    print(name, meta["elapsed"], flush=True)


def load(name, data, allow=False):
    folder = LOCAL / name
    record = folder / "complete.json"
    if not allow:
        assert sha256_file(record) == load_json(folder / "checked.json")["complete"]
    r = load_json(record)
    phases = schedule(data)
    assert r["spec"] == spec(name, phases)
    path = folder / "scores.npy"
    assert sha256_file(path) == r["digest"]
    scores = np.load(path, allow_pickle=False)
    assert scores.shape == (r["docs"], 2) and r["docs"] == len(data["q"])
    assert np.isfinite(scores).all() and np.max(scores) <= 1e-5
    assert r["head"] == load_json(heads.location(bank.STORAGE, name)[1])["sha256"]
    assert len(r["checks"]) == min(ANCHORS, len(phases))
    check = np.array(r["checks"])
    assert np.abs(check[:, 3]).max() < 0.05 and np.abs(check[:, 4]).max() < 0.30
    return scores, r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=bank.MODELS)
    p.add_argument("--local", type=Path)
    opt = p.parse_args()
    score(opt.model, opt.local)
