"""Load one public RM or PPO checkpoint a shard at a time on an ICE allocation."""

from contextlib import contextmanager
from pathlib import Path
import os
import shutil
import signal
import subprocess
import tempfile
import time

from tiebench import load_json, sha256_file
from . import ROOT, RUN, REPORT, tulu_data as data

LOCK = ROOT / "prereg/v4_reward.md"
FILES = ROOT / "prereg/v4_reward.json"
DIGEST = "2f9744ed2a30de316d8cdaf57e42be7e6fda534fae88eb45b25710f667edc3fb"
SOURCES = "f162847846b072e2c87c855d6445b6f536785e834580e993b176fb03c9813cf0"
BANK = "52461d50bd00ce3c56bdce6d2787f36bc72897f3a78dea86ec6714d56006dc1d"
TOKENIZER = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"
LOCAL = RUN / "reward"
OUT = REPORT / "reward"
RM = ("rm13", "uf13", "rm70", "uf70")
PPO = ("ppo13", "ppouf13", "ppo70", "ppouf70")
NAMES = RM + PPO


def manifest():
    assert sha256_file(LOCK) == DIGEST and sha256_file(FILES) == SOURCES
    assert sha256_file(data.LOCK) == BANK
    models = load_json(FILES)
    assert set(models) == set(NAMES)
    for name, d in models.items():
        assert d["architecture"] == (
            "LlamaForSequenceClassification" if name in RM else "LlamaForCausalLM"
        )
        assert d["files"]["tokenizer.model"]["sha256"] == TOKENIZER
    return models


def index(spec):
    (f,) = [k for k in spec["files"] if k.endswith(".index.json")]
    return f


def validate_shards(spec, mapping):
    parts = set(spec["files"]) - {"config.json", "tokenizer.model", index(spec)}
    if set(mapping.values()) != parts or not all(k.endswith((".bin", ".safetensors")) for k in parts):
        raise ValueError("Incomplete shard map")
    return sorted(parts)


def check(path, record):
    if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
        raise ValueError(f"Pinned file mismatch {path.name}")


@contextmanager
def source(spec, name, cache=None):
    """Never load downloaded Python code, archive paths, or an unverified tensor file."""
    assert name in spec["files"] and Path(name).name == name
    rec = spec["files"][name]
    if cache is not None:
        path = Path(cache) / name
        check(path, rec)
        yield path
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Stage shards in a Slurm allocation")
    places = (Path(os.environ.get("TMPDIR", "/tmp")), Path("/tmp"), Path("/dev/shm"))
    tmp = next(
        (
            p
            for p in places
            if p.is_dir()
            and any(p.resolve().is_relative_to(s) for s in ("/tmp", "/dev/shm"))
            and shutil.disk_usage(p).free > rec["bytes"] + 8 * 2**30
        ),
        None,
    )
    if tmp is None:
        raise RuntimeError("No job-local shard space")
    with tempfile.TemporaryDirectory(prefix="rm-", dir=tmp) as t:
        path = Path(t) / name
        url = "https://huggingface.co/" + spec["model"] + "/resolve/" + spec["revision"] + "/" + name
        subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "3",
                "--connect-timeout",
                "24",
                "--max-time",
                "980",
                "--speed-time",
                "100",
                "--speed-limit",
                "200000",
                "--max-filesize",
                str(rec["bytes"]),
                "--output",
                str(path),
                url,
            ],
            check=True,
        )
        check(path, rec)
        yield path


def attach(model, name, v, device):
    import torch

    if name.endswith(".rotary_emb.inv_freq"):
        # The old serialized buffers are no longer model parameters. Require
        # consistency with the configuration from which HF builds RoPE.
        target = model.model.rotary_emb.inv_freq.detach().cpu().float()
        torch.testing.assert_close(v.float(), target, rtol=0.005, atol=1e-7)
        return False
    module, k = name.rsplit(".", 1)
    m = model.get_submodule(module)
    p = m.get_parameter(k)
    if not p.is_meta or p.shape != v.shape or v.dtype != torch.bfloat16:
        raise ValueError(f"Inconsistent parameter {name} {v.shape} {v.dtype}")
    m.register_parameter(k, torch.nn.Parameter(v.to(device), requires_grad=False))
    return True


def instantiate(config, reward):
    from accelerate import init_empty_weights
    from transformers import LlamaForCausalLM, LlamaForSequenceClassification

    config.use_cache = False
    # Masking is explicit. Unpadded native scalar checks score the actual final token.
    config.pad_token_id = None
    config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        return (LlamaForSequenceClassification if reward else LlamaForCausalLM)(config)


def place(model, spec, positions, device, cache=None):
    import torch
    from safetensors.torch import load_file

    stamps = {}
    ignored = 0
    start = time.monotonic()
    for f in validate_shards(spec, positions):
        with source(spec, f, cache) as path:
            tensors = (
                load_file(str(path), device="cpu")
                if f.endswith(".safetensors")
                else torch.load(path, map_location="cpu", weights_only=True)
            )
            if set(tensors) != {k for k, value in positions.items() if value == f}:
                raise ValueError("Index disagrees with shard")
            for k, v in tensors.items():
                ignored += int(not attach(model, k, v, device))
            del tensors, v
            stamps[f] = spec["files"][f]["sha256"]
            print(f, "verified", round(time.monotonic() - start, 2), flush=True)
    assert not any(p.is_meta for p in model.parameters())
    assert ignored in (0, model.config.num_hidden_layers)
    model.to(device).eval()
    return dict(verified=stamps, obsolete_buffers=ignored)


def network(name, cache=None, device="cuda:0"):
    from transformers import LlamaConfig

    spec = manifest()[name]

    def stop(*_):
        raise SystemExit("Interrupted")

    signal.signal(signal.SIGTERM, stop)
    with source(spec, "config.json", cache) as path:
        config = LlamaConfig.from_json_file(path)
    assert config.architectures == [spec["architecture"]] and config.vocab_size == 32000
    if name in RM:
        assert config.num_labels == 1
    with source(spec, index(spec), cache) as path:
        positions = load_json(path)["weight_map"]
    if sha256_file(data.heads.small(data.STORAGE, "base", "tokenizer.model", False)) != TOKENIZER:
        raise ValueError("Wrong tokenizer in existing data bank")
    model = instantiate(config, name in RM)
    record = place(model, spec, positions, device, cache)
    return model, record
