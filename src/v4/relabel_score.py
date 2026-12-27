"""Verify and score three published Mistral checkpoints on exactly the same continuations."""

import argparse
import os
import signal
import time

import numpy as np
from tiebench import hx, sha256_file, load_json, save_json
from . import reward_models as weights, relabel_data as bank, uf_network as net

SIZE = 128
PRECISIONS = ("fp16", "fp32")


def catalog(key):
    info = bank.manifest()[key]
    files = {
        k: dict(bytes=v["size"], sha256=v["sha256"])
        for k, v in info["artifacts"].items()
        if k.endswith(".safetensors")
    }
    spec = dict(model=info["repo"], revision=info["revision"], files=files)
    mapping = load_json(bank.get(key, "model.safetensors.index.json"))["weight_map"]
    assert len(mapping) == 291 and set(mapping.values()) == set(files)
    return spec, mapping


def install(m, shard, expected, dtype, device):
    import torch
    from safetensors import safe_open

    with safe_open(shard, framework="pt", device="cpu") as f:
        assert set(f.keys()) == set(expected)
        peak = 0.0
        stored = set()
        for name in f.keys():
            p, key = name.rsplit(".", 1)
            parent = m.get_submodule(p)
            old = getattr(parent, key)
            val = f.get_tensor(name)
            assert old.is_meta and old.shape == val.shape
            assert val.dtype in (torch.float16, torch.bfloat16, torch.float32)
            stored.add(str(val.dtype))
            new = val.to(device=device, dtype=dtype)
            err = (
                (new.float() - val.to(device=device, dtype=torch.float32))
                .abs()
                .max()
                .item()
            )
            assert np.isfinite(err) and err <= 2**-25
            peak = max(peak, err)
            parent.register_parameter(key, torch.nn.Parameter(new, requires_grad=False))
    return dict(stored=sorted(stored), maximum=peak)


def load(key, precision):
    import torch
    from accelerate import init_empty_weights
    from transformers import MistralConfig, MistralForCausalLM

    spec, mapping = catalog(key)
    cfg = MistralConfig.from_json_file(str(bank.get(key, "config.json")))
    assert cfg.architectures == ["MistralForCausalLM"] and cfg.vocab_size == 32002
    assert cfg.hidden_size == 4096 and cfg.num_hidden_layers == 32
    assert (
        cfg.sliding_window >= 1536
        and cfg.rope_theta == 10000.0
        and cfg.rms_norm_eps == 1e-5
    )
    cfg.use_cache = False
    cfg._attn_implementation = "sdpa"
    dtype = torch.float16 if precision == "fp16" else torch.float32
    with init_empty_weights(include_buffers=False):
        model = MistralForCausalLM(cfg)
    hashes = {}
    begin = time.monotonic()
    for f, rec in sorted(spec["files"].items()):
        with weights.source(spec, f) as path:
            values = install(
                model, path, [k for k, v in mapping.items() if v == f], dtype, "cuda:0"
            )
            hashes[f] = dict(sha=rec["sha256"], conversion=values)
            print("verified", f, round(time.monotonic() - begin, 3), flush=True)
    assert not any(p.is_meta or p.dtype != dtype for p in model.parameters())
    model.to("cuda:0").eval()
    return model, hashes


def padded(a, ids):
    n = np.diff(a["offset"])[ids]
    q = a["q"][ids]
    end = a["end"][ids]
    assert (q <= end).all() and (q < n).all() and (end <= n).all()
    data = np.zeros((len(ids), int(n.max())), np.int64)
    for j, i in enumerate(ids):
        lo = a["offset"][i]
        data[j, : n[j]] = a["tokens"][lo : lo + n[j]]
    return data, n, q, end


def forwards(model, packed):
    import torch

    data, n, q, end = (
        torch.as_tensor(v, device=model.device, dtype=torch.long) for v in packed
    )
    loc = torch.arange(data.shape[1], device=model.device)[None, :]
    present = loc < n[:, None]
    pred = model(input_ids=data, attention_mask=present.long(), use_cache=False).logits
    assert pred.shape[:2] == data.shape
    z = torch.log_softmax(pred[:, :-1].float(), dim=-1)
    y = z.gather(2, data[:, 1:, None]).squeeze(2).double()
    scored = (loc[:, 1:] >= q[:, None]) & present[:, 1:]
    body = scored & (loc[:, 1:] < end[:, None])
    return torch.stack(
        [y.masked_fill(~mask, 0.0).sum(1) for mask in (scored, body)], dim=-1
    )


def anchor(model, a, i):
    import torch

    seq, n, q, end = padded(a, [i])
    x = torch.tensor(seq, dtype=torch.long, device=model.device)
    logits = model(input_ids=x, use_cache=False).logits[0, q[0] - 1 : -1].float()
    gold = x[0, q[0] :]
    loss = torch.nn.functional.cross_entropy(logits, gold, reduction="none")
    return [-loss.double().sum().item(), -loss[: end[0] - q[0]].double().sum().item()]


def setup(key, a, precision):
    assert key in bank.MODELS and precision in PRECISIONS
    width = np.diff(a["offset"])
    groups = list(
        net.batches(
            range(len(width)), width, 12288 if precision == "fp16" else 8192, card=32
        )
    )
    assert sorted(sum_lists(groups)) == list(range(len(width)))
    checks = np.linspace(0, len(width) - 1, 48).astype(int).tolist()
    assert len(set(checks)) == 48
    cfg = dict(
        key=key,
        precision=precision,
        layout=hx(groups),
        anchors=checks,
        bank=sha256_file(bank.LOCK),
        program=sha256_file(__file__),
        weights=sha256_file(weights.__file__),
        network=sha256_file(net.__file__),
        models=bank.SHA,
        protocol=bank.PROTOCOL,
    )
    return bank.LOCAL / precision / key, groups, cfg


def sum_lists(groups):
    return [i for batch in groups for i in batch]


def numerical(scores, reference, anchors):
    err = np.abs(scores[anchors] - np.asarray(reference, float))
    assert err.shape == (48, 2) and np.isfinite(err).all()
    return dict(
        maximum=err.max(0).tolist(),
        mean=err.mean(0).tolist(),
        accepted=bool(err.max() < 0.5 and err.mean(0).max() < 0.06),
    )


def block(home, cfg, j, seq):
    signature = hx([cfg, j, seq])
    path = home / ("batch-" + signature + ".npz")
    return signature, path


def load_block(key, path, n):
    with np.load(path, allow_pickle=False) as f:
        assert str(f["signature"]) == key
        votes = f["scores"]
        job = str(f["job"])
    assert votes.shape == (n, 2) and np.isfinite(votes).all()
    assert votes.max() <= 1e-7 and (votes[:, 0] <= votes[:, 1] + 1.0e-7).all()
    return votes, job


def read(key, a, precision, independent=True):
    home, groups, cfg = setup(key, a, precision)
    raw = load_json(home / "complete.json")
    assert raw["config"] == cfg and raw["scores"] == sha256_file(home / "scores.npy")
    spec, _ = catalog(key)
    assert set(raw["files"]) == set(spec["files"])
    for f, rec in raw["files"].items():
        assert (
            spec["files"][f]["sha256"] == rec["sha"]
            and rec["conversion"]["maximum"] <= 2**-25
        )
    z = np.load(home / "scores.npy", allow_pickle=False)
    jobs = set()
    for j in range(0, len(groups), SIZE):
        seq = groups[j : j + SIZE]
        ids = sum_lists(seq)
        votes, job = load_block(*block(home, cfg, j, seq), len(ids))
        np.testing.assert_array_equal(votes, z[ids])
        jobs.add(job)
    assert sorted(jobs) == raw["jobs"] and z.shape == (len(a["q"]), 2)
    if independent:
        assert os.environ["SLURM_JOB_ID"] not in jobs | {raw["final"]}
    test = numerical(z, raw["anchors"], cfg["anchors"])
    assert test == raw["test"] and test["accepted"], test
    return z, dict(
        precision=precision,
        receipt=sha256_file(home / "complete.json"),
        scores=raw["scores"],
        test=test,
        files=raw["files"],
        jobs=sorted(jobs),
    )


def run(key, precision):
    import torch

    def interrupted(*_):
        raise SystemExit("interrupted")

    signal.signal(signal.SIGTERM, interrupted)
    a = bank.read()
    home, groups, cfg = setup(key, a, precision)
    home.mkdir(parents=True, exist_ok=True)
    if (home / "complete.json").exists():
        read(key, a, precision, False)
        return
    job = os.environ["SLURM_JOB_ID"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, files = load(key, precision)
    begin = time.monotonic()
    with torch.inference_mode():
        refs = [anchor(net, a, i) for i in cfg["anchors"]]
        scores = np.empty((len(a["q"]), 2))
        jobs = set()
        for j in range(0, len(groups), SIZE):
            seq = groups[j : j + SIZE]
            ids = sum_lists(seq)
            sig, path = block(home, cfg, j, seq)
            if not path.is_file():
                out = np.concatenate(
                    [forwards(net, padded(a, ix)).cpu().numpy() for ix in seq]
                )
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, scores=out, signature=sig, job=job)
                os.replace(tmp, path)
            z, source = load_block(sig, path, len(ids))
            jobs.add(source)
            scores[ids] = z
            print(
                key,
                precision,
                j + len(seq),
                len(groups),
                round(time.monotonic() - begin, 1),
                flush=True,
            )
    quality = numerical(scores, refs, cfg["anchors"])
    tmp = home / "scores.tmp.npy"
    np.save(tmp, scores, allow_pickle=False)
    os.replace(tmp, home / "scores.npy")
    save_json(
        home / "complete.json",
        dict(
            config=cfg,
            files=files,
            anchors=refs,
            test=quality,
            scores=sha256_file(home / "scores.npy"),
            jobs=sorted(jobs),
            final=job,
        ),
    )
    print(key, quality, flush=True)
    assert quality["accepted"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=bank.MODELS)
    p.add_argument("--precision", choices=PRECISIONS, default="fp16")
    run(**vars(p.parse_args()))
