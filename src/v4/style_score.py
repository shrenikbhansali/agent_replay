"""Native Skywork scalar scores. Shuffled inputs, six held-apart banks, restartable."""

import argparse
from itertools import chain
import os
import time
import numpy as np

from tiebench import save_json, load_json, sha256_file, git_head_sha, hx
from . import style_data as d, reward_models as rm, uf_network as net

WIDTH = 64
CAPACITY = 16384
TASKS = ("rmb", "ppe")


def setup(name, folder, positions, device="cuda:0", cache=None):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForSequenceClassification

    cfg = AutoConfig.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
    assert cfg.num_labels == 1 and cfg.pad_token_id is not None
    cfg.use_cache = False
    cfg._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = AutoModelForSequenceClassification.from_config(cfg, trust_remote_code=False)
    assert type(model).__name__ == cfg.architectures[0]
    stamp = rm.place(model, d.spec(name), positions, device, cache)
    return model, stamp


def folder(name, part):
    return d.STAGE / name / part


def scope(part):
    return ("rmb",) if part == "rmb" else tuple(d.ppe.TASKS)


def schedule(name, x, part):
    active = np.unique(np.concatenate([x[t].ravel() for t in scope(part)]))
    assert active.min() >= 0
    width = np.diff(x["offset"])
    capacity = max(CAPACITY, int(width[active].max()))
    batches = list(net.batches(active.tolist(), width, capacity, card=40))
    assert sorted(chain.from_iterable(batches)) == active.tolist()
    tops = np.linspace(0, len(batches) - 1, 32).astype(int)
    anchors = [batches[i][0] for i in tops]
    assert len(set(anchors)) == 32
    config = dict(
        model=name, suite=part, bank=sha256_file(d.lock(name)), subject=d.spec(name)["revision"],
        code=sha256_file(__file__), parser=sha256_file(d.__file__), weights=sha256_file(rm.__file__),
        capacity=capacity, batch_layout=hx(batches), batches=len(batches), unique=len(active),
        audit=hx(anchors), precision="bfloat16", attention="sdpa",
    )
    return active, batches, anchors, config


def pad(docs, ids, token):
    offsets = docs["offset"]
    lengths = offsets[np.array(ids) + 1] - offsets[ids]
    x = np.full((len(ids), lengths.max()), token, dtype=np.int64)
    for j, i in enumerate(ids):
        s = docs["tokens"][offsets[i]:offsets[i + 1]]
        assert len(s) and s[-1] != token
        x[j, :len(s)] = s
    return x, lengths


def score(model, docs, ids, native=False):
    import torch

    arr, length = pad(docs, list(ids), model.config.pad_token_id)
    device = next(model.parameters()).device
    v = torch.as_tensor(arr, device=device)
    if native:
        assert v.shape == (1, length[0])
        scores = model(input_ids=v, attention_mask=torch.ones_like(v), use_cache=False).logits
    else:
        # Right padding lies in the causal future of the selected token. Avoid constructing
        # a quadratic padding mask. Select each final real activation, even with internal pads.
        hidden = model.model(input_ids=v, use_cache=False).last_hidden_state
        end = hidden[torch.arange(len(v), device=device), torch.as_tensor(length-1, device=device)]
        scores = model.score(end)
    assert scores.shape == (len(ids), 1)
    values = scores.float().cpu().numpy()[:, 0]
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite scalar")
    return values


def chunks(cfg, batches):
    for i in range(0, len(batches), WIDTH):
        batch = batches[i:i + WIDTH]
        path = folder(cfg["model"], cfg["suite"]) / f"block_{i:05d}.npz"
        ids = list(chain.from_iterable(batch))
        yield i, path, batch, ids, hx([cfg, i, ids])


def unpack(path, ids, sig):
    with np.load(path, allow_pickle=False) as z:
        assert str(z["digest"]) == sig
        score = z["scores"]
        assert score.shape == (len(ids),) and np.isfinite(score).all()
        return score, str(z["job"])


def compare(a, b):
    delta = np.asarray(a, float) - np.asarray(b, float)
    assert len(delta) >= 24 and np.isfinite(delta).all()
    return dict(n=len(delta), abs_mean=float(abs(delta).mean()), peak=float(np.max(abs(delta))),
                close=int(np.sum(abs(delta) <= 0.05)), rmse=float(np.mean(delta ** 2)**0.5),
                correlation=float(np.corrcoef(a, b)[0, 1]))


def evidence(name, part, verify=False):
    x, _ = d.load(name)
    active, batches, anchors, cfg = schedule(name, x, part)
    root = folder(name, part)
    path = root / "complete.json"
    meta = load_json(path)
    assert meta["config"] == cfg and sha256_file(root / "scores.npy") == meta["scores"]
    assert meta["weights"]["verified"] == {
        k: v["sha256"] for k, v in d.spec(name)["files"].items() if k.endswith(".safetensors")}
    values = np.load(root / "scores.npy", allow_pickle=False)
    assert np.array_equal(np.flatnonzero(np.isfinite(values)), active)
    assert compare(values[anchors], meta["unbatched"]) == meta["agreement"]
    assert meta["agreement"]["correlation"] > 0.98
    if verify:
        jobs = set()
        for _, p, _, ids, signature in chunks(cfg, batches):
            y, job = unpack(p, ids, signature)
            assert np.array_equal(y, values[ids])
            jobs.add(job)
        assert sorted(jobs) == meta["jobs"]
        assert os.environ.get("SLURM_JOB_ID") not in jobs | {meta["end_job"]}
    info = {k: v for k, v in meta.items() if k != "unbatched"}
    info["completed"] = sha256_file(path)
    return {t: values[x[t]].astype(np.float64) for t in scope(part)}, info


def run(name, parts=TASKS):
    import torch

    folder0, positions = d.ready(name)
    x, bank = d.load(name)
    assert all(not bank["summary"][t]["missing"] for part in parts for t in scope(part))
    start = time.monotonic()
    model = None
    current = os.environ["SLURM_JOB_ID"]
    for part in parts:
        root = folder(name, part)
        root.mkdir(mode=0o700, exist_ok=True, parents=True)
        if (root / "complete.json").is_file():
            evidence(name, part)
            continue
        active, batches, anchors, cfg = schedule(name, x, part)
        print("enrolled", cfg, flush=True)
        if model is None:
            model, stamp = setup(name, folder0, positions)
            assert model.config.max_position_embeddings >= int(np.diff(x["offset"]).max())
        y = np.full(len(x["offset"]) - 1, np.nan, dtype=np.float32)
        assert int(x["tokens"].max()) < model.config.vocab_size
        jobs = set()
        with torch.inference_mode():
            external = np.concatenate([score(model, x, [i], True) for i in anchors])
            for i, path, seq, ids, sig in chunks(cfg, batches):
                if not path.exists():
                    results = np.concatenate([score(model, x, group) for group in seq])
                    stage = path.with_suffix(".stage.npz")
                    np.savez(stage, digest=sig, scores=results, job=current)
                    os.replace(stage, path)
                y[ids], job = unpack(path, ids, sig)
                jobs.add(job)
                print(name, part, i + len(seq), len(batches),
                      round(time.monotonic() - start, 2),
                      round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        assert np.array_equal(np.flatnonzero(np.isfinite(y)), active)
        agreement = compare(y[anchors], external)
        print("direct check", agreement, flush=True)
        assert agreement["correlation"] > 0.98
        np.save(root / "scores.stage.npy", y, allow_pickle=False)
        os.replace(root / "scores.stage.npy", root / "scores.npy")
        save_json(root / "complete.json", dict(
            config=cfg, weights=stamp, unbatched=external.tolist(), agreement=agreement,
            scores=sha256_file(root / "scores.npy"), jobs=sorted(jobs), end_job=current,
            elapsed=round(time.monotonic() - start, 2), commit=git_head_sha(),
            device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
        ), privacy_check=False)
        evidence(name, part)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=d.SUBJECTS)
    p.add_argument("--parts", choices=TASKS, nargs="+", default=TASKS)
    run(**vars(p.parse_args()))
