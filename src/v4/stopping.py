"""Independent stopping decisions on a writer's nonterminal path.

Each batch records the native greedy stop before hiding terminal IDs. A second full
forward pass scores every reachable prefix for either policy under fixed tokens.
Only digests, device information and checks ever leave the private run folder.
"""

import argparse
import gc
import json
import os
import time

import numpy as np
from tiebench import hx, sha256_file, load_json, save_json
from . import stopping_data as d, rb2_score as model_api, uf_free as free, uf_dpo, uf_network
from . import tulu_score

MODES = ("full", "short", "balance", "base", "public")
POLICIES = ("min", "higher", "base", "help", "mean")


def paired(label):
    if label in ("min", "higher"):
        return (label, "min" if label == "higher" else "higher")
    return (label,)


def positions(tokens, stop):
    mask = np.isin(tokens, stop)
    return np.where(mask.any(1), mask.argmax(1), tokens.shape[1]).astype(np.int32)


def trim_path(row, width, cfg):
    return free.trim(row, cfg["stop"], cfg["pad"], width)


class Capture:
    """Record raw next-token argmax without a device synchronization at every step."""

    def __init__(self, stop):
        self.stop = stop
        self.ids = []
        self.finite = []

    def __call__(self, input_ids, scores):
        import torch

        self.ids.append(scores.argmax(dim=-1))
        self.finite.append(torch.isfinite(scores).all())
        scores.index_fill_(1, self.stop, -torch.inf)
        return scores


def generate(model, cfg, docs, cap, check=False):
    import torch
    from transformers import GenerationConfig, LogitsProcessorList

    a, m = free.pack(docs, cfg["pad"])
    dev = model.device
    inp = torch.as_tensor(a, device=dev)
    stop = torch.tensor(cfg["stop"], device=dev, dtype=torch.long)
    capture = Capture(stop)
    h = GenerationConfig(
        max_new_tokens=cap,
        use_cache=True,
        do_sample=False,
        num_beams=1,
        eos_token_id=cfg["stop"],
        pad_token_id=cfg["pad"],
        bos_token_id=model.config.bos_token_id,
    )
    opts = dict(
        input_ids=inp,
        attention_mask=torch.as_tensor(m, device=dev),
        generation_config=h,
        use_model_defaults=False,
    )
    with torch.inference_mode():
        y = model.generate(**opts, logits_processor=LogitsProcessorList([capture]))
        assert len(capture.ids) == cap and torch.stack(capture.finite).all()
        assert y.shape == (len(docs), inp.shape[1] + cap) and torch.equal(y[:, : inp.shape[1]], inp)
        raw = torch.stack(capture.ids, dim=1).cpu().numpy()
        vec = y[:, inp.shape[1] :].cpu().numpy()
        observed = positions(raw, cfg["stop"])
        in_path = np.arange(cap)[None, :] < observed[:, None]
        assert not np.isin(vec, cfg["stop"]).any()
        assert np.array_equal(raw[in_path], vec[in_path])
        direct = np.full(len(vec), -1, np.int32)
        if check:
            other = model.generate(**opts)[:, inp.shape[1] :].cpu().tolist()
            assert len(other) == len(docs)
            for k, row in enumerate(other):
                given = trim_path(row, cap, cfg)
                # Natural truncation includes the first EOS, if the model emits one.
                direct[k] = int(given == raw[k, : min(int(observed[k]) + 1, cap)].tolist())
    return vec.astype(np.int32), observed, direct


def score(model, stop, pad, docs, paths):
    """Logit at prefix length-1 is the decision before emitting that position."""
    import torch

    n, cap = paths.shape
    sizes = np.array([len(p) + cap - 1 for p in docs], dtype=int)
    out = np.full(n, -1, np.int32)
    for sub in uf_network.batches(range(n), sizes, capacity=8192, card=16):
        width = max(sizes[sub])
        a = np.full((len(sub), width), pad, dtype=np.int64)
        for j, k in enumerate(sub):
            end = len(docs[k])
            a[j, :end] = docs[k]
            a[j, end : sizes[k]] = paths[k, : cap - 1]
        mask = np.arange(width)[None, :] < sizes[sub, None]
        with torch.inference_mode():
            x = torch.as_tensor(a, device=model.device)
            att = torch.as_tensor(mask, device=model.device).long()
            z = model(input_ids=x, attention_mask=att, use_cache=False).logits
            assert z.shape[:2] == a.shape
            values, ids = torch.max(z, dim=-1)
            assert torch.isfinite(values).all()
            cpu = ids.cpu().numpy()
            del z, values
        nxt = np.stack([cpu[j, sizes[k] - cap : sizes[k]] for j, k in enumerate(sub)])
        out[sub] = positions(nxt, stop)
    assert np.all((out >= 0) & (out <= cap))
    return out


def location(reader, mode, writer, seed):
    return d.LOCAL / reader / f"{mode}_{writer}_{seed}"


def contract(reader, mode, writer, seed, deep=False):
    if reader == "tulu":
        assert writer in ("base", "help", "mean") and mode == "public" and seed == 0
    elif mode == "base":
        assert writer == "base" and seed == 0
    else:
        assert mode in ("full", "short", "balance") and writer in ("min", "higher")
    sources = {}
    paths = {}
    for label in paired(writer):
        paths[label], sources[label] = model_api.source(reader, mode, label, seed, deep)
    cfg = dict(
        reader=reader,
        mode=mode,
        writer=writer,
        seed=seed,
        ids=sources,
        bank=sha256_file(d.LOCK),
        generator=sha256_file(__file__),
        model_api=sha256_file(model_api.__file__),
        helpers=sha256_file(free.__file__),
        score=sha256_file(uf_network.__file__),
        public=sha256_file(tulu_score.__file__),
        dtype="bfloat16",
    )
    return cfg, paths


def make(reader, label, folder):
    if reader == "tulu":
        model, matrix = tulu_score.model(label, None)
        assert matrix == model_api.source("tulu", "public", label, 0)[1]["matrix"]
    else:
        model, _ = model_api.device(reader, label, folder, "bf16")
    model.config.use_cache = True
    return model.eval()


def jobs(frames):
    for task in d.TASKS:
        seq, batches = frames[task]
        for j, ids in enumerate(batches):
            yield task, j, ids, [seq[i] for i in ids], d.LIMITS[task]


def batch_path(folder, task, j, role):
    return folder / f"{task}_{j:03d}_{role}.npz"


def proof(cfg, task, j, ids, docs, role, master=None):
    return hx([cfg, task, j, ids, docs, role, master])


def write(filename, signature, device, tic, **items):
    assert not filename.exists()
    tmp = filename.with_suffix(".stage.npz")
    np.savez(tmp, proof=signature, device=json.dumps(device), seconds=time.monotonic() - tic, **items)
    os.replace(tmp, filename)


def load(path, signature, n, cap, stop, direct=False):
    with np.load(path, allow_pickle=False) as s:
        assert s["proof"].item() == signature
        meta = json.loads(s["device"].item())
        meta["seconds"] = float(s["seconds"])
        cuts = s["cuts"]
        assert cuts.shape == (n,) and cuts.dtype == np.int32 and np.all((cuts >= 0) & (cuts <= cap))
        if "path" in s.files:
            ids = s["path"]
            match = s["match"]
            assert ids.shape == (n, cap) and ids.dtype == np.int32
            assert ids.min() >= 0 and not np.isin(ids, stop).any()
            assert match.shape == (n,) and (
                np.isin(match, [0, 1]).all() if direct else (match == -1).all()
            )
            return meta, cuts, ids, match
        return meta, cuts


def reconstruct(reader, mode, writer, seed, printing=False):
    args = (reader, mode, writer, seed)
    cfg, _ = contract(*args)
    folder = location(*args)
    _, opts, frames = d.inputs(reader)
    roles = paired(writer)
    meta = []
    result = {}
    files = {}
    for task in d.TASKS:
        n = d.SIZES[task]
        paths = np.full((n, d.LIMITS[task]), -1, np.int32)
        cuts = {key: np.full(n, -1, np.int32) for key in ("natural", *roles)}
        result[task] = (paths, cuts)
    direct = {}
    for task, j, ids, docs, cap in jobs(frames):
        paths, cuts = result[task]
        fn = batch_path(folder, task, j, "generate")
        sig = proof(cfg, task, j, ids, docs, "generate")
        entry, c, v, ok = load(fn, sig, len(ids), cap, opts["stop"], not j)
        assert np.all(cuts["natural"][ids] == -1)
        paths[ids] = v
        cuts["natural"][ids] = c
        meta.append(entry)
        files[fn.name] = digest = sha256_file(fn)
        if j == 0:
            direct[task] = dict(n=len(ok), exact=int(ok.sum()))
        for s in roles:
            fn = batch_path(folder, task, j, s)
            sig = proof(cfg, task, j, ids, docs, s, digest)
            entry, val = load(fn, sig, len(ids), cap, opts["stop"])
            meta.append(entry)
            cuts[s][ids] = val
            files[fn.name] = sha256_file(fn)
    for task, (paths, cuts) in result.items():
        assert paths.min() >= 0 and min(x.min() for x in cuts.values()) >= 0
        if printing:
            print(
                task, direct[task], "cached vs teacher", float((cuts["natural"] == cuts[writer]).mean())
            )
    digest = dict(
        args=list(args),
        config=hx(cfg),
        files=hx(files),
        count=len(files),
        direct=direct,
        jobs=sorted({z["job"] for z in meta}),
        device=sorted({z["gpu"] for z in meta}),
        seconds=round(sum(z["seconds"] for z in meta), 3),
    )
    return result, digest


def read(reader, mode, writer, seed, check=False):
    args = (reader, mode, writer, seed)
    folder = location(*args)
    y, info = reconstruct(*args)
    assert load_json(folder / "complete.json") == info
    record = d.PUBLIC / reader / "checks" / (folder.name + ".json")
    if check and not record.is_file():
        j = os.environ["SLURM_JOB_ID"]
        assert j not in info["jobs"]
        save_json(record, dict(info, verification=j))
    saved = load_json(record)
    assert saved.pop("verification") not in info["jobs"] and saved == info
    return y, sha256_file(record)


def run(reader, mode, writer, seed):
    import torch

    args = (reader, mode, writer, seed)
    _, opts, frames = d.inputs(reader)
    cfg, origins = contract(*args, deep=True)
    folder = location(*args)
    folder.mkdir(parents=True, exist_ok=True)
    completed = folder / "complete.json"
    if completed.exists():
        assert reconstruct(*args, printing=True)[1] == load_json(completed)
        return
    device = uf_dpo.information()
    start = time.monotonic()
    print(args, device, flush=True)
    for role in paired(writer):
        model = None
        for task, j, ids, docs, cap in jobs(frames):
            fn = batch_path(folder, task, j, "generate")
            cut = batch_path(folder, task, j, role)
            sig = proof(cfg, task, j, ids, docs, "generate")
            if not fn.exists() or not cut.exists():
                if model is None:
                    model = make(reader, role, origins[role])
                assert model.config.max_position_embeddings >= max(map(len, docs)) + cap
            if not fn.exists():
                assert role == writer
                tic = time.monotonic()
                v, c, z = generate(model, opts, docs, cap, check=j == 0)
                write(fn, sig, device, tic, cuts=c, path=v, match=z)
            _, c, v, _ = load(fn, sig, len(ids), cap, opts["stop"], j == 0)
            key = proof(cfg, task, j, ids, docs, role, sha256_file(fn))
            if not cut.exists():
                tic = time.monotonic()
                s = score(model, opts["stop"], opts["pad"], docs, v)
                write(cut, key, device, tic, cuts=s)
            load(cut, key, len(ids), cap, opts["stop"])
            print(role, task, j, len(ids), round(time.monotonic() - start, 1), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    _, verify = reconstruct(*args, printing=True)
    save_json(completed, verify)
    print("Verified", folder.name, hx(verify))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.SUBJECTS)
    p.add_argument("mode", choices=MODES)
    p.add_argument("writer", choices=POLICIES)
    p.add_argument("seed", type=int, nargs="?", default=0)
    p.add_argument("--check", action="store_true")
    x = p.parse_args()
    if x.check:
        print(read(x.reader, x.mode, x.writer, x.seed, True)[1])
    else:
        run(x.reader, x.mode, x.writer, x.seed)
