"""Recompute public Tülu log scores with a second, full-forward implementation."""

import argparse
from pathlib import Path
import time
import os

import numpy as np

from tiebench import load_json, save_json, hx, sha256_file, git_head_sha
from . import ROOT, RUN, REPORT
from . import tulu_data as t, sibling_data as s, tulu_score as old

PROTO = "c26f3a61d40f279f179adfa9ad2764a7dd9d48f32f83381f67973ac2b02e5357"
LOCAL = RUN / "fine"
OUT = REPORT / "fine"
BANKS = {"orientation": t, "sibling": s}
PREC = ("fp16", "fp32")


def folders(name, kind, precision):
    assert name in BANKS[kind].MODELS and precision in PREC
    return LOCAL / precision / name / kind


def examples(d, ids):
    docs = []
    off = d["offset"]
    for i in ids:
        docs.append(d["tokens"][off[i] : off[i + 1]])
    before = np.array([int(d["q"][i]) for i in ids])
    widths = np.array(list(map(len, docs)))
    assert np.all(before >= 1) and np.all(widths > before + 1)
    table = np.zeros((len(ids), int(widths.max())), np.int64)
    for i, doc in enumerate(docs):
        table[i, : len(doc)] = doc
    return table, before, widths


def masked(model, table, q, n):
    """No prefix shift by padding. Compute token probabilities from full HF logits."""
    import torch

    dev = model.device
    x = torch.tensor(table, dtype=torch.long, device=dev)
    counts = torch.tensor(n, dtype=torch.long, device=dev).view(-1, 1)
    prefix = torch.tensor(q, dtype=torch.long, device=dev).view(-1, 1)
    idx = torch.arange(x.shape[1], device=dev).view(1, -1)
    active = idx < counts
    logits = model(input_ids=x, attention_mask=active.long(), use_cache=False).logits
    assert logits.shape[:2] == x.shape
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    read = logp.gather(2, x[:, 1:].unsqueeze(-1)).squeeze(-1).double()
    body = (idx[:, 1:] >= prefix) & (idx[:, 1:] < counts - 1)
    eos = read.gather(1, counts - 2).squeeze(-1)
    return torch.stack([torch.where(body, read, 0.0).sum(1), eos], dim=-1)


def plan(name, kind, precision, d):
    assert sha256_file(ROOT / "prereg/v4_precision.md") == PROTO
    groups = old.schedule(d)
    first = set(np.linspace(0, len(groups) - 1, old.ANCHORS).astype(int))
    known = [int(group[0]) for i, group in enumerate(groups) if i in first]
    rest = np.setdiff1d(np.arange(len(d["q"])), known)
    unseen = np.random.default_rng(146123).choice(rest, size=24, replace=False).tolist()
    cfg = dict(
        protocol=PROTO,
        subject=name,
        kind=kind,
        precision=precision,
        model=t.heads.models()[name]["revision"],
        source=sha256_file(__file__),
        score=sha256_file(old.__file__),
        bank=sha256_file(BANKS[kind].LOCK),
        batch=sha256_file(old.net.__file__),
        groups=hx(groups),
        anchors=hx(known),
        hold=hx(unseen),
    )
    return cfg, groups, known, unseen


def check_arrays(data, a, ref, idx):
    gap = np.abs(a[idx] - ref)
    gap[:, 0] /= np.diff(data["offset"])[idx] - data["q"][idx] - 1
    return gap


def assess(a, check, d, ids):
    ref = np.asarray(check, dtype=float)
    assert ref.shape == (len(ids), 2) and np.isfinite(ref).all()
    gap = check_arrays(d, a, ref, ids)
    peak = gap.max(0)
    return dict(
        count=len(ids),
        maximum=peak.tolist(),
        mean=gap.mean(0).tolist(),
        valid=bool(peak[0] < 0.05 and peak[1] < 0.30),
    )


def load(name, kind, precision, d, allow=False):
    base = folders(name, kind, precision)
    r = load_json(base / "complete.json")
    if not allow:
        assert load_json(base / "checked.json") == dict(digest=sha256_file(base / "complete.json"))
    cfg, groups, ids, extra = plan(name, kind, precision, d)
    assert r["config"] == cfg and r["batches"] == len(groups)
    assert r["projection"] == load_json(t.heads.location(t.STORAGE, name)[1])["sha256"]
    assert r["conversion"]["overflow"] == 0
    assert r["digest"] == sha256_file(base / "scores.npy")
    a = np.load(base / "scores.npy", allow_pickle=False)
    assert a.shape == (len(d["q"]), 2) and a.dtype == np.float64
    assert np.isfinite(a).all() and a.max() <= 1e-6
    for key, ix in (("anchor", ids), ("float32", extra)):
        stat = assess(a, r[key], d, ix)
        assert stat == r[key + "_test"] and stat["valid"], (key, stat)
    return a, r


def convert(model, precision):
    import torch

    dtype = torch.float16 if precision == "fp16" else torch.float32
    # Audit potential rounding or overflow for all parameters in GPU memory.
    n = 0
    device = model.device
    hits = torch.zeros(2, dtype=torch.int64, device=device)
    peak = torch.zeros((), dtype=torch.float32, device=device)
    for p in model.parameters():
        assert p.dtype == torch.bfloat16
        for part in p.detach().view(-1).split(2**24):
            a = part.float()
            b = part.to(dtype).float()
            n += len(part)
            hits[0] += (a != b).sum()
            hits[1] += (~torch.isfinite(b)).sum()
            peak = torch.maximum(peak, (a - b).abs().max())
    counts = hits.tolist()
    rec = dict(n=n, rounding=int(counts[0]), overflow=int(counts[1]), peak=float(peak.item()))
    print("conversion", rec, flush=True)
    if rec["overflow"] > 0:
        raise FloatingPointError("use full precision")
    # Keep RoPE buffers at the exact precision initialized by Transformers.
    for p in model.parameters():
        p.data = p.data.to(dtype)
    return rec


def first_pass(m, name, kind, precision):
    dest = folders(name, kind, precision)
    dest.mkdir(parents=True, exist_ok=True)
    data = BANKS[kind].load(False)[0]
    cfg, groups, idx, extra = plan(name, kind, precision, data)
    if (dest / "checked.json").exists():
        load(name, kind, precision, data)
        return
    # Save chunks for resuming interrupted jobs. Rebuild the anchor inputs on every run.
    a = np.full((len(data["q"]), 2), np.nan, dtype=np.float64)
    seen = np.zeros(len(a), int)
    chunks = []
    t0 = time.monotonic()
    for j in range(0, len(groups), 144):
        block = groups[j : j + 144]
        ix = sum(block, [])
        head = hx([cfg, j, block])
        path = dest / ("part_" + head + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                assert str(z["header"]) == head
                a[ix] = z["values"]
        else:
            for g in block:
                a[g] = masked(m, *examples(data, g)).cpu().numpy()
            if not np.isfinite(a[ix]).all():
                raise FloatingPointError(f"nonfinite {kind} {j}")
            staged = path.with_suffix(".stage.npz")
            np.savez(staged, header=head, values=a[ix])
            os.replace(staged, path)
        seen[ix] += 1
        chunks.append(sha256_file(path))
        print(kind, name, j, len(groups), round(time.monotonic() - t0, 2), flush=True)
    assert np.all(seen == 1) and np.isfinite(a).all() and a.max() <= 1e-6

    def independent(i):
        table, q, n = examples(data, [i])
        return old.batch(m, table, q, n)[0].double().cpu().tolist()

    ref = [independent(i) for i in idx]
    stat = assess(a, ref, data, idx)
    print(kind, "padded", stat, flush=True)
    return (
        data,
        cfg,
        a,
        extra,
        dict(
            anchor=ref,
            anchor_test=stat,
            batches=len(groups),
            parts=hx(chunks),
            seconds=time.monotonic() - t0,
        ),
    )


def run(name, precision, local=None, kinds=None):
    import torch
    import transformers

    kinds = kinds or [k for k, v in BANKS.items() if name in v.MODELS]
    assert len(kinds) == len(set(kinds))
    pending = []
    for kind in kinds:
        dest = folders(name, kind, precision)
        if not (dest / "checked.json").exists():
            pending.append(kind)
        else:
            load(name, kind, precision, BANKS[kind].load(False)[0])
    if not pending:
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m, projection = old.model(name, local)
    with torch.inference_mode():
        original = [p.detach().cpu() for p in m.parameters()]
        conv = convert(m, precision)
        saved = {k: first_pass(m, name, k, precision) for k in pending}
        for p, x in zip(m.parameters(), original, strict=True):
            p.data = x.to(device=p.device, dtype=torch.float32)
        del original
        torch.cuda.empty_cache()
        for kind, (d, cfg, a, extra, pieces) in saved.items():
            dest = folders(name, kind, precision)
            ref = []
            for i in extra:
                x, q, n = examples(d, [i])
                ref.append(old.anchor(m, x[0], q[0], n[0]).astype(float).tolist())
            verify = assess(a, ref, d, extra)
            print(kind, "full precision", verify, flush=True)
            path = dest / "scores.npy"
            np.save(path, a, allow_pickle=False)
            receipt = dict(
                config=cfg,
                conversion=conv,
                projection=projection,
                source=git_head_sha(),
                device=torch.cuda.get_device_name(),
                job=os.environ.get("SLURM_JOB_ID"),
                torch=str(torch.__version__),
                transformers=transformers.__version__,
                float32=ref,
                float32_test=verify,
                digest=sha256_file(path),
                **pieces,
            )
            ck = save_json(dest / "complete.json", receipt, overwrite=True)
            load(name, kind, precision, d, allow=True)
            save_json(dest / "checked.json", dict(digest=ck))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=t.MODELS)
    p.add_argument("--precision", choices=PREC, default=PREC[0])
    p.add_argument("--local", type=Path)
    p.add_argument("--kind", nargs="+", choices=BANKS)
    args = p.parse_args()
    run(args.model, args.precision, args.local, args.kind)
