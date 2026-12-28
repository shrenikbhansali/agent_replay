"""Separate single-example passes linked by encoded input fingerprint."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from time import monotonic
import numpy as np

from tiebench import save_json, load_json, sha256_file
from . import regrade_link as link, regrade_score as prod, regrade_pin as pin

TYPES = {"eager": "full", "direct": "full", "float": "near"}


def fileof(which):
    return link.STORE / (which + ".json")


def verify(which, inputs=None):
    doc = load_json(fileof(which))
    assert doc["routine"] == sha256_file(__file__) and doc["receipt"] == link.receipt()
    if inputs is None:
        inputs = link.read(TYPES[which])
    with np.load(fileof(which).with_suffix(".npz"), allow_pickle=False) as f:
        keys = f["keys"]
        scores = f["score"]
    assert np.array_equal(keys, inputs["keys"])
    assert (
        scores.shape == (doc["n"],)
        and scores.dtype == np.float32
        and np.isfinite(scores).all()
    )
    assert doc["keys"] == sha256(keys.tobytes()).hexdigest()
    assert doc["values"] == sha256(scores.tobytes()).hexdigest()
    return dict(zip(map(bytes, keys), map(float, scores), strict=True)), doc


def store(which, x, results, meta):
    path = fileof(which)
    tmp = path.with_suffix(".part")
    data = path.with_suffix(".npz")
    assert not path.exists()
    keys = x["keys"]
    with tmp.open("wb") as f:
        np.savez(f, score=results, keys=keys)
    os.chmod(tmp, 0o600)
    tmp.replace(data)
    doc = dict(
        meta,
        n=len(results),
        keys=sha256(keys.tobytes()).hexdigest(),
        values=sha256(results.tobytes()).hexdigest(),
        receipt=link.receipt(),
        routine=sha256_file(__file__),
        method=which,
    )
    save_json(path, doc)
    verify(which, x)


def forward(v, model, x, which):
    import torch
    import transformers

    start = monotonic()
    dtype = v["v_head.weight"].dtype
    if model is not None:
        assert model.config._attn_implementation == "eager"
        assert all(p.dtype == dtype for p in model.parameters())
    assert (dtype == torch.float32) == (which == "float")
    assert not torch.backends.cuda.matmul.allow_tf32
    values = np.full(len(x["keys"]), np.nan, np.float32)
    checkpoint = 0
    for i, k in enumerate(x["keys"]):
        ids, nt = prod.tokens(x, [i])
        assert tuple(ids.shape) == (1, int(nt[0]))
        assert sha256(ids[0].cpu().numpy().astype("<i4").tobytes()).digest() == bytes(k)
        if which == "direct":
            y = prod.score(v, ids, nt)
        else:
            h = model(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
            ).last_hidden_state
            y = torch.nn.functional.linear(h[:, -1], v["v_head.weight"])
            del h
        assert y.numel() == 1
        values[i] = float(y.item())
        assert np.isfinite(values[i])
        elapsed = monotonic() - start
        if elapsed >= checkpoint or i + 1 == len(values):
            print(
                which,
                i + 1,
                len(values),
                round(elapsed, 2),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
            checkpoint = elapsed + 80
    meta = dict(
        seconds=round(elapsed, 3),
        torch=str(torch.__version__),
        dtype=str(dtype),
        gpu=torch.cuda.get_device_name(0),
        transformers=transformers.__version__,
        tf32=False,
        peak=torch.cuda.max_memory_allocated(),
        batch=1,
    )
    store(which, x, values, meta)


def main(precision):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    single = precision == "float"
    tasks = ["float"] if single else ["eager", "direct"]
    link.STORE.mkdir(parents=True, exist_ok=True)
    x = link.read("near" if single else "full")
    if all(fileof(w).is_file() for w in tasks):
        for w in tasks:
            verify(w, x)
        return
    with pin.shards() as files:
        v = prod.state(files, torch.float32 if single else torch.float16)
        for which in tasks:
            if fileof(which).exists():
                verify(which, x)
                continue
            model = prod.reference(v) if which != "direct" else None
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                forward(v, model, x, which)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("precision", choices=("float", "half"))
    main(p.parse_args().precision)
