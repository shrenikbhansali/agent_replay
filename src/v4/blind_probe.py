"""Measure prediction shifts on random IDs without opening evaluation documents."""

from functools import lru_cache
import argparse
import os
import time

import numpy as np
from tiebench import model_path, load_json, save_json, sha256_file, hx
from . import ROOT, RUN, REPORT
from . import uf_free as free, uf_bank as bank, uf_dpo as dpo, orientation_bank as hs
from . import context_fit as ctx

PLAN = "77a0a5f6127d5bd8367dfef4d896e373218ce7a6e271445dc32bfba93bb22a00"
HOME = RUN / "blind_probe"
OUT = REPORT / "blind_probe"
PAIRS = {
    "order": ("released", "reversed"),
    "control": ("random", "tie_aware"),
    "orientation": ("higher", "min"),
    "length": ("short", "coin"),
}
MODELS = ("zs", *hs.MODELS)


def schedule(r, group):
    assert r in MODELS and group in PAIRS
    if r == "zs":
        assert group in ("order", "control")
        return free.h.SEEDS
    if group == "order":
        return free.d.SEEDS
    assert group in ("orientation", "length")
    return hs.SEEDS


def policies(r, group, ids):
    avail = schedule(r, group)
    assert 0 < len(ids) == len(set(ids)) and set(ids) <= set(avail)
    return [("base", 0)] + [(arm, seed) for seed in ids for arm in PAIRS[group]]


def source(r, arm, seed, check=False):
    assert sha256_file(ROOT / "prereg/v4_blind_probe.md") == PLAN
    if arm == "base":
        assert seed == 0
        if r == "zs":
            return None, free.us.station("zs_base", 0, verify=check)[2]
        return None, bank.configuration(r)
    if arm in (*PAIRS["order"], *PAIRS["control"]):
        path, details = free.source(r, arm, seed, verify=check)
    else:
        assert r in hs.MODELS
        path, details = ctx.original(r, arm, seed)
        path = path / "adapter"
    meta = dict(
        weights=sha256_file(path / "adapter_model.safetensors"),
        config=sha256_file(path / "adapter_config.json"),
        provenance=hx(details),
    )
    return path, meta


def draw(limit, vocabulary, special, bos):
    ids = np.array(sorted({i for i in vocabulary if 0 <= i < limit} - set(special)), np.int64)
    assert len(ids) > 32 and np.ptp(ids) > 32
    rng = np.random.Generator(np.random.PCG64(146332))
    sample = ids[rng.integers(len(ids), size=(64, 32), dtype=np.int64)]
    assert not np.isin(sample, list(special)).any()
    if bos is not None:
        assert 0 <= bos < limit
        sample = np.c_[np.full(64, bos, dtype=np.int64), sample]
    return sample, ids


@lru_cache(maxsize=3)
def spec(r):
    from transformers import AutoTokenizer

    root = model_path(r)
    tok = AutoTokenizer.from_pretrained(root, use_fast=True, local_files_only=True)
    limit = load_json(root / "config.json")["vocab_size"]
    ids, valid = draw(limit, tok.get_vocab().values(), tok.all_special_ids, tok.bos_token_id)
    return ids, dict(
        total=ids.size,
        limit=limit,
        vocab=len(valid),
        valid=hx(valid.tolist()),
        input=hx(ids.tolist()),
        skippable=int(tok.bos_token_id is not None),
        eos=tok.eos_token_id,
        step=8,
        code_sha256=sha256_file(__file__),
        protocol=PLAN,
        reader=r,
    )


def files(r, arm, seed):
    k = arm + "_" + str(seed)
    return HOME / r / (k + ".npy"), OUT / r / (k + ".json")


def read(r, arm, seed):
    path, meta = files(r, arm, seed)
    _, cfg = spec(r)
    m = load_json(meta)
    assert m["spec"] == cfg and m["source"] == source(r, arm, seed)[1]
    assert sha256_file(path) == m["digest"]
    x = np.load(path, allow_pickle=False)
    assert x.shape == (2, 3, cfg["limit"]) and x.dtype == np.float64 and np.isfinite(x).all()
    np.testing.assert_allclose(np.exp(x[:, 2, :]).sum(axis=-1), [1, 1], atol=2e-5)
    assert np.max(x[:, 0, :]) <= 0 and np.max(x[:, 2, :]) <= 1e-6
    assert np.max(x[:, 0, :] - x[:, 2, :]) < 1.0e-5  # Jensen's inequality
    assert np.max(np.ptp(x[:, 0, :] - x[:, 1, :], axis=1)) < 5e-5
    return x, sha256_file(meta)


def measure(m, samples, step=8):
    import torch

    sums = None
    with torch.inference_mode():
        for k in range(0, len(samples), step):
            ids = torch.tensor(samples[k : k + step], device=m.device, dtype=torch.long)
            z = m(input_ids=ids, use_cache=False).logits.float()
            assert z.shape[:2] == ids.shape
            if sums is None:
                sums = torch.zeros((2, 3, z.shape[-1]), dtype=torch.float64, device=m.device)
            # Use the same forward pass for the first-token or BOS sensitivity.
            for j, view in enumerate((z[:, -32:], z[:, :1])):
                l = view.log_softmax(-1)
                for i, a in enumerate((l, view, l.double().exp())):
                    sums[j, i] += a.sum(dim=(0, 1), dtype=torch.float64)
    out = sums.cpu().numpy()
    out[0] /= len(samples) * 32
    out[1] /= len(samples)
    assert np.isfinite(out).all() and (out[:, 2] > 0).all()
    out[:, 2] = np.log(out[:, 2])
    return out


def run(r, group, seeds):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    todo = []
    samples, cfg = spec(r)
    for arm, seed in policies(r, group, seeds):
        path, meta = files(r, arm, seed)
        if meta.exists():
            print("existing", arm, seed, read(r, arm, seed)[1], flush=True)
        else:
            todo.append((arm, seed))
    if not todo:
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.monotonic()
    net = AutoModelForCausalLM.from_pretrained(
        model_path(r),
        local_files_only=True,
        use_safetensors=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    loaded = time.monotonic() - start
    info = dpo.information()
    first = True
    for arm, seed in todo:
        adapter, details = source(r, arm, seed, True)
        begin = time.monotonic()
        if adapter is not None:
            tag = "fit_" + arm + "_" + str(seed)
            if first:
                net = PeftModel.from_pretrained(net, str(adapter), adapter_name=tag, is_trainable=False)
                first = False
            else:
                net.load_adapter(str(adapter), adapter_name=tag, is_trainable=False)
            net.set_adapter(tag)
            assert net.active_adapter == tag
        net.eval()
        torch.cuda.synchronize()
        enter = time.monotonic()
        x = measure(net, samples, cfg["step"])
        cost = time.monotonic() - enter
        path, meta = files(r, arm, seed)
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part.npy")
        np.save(tmp, x, allow_pickle=False)
        os.replace(tmp, path)
        note = dict(
            spec=cfg,
            source=details,
            digest=sha256_file(path),
            policy=arm,
            seed=seed,
            device=info,
            load=loaded,
            adapter=enter - begin,
            seconds=cost,
        )
        save_json(meta, note)
        print(r, arm, seed, cost, read(r, arm, seed)[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=MODELS)
    p.add_argument("group", choices=PAIRS)
    p.add_argument("--seeds", nargs="+", type=int)
    a = p.parse_args()
    run(a.reader, a.group, a.seeds or schedule(a.reader, a.group))
