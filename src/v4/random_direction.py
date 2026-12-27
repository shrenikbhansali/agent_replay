"""A label-free readout direction from a fixed random-token SFT probe."""

import argparse
import numpy as np

from tiebench import model_path, sha256_file, load_json, save_json
from . import ROOT, REPORT, RUN
from . import tulu_score as tr, uf_revision as v

PROTO = "5fc7cb045012c5c8c43dffe98ac0d540ae06aec2154d5d3882675d3dde4c0b14"
STORE = RUN / "directions"
PUBLIC = REPORT / "history/probes"
MODELS = {"base": 5120, "zs": 4096}


def verify(k):
    assert sha256_file(ROOT / "prereg/v4_unnamed.md") == PROTO
    path = STORE / (k + ".npz")
    record = load_json(PUBLIC / (k + ".json"))
    assert record["sha"] == sha256_file(path)
    assert (
        record["model"] == k and record["plan"] == PROTO and record["program"] == sha256_file(__file__)
    )
    with np.load(path, allow_pickle=False) as data:
        a, b = data["bos"], data["average"]
    assert (
        a.shape == b.shape == (MODELS[k],)
        and a.dtype == b.dtype == np.float32
        and np.isfinite([a, b]).all()
    )
    assert np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0
    return a, b


def run(k):
    import torch
    from transformers import AutoModelForCausalLM

    assert sha256_file(ROOT / "prereg/v4_unnamed.md") == PROTO and k in MODELS
    if (PUBLIC / (k + ".json")).exists():
        verify(k)
        return
    if k == "base":
        m, stamp = tr.model(k, None)
    else:
        root = model_path(k)
        spec = v.verify()["models"][k]
        for f, h in spec["weights"].items():
            assert sha256_file(root / f) == h
        m = (
            AutoModelForCausalLM.from_pretrained(
                root,
                local_files_only=True,
                dtype=torch.bfloat16,
                use_safetensors=True,
                attn_implementation="sdpa",
            )
            .eval()
            .to("cuda:0")
        )
        stamp = spec["release"]
    assert m.config.vocab_size == 32000 and m.config.bos_token_id == 1
    rng = np.random.Generator(np.random.PCG64(45107))
    y = rng.integers(3, 32000, size=(64, 32), dtype=np.int64)
    seq = np.concatenate((np.ones((64, 1), np.int64), y), axis=1)
    ids = torch.as_tensor(seq, dtype=torch.long, device=m.device)
    with torch.inference_mode():
        out = m.model(input_ids=ids, use_cache=False).last_hidden_state.float()
        assert out.shape == (64, 33, MODELS[k])
        avg = out[:, 1:].mean((0, 1))
        bos = out[:, 0].mean(0)
        check = m(input_ids=ids[:1], output_hidden_states=True, use_cache=False)
        other = check.hidden_states[-1][0].float()
        corr = torch.nn.functional.cosine_similarity(other, out[0], dim=1)
        print(k, "unbatched", corr.min().item(), flush=True)
        assert corr.median().item() > 0.98 and corr.min().item() > 0.9
        ref = check.logits[0].float()
        assert torch.allclose(m.lm_head(check.hidden_states[-1])[0].float(), ref, atol=0.05, rtol=0.01)
    STORE.mkdir(parents=True, exist_ok=True)
    f = STORE / (k + ".npz")
    np.savez(f, bos=bos.cpu().numpy(), average=avg.cpu().numpy())
    rec = dict(
        model=k,
        stamp=stamp,
        sha=sha256_file(f),
        plan=PROTO,
        program=sha256_file(__file__),
        width=MODELS[k],
        torch=str(torch.__version__),
        single_min=float(corr.min().item()),
        single_median=float(corr.median().item()),
        avg_norm=float(avg.norm().item()),
        bos_norm=float(bos.norm().item()),
    )
    print(rec)
    save_json(PUBLIC / (k + ".json"), rec)
    verify(k)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=MODELS)
    run(p.parse_args().reader)
