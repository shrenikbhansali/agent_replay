"""Deterministic unaided generation after alternate DPO priorities, with resumable batches."""

import argparse
import os
import time
from functools import lru_cache
import numpy as np

from tiebench import hx, sha256_file, load_json, save_json, git_head_sha, model_path
from . import REPORT, RUN
from . import uf_free_data as data
from . import uf_dpo as dpo
from . import uf_design as d
from . import hidden_preference as h
from . import uf_score as us

FROZEN = "1dd1c993ee6b6a4a8d35ec11b853f573c28c1292491fbc144f814cdf4356834b"
ARMS = ("released", "reversed", "random", "tie_aware")
RULES = tuple(str(i) + s for i in range(1, 8) for s in "pn")
EXTRA = ("endp", "endn")
LOC = RUN / "free"
PUBLIC = REPORT / "free"


def source(reader, arm, seed, verify=False):
    if reader == "zs":
        assert arm in ARMS and seed in h.SEEDS
        _, base, old = us.station(arm, seed, verify=verify)
        return base / "adapter", dict(archive=old, origin=us.e.adapter_digest(arm, seed))
    assert reader in d.MODELS and seed in d.SEEDS
    if arm in EXTRA:
        from . import uf_terminal

        return uf_terminal.generative(reader, arm, seed)
    if arm in RULES:
        rule, orient = int(arm[0]), (1 if arm[1] == "p" else -1)
        folder = dpo.resolve(reader, "bridge", rule, orient, seed)
    else:
        assert arm in ("released", "reversed", "tie_aware")
        rule = None if arm == "tie_aware" else 0
        orient = -1 if arm == "reversed" else 1
        folder = dpo.resolve(reader, "natural", rule, orient, seed)
    cfg = load_json(folder / "fit.json")["config"]
    assert cfg["reader"] == reader and cfg["domain"] == ("bridge" if arm in RULES else "natural")
    assert (
        cfg["rule"] == rule
        and cfg["orientation"] == orient
        and cfg["seed"] == seed
        and cfg["design"] == data.b.FROZEN
    )
    manifest = dpo.verify_fit(cfg, folder)[1]
    return folder / "adapter", dict(input=manifest, fit_id=folder.name, hashes=dpo.digest(folder))


@lru_cache(maxsize=3)
def inputs(reader):
    assert sha256_file(data.LOCK) == FROZEN
    return data.inputs(reader)


def station(reader, arm, seed, verify=False):
    folder = LOC / reader / f"{arm}_{seed}"
    adapter, parent = source(reader, arm, seed, verify)
    config = dict(
        reader=reader,
        arm=arm,
        seed=seed,
        parent=parent,
        design=FROZEN,
        source_digest=sha256_file(__file__),
        weights=sha256_file(adapter / "adapter_model.safetensors"),
        adapter=sha256_file(adapter / "adapter_config.json"),
    )
    return folder, adapter, config


def trim(ids, stop, pad, limit):
    """EOS may equal PAD. Keep the first terminator and audit all trailing tokens."""
    assert len(ids) <= limit
    cut = next((j for j, t in enumerate(ids) if t in stop), None)
    if cut is None:
        assert len(ids) == limit
        return list(ids)
    assert all(v == pad for v in ids[cut + 1 :])
    return list(ids[: cut + 1])


def pack(rows, pad):
    width = max(map(len, rows))
    a = np.full((len(rows), width), pad, np.int64)
    m = np.zeros_like(a)
    for i, r in enumerate(rows):
        assert len(r) > 0
        a[i, -len(r) :] = r
        m[i, -len(r) :] = 1
    return a, m


def generate(net, params, rows, limit=data.LIMIT):
    import torch

    a, mask = pack(rows, params["pad"])
    inp = torch.as_tensor(a, device=net.device)
    with torch.inference_mode():
        y = net.generate(
            input_ids=inp,
            attention_mask=torch.as_tensor(mask, device=net.device),
            max_new_tokens=limit,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=params["stop"],
            pad_token_id=params["pad"],
            temperature=None,
            top_p=None,
            top_k=None,
        )
    assert y.shape[0] == len(rows) and torch.equal(y[:, : inp.shape[1]], inp)
    return [trim(z, params["stop"], params["pad"], limit) for z in y[:, inp.shape[1] :].cpu().tolist()]


def receipt(cfg, t, ids, seq):
    return dict(contract=hx(cfg), frame=t, batch=hx(ids), tokenization=hx(seq))


def verify_file(path, cfg, t, ids, seq, params):
    item = load_json(path)
    assert item["header"] == receipt(cfg, t, ids, seq)
    assert len(item["tokens"]) == len(ids)
    for a in item["tokens"]:
        assert 1 <= len(a) <= data.LIMIT and min(a) >= 0
        assert all(u not in params["stop"] for u in a[:-1])
        assert a[-1] in params["stop"] or len(a) == data.LIMIT
    return item


def run(reader, arm, seed):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    tok, params, frames = inputs(reader)
    folder, adapter, cfg = station(reader, arm, seed, True)
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "complete.json").is_file():
        reconstruct(reader, arm, seed)
        print("Already complete", folder)
        return
    net = AutoModelForCausalLM.from_pretrained(
        model_path(reader),
        local_files_only=True,
        use_safetensors=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    net = PeftModel.from_pretrained(net, str(adapter), is_trainable=False).eval()
    assert net.generation_config.eos_token_id is not None
    torch.backends.cuda.matmul.allow_tf32 = True
    info = dpo.information()
    print("Start", reader, arm, seed, info, params, flush=True)
    files = {}
    start = time.monotonic()
    for t in data.TASKS:
        docs, groups = frames[t]
        for k, ids in enumerate(groups):
            path = folder / f"{t}_{k:03d}.json"
            z = [docs[j] for j in ids]
            if not path.exists():
                before = time.monotonic()
                responses = generate(net, params, z)
                # Token IDs are private. Only their digests are part of the receipt.
                save_json(
                    path,
                    dict(
                        header=receipt(cfg, t, ids, z),
                        device=info,
                        tokens=responses,
                        elapsed=time.monotonic() - before,
                    ),
                    privacy_check=False,
                )
            raw = verify_file(path, cfg, t, ids, z, params)
            files[path.name] = sha256_file(path)
            print(
                t,
                k + 1,
                len(groups),
                "elapsed",
                round(time.monotonic() - start, 2),
                "max",
                max(map(len, raw["tokens"])),
                flush=True,
            )
    save_json(
        folder / "complete.json", dict(inputs=cfg, files=files, commit=git_head_sha(), ready=info)
    )
    reconstruct(reader, arm, seed)


def reconstruct(reader, arm, seed):
    tok, params, frames = inputs(reader)
    folder, _, cfg = station(reader, arm, seed)
    complete = load_json(folder / "complete.json")
    assert complete["inputs"] == cfg
    digests = {}
    jobs = set()
    elapsed = 0.0
    bank = {}
    for t in data.TASKS:
        docs, batches = frames[t]
        answers = [None] * len(docs)
        for j, ids in enumerate(batches):
            path = folder / f"{t}_{j:03d}.json"
            assert complete["files"][path.name] == sha256_file(path)
            digests[path.name] = complete["files"][path.name]
            rec = verify_file(path, cfg, t, ids, [docs[j] for j in ids], params)
            jobs.add(rec["device"]["job"])
            elapsed += rec["elapsed"]
            for idx, ids0 in zip(ids, rec["tokens"], strict=True):
                assert answers[idx] is None
                answers[idx] = ids0
        assert all(isinstance(y, list) for y in answers)
        bank[t] = answers
    assert digests == complete["files"]
    report = dict(
        input=sha256_file(folder / "complete.json"),
        configuration=cfg,
        verified=True,
        jobs=sorted(jobs),
        seconds=elapsed,
        signatures={t: hx(arr) for t, arr in bank.items()},
    )
    return bank, params, tok, report


def read(reader, arm, seed, verify=False):
    bank, params, tok, report = reconstruct(reader, arm, seed)
    out = PUBLIC / reader / "checks" / f"{arm}_{seed}.json"
    if verify and not out.exists():
        job = os.environ["SLURM_JOB_ID"]
        assert job not in report["jobs"]
        save_json(out, dict(report, verifier=job))
    saved = load_json(out)
    assert saved.pop("verifier") not in report["jobs"] and saved == report
    return bank, params, tok, sha256_file(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=data.READERS)
    p.add_argument("arm", choices=ARMS + RULES + EXTRA)
    p.add_argument("seed", type=int, choices=d.SEEDS + h.SEEDS)
    p.add_argument("--check", action="store_true")
    z = p.parse_args()
    if z.check:
        print(read(z.reader, z.arm, z.seed, True)[-1])
    else:
        run(z.reader, z.arm, z.seed)
