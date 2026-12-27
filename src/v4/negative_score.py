"""Score a frozen bank of anonymous continuations for the version comparison."""

import argparse
from functools import lru_cache
import os
import time

import numpy as np

from tiebench import git_head_sha, hx, load_json, model_path, save_json, sha256_file

from . import RUN
from . import hidden_preference as h
from . import uf_negative as bank
from . import uf_revision as v
from . import uf_score as us

INPUTS = "adcc983fa3edc4d541119e0e3f78fa5c5dbad71ff164110e0fa865cdbc700173"
SCORER = "93625d335cf9509bab4aac086d2ab19cbc91f6610583a9bdb39545a0f4b0b752"
WEIGHTS = "d5013404a823b54336751a933d65cc204040676b617b0b9308dd7282655a2923"
FRAMES = ("anchor", "negative")
BASE = "zs_base"
PUBLIC = "zd_released"


def station(arm, seed, verify=False):
    assert sha256_file(bank.CARD) == INPUTS and load_json(bank.CARD)["lock"] == bank.check()
    assert sha256_file(us.__file__) == SCORER and sha256_file(v.PATH / "weights.json") == WEIGHTS
    public = arm == PUBLIC
    if public:
        assert seed == 0
    _, base, cfg = us.station(BASE if public else arm, seed, verify=verify and not public)
    if public:
        base = h.HOME / "ref_zd_released"
        cfg.update(arm=arm, master=base.name)
        files = {}
        expected = v.verify()["models"]["zd"]["weights"]
        assert sorted(expected) == sorted(p.name for p in model_path("zd").glob("*.safetensors"))
        for name, digest in expected.items():
            p = model_path("zd") / name
            if verify:
                assert sha256_file(p) == digest
            s = p.stat()
            files[name] = hx([s.st_size, s.st_ino, s.st_mtime_ns])
        cfg["public_files"] = files
        cfg["public_config"] = sha256_file(model_path("zd") / "config.json")
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.model",
            "added_tokens.json",
        ):
            assert sha256_file(model_path("zd") / name) == sha256_file(model_path("zs") / name)
    cfg.update(builder=sha256_file(__file__), inputs=INPUTS, weights=WEIGHTS)
    assert (
        sha256_file(base / "scores.json")
        == load_json(h.SOURCE / "summary.json")["checked_score_digests"][base.name]
    )
    return RUN / "negative" / base.name, base, cfg


def load(arm, base):
    if arm != PUBLIC:
        return us.load(arm, base)
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(model_path("zs"), local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    net = AutoModelForCausalLM.from_pretrained(
        model_path("zd"),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_safetensors=True,
    )
    return net.eval(), tok


def encode(tok, frame):
    docs = us.inputs("anchor") if frame == "anchor" else bank.read(answers=True)
    pairs, clip = us.tokenize(tok, docs)
    size = us.describe(pairs, clip)
    layout = list(us.partition(frame, pairs))
    assert sorted(i for group in layout for i in group) == list(range(len(pairs)))
    return docs, pairs, clip, size, layout


def header(cfg, frame, j, ix, size):
    return dict(config=cfg, frame=frame, chunk=j, order=hx(ix), tokens=size["signature"])


def audit_anchor(x, base):
    a = us.sanity(x, base)
    print(base.name, "anchor", a, flush=True)
    assert a["mean"] < 1.0 and a["corr"] > 0.9999
    return a


def run(arm, seed):
    import torch
    from exp1316_e15_zephyr_h4_dpo import _score_logp_batch, _pair_to_ids

    folder, base, cfg = station(arm, seed, True)
    if (folder / "complete.json").is_file():
        assert load_json(folder / "complete.json")["cfg"] == cfg
        print("Already complete", folder.name)
        return
    net, tok = load(arm, base)
    torch.backends.cuda.matmul.allow_tf32 = True
    files = {}
    frames = {}
    for frame in FRAMES:
        docs, pairs, clip, size, blocks = encode(tok, frame)
        print(frame, size, flush=True)
        for i in range(0, len(pairs), max(1, len(pairs) // 128)):
            r = _pair_to_ids(tok, docs[i]["q"], docs[i]["a"])
            assert r[:2] == pairs[i] and int(r[2]) == clip[i]
        frames[frame] = size
        x = np.full(len(pairs), np.nan)
        for j, ix in enumerate(blocks):
            out = folder / f"{frame}_{j:03d}.json"
            head = header(cfg, frame, j, ix, size)
            if not out.exists():
                tic = time.monotonic()
                batch = [pairs[i] for i in ix]
                sums, means = _score_logp_batch(net, tok.pad_token_id, batch, bs=us.BATCH)
                np.testing.assert_allclose(
                    sums / np.array([len(a) for q, a in batch]), means, rtol=1e-10, atol=1e-10
                )
                assert np.isfinite(sums).all() and (sums <= 0).all()
                save_json(
                    out,
                    dict(
                        header=head,
                        job=os.environ["SLURM_JOB_ID"],
                        seconds=time.monotonic() - tic,
                        hardware=torch.cuda.get_device_name(),
                        commit=git_head_sha(),
                        sums=sums.tolist(),
                    ),
                )
            z = load_json(out)
            assert z["header"] == head and len(z["sums"]) == len(ix)
            x[ix] = z["sums"]
            files[out.name] = sha256_file(out)
            print(out.name, len(ix), round(z["seconds"], 2), flush=True)
        assert np.isfinite(x).all()
        if frame == "anchor":
            anchor = audit_anchor(x, base)
    save_json(folder / "complete.json", dict(cfg=cfg, frames=frames, files=files, anchor=anchor))


@lru_cache(maxsize=2)
def blocks(frame):
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(model_path("zs"), local_files_only=True, use_fast=True)
    _, pairs, clip, size, layout = encode(t, frame)
    return np.array([len(a) for q, a in pairs]), np.array(clip, bool), size, layout


def read(arm, seed, check=False):
    folder, base, cfg = station(arm, seed)
    done = load_json(folder / "complete.json")
    assert done["cfg"] == cfg
    files = {}
    jobs = set()
    seconds = 0.0
    for frame in FRAMES:
        length, clip, size, layout = blocks(frame)
        assert size == done["frames"][frame]
        x = np.full(len(length), np.nan)
        for j, ix in enumerate(layout):
            out = folder / f"{frame}_{j:03d}.json"
            z = load_json(out)
            assert z["header"] == header(cfg, frame, j, ix, size)
            assert len(z["sums"]) == len(ix) and np.isnan(x[ix]).all()
            x[ix] = z["sums"]
            files[out.name] = sha256_file(out)
            jobs.add(z["job"])
            seconds += z["seconds"]
        assert np.isfinite(x).all() and (x <= 0).all()
        if frame == "anchor":
            a = audit_anchor(x, base)
            for k, r in a.items():
                np.testing.assert_allclose(done["anchor"][k], r, atol=1e-10, rtol=1e-10)
    assert frame == "negative" and files == done["files"]
    dest = v.PATH / "checks" / (folder.name + ".json")
    report = dict(
        cfg=cfg,
        summary=sha256_file(folder / "complete.json"),
        frames=done["frames"],
        anchor=done["anchor"],
        jobs=sorted(jobs),
        seconds=seconds,
        verified=True,
    )
    if check and not dest.exists():
        who = os.environ["SLURM_JOB_ID"]
        assert who not in jobs
        save_json(dest, dict(report, checker=who))
    actual = load_json(dest)
    assert actual.pop("checker") not in jobs and actual == report
    return np.rint(x * h.SCALE).astype(np.int64), length, clip, sha256_file(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(BASE, PUBLIC, *h.ARMS))
    parser.add_argument("seed", type=int)
    opt = parser.parse_args()
    run(opt.arm, opt.seed)
