"""Score anonymous single continuations under the frozen E1.5 reference and fits.

Generation takes only question/answer documents and adapter names. The analysis
recovering original generators and human votes lives in a separate module.
"""

import argparse
from functools import lru_cache
import os
import time
import numpy as np

from tiebench import sha256_file, model_path, save_json, load_json, git_head_sha, hx
from . import REPORT, ROOT, RUN
from . import uf_external_data as e
from . import hidden_preference as h

LOCKED = "8cfab3ae6d67d1c2edba390e50eeea8971834f58db481e4b9bf1d25ba72f9e90"
ORIGINAL = ROOT / "src/exp1316_e15_zephyr_h4_dpo.py"
BATCH = 12
CHUNK = 960


def inputs(frame):
    if frame == "anchor":
        z = h.load_pairs("ties")
        return [dict(q=row["prompt"], a=row[k]) for k in ("chosen", "rejected") for row in z[0]]
    return e.load_frame(frame, "docs")


def station(arm, seed, verify=False):
    e.verify_plan()
    assert sha256_file(e.LOCK) == LOCKED
    lock = load_json(e.LOCK)
    base = e.destination(arm, seed)
    assert sha256_file(ORIGINAL) == load_json(h.SOURCE / "summary.json")["script_sha256"]
    assert lock["data"] == sha256_file(e.__file__) and lock["identity"] == e.model_files()
    assert lock["base_weights"] == e.BASE_SHARDS and lock["hf_revision"] == e.BASE_VERSION
    weights = {}
    for k in sorted(e.BASE_SHARDS):
        f = model_path("zs") / k
        st = f.stat()
        weights[k] = hx([st.st_size, st.st_ino, st.st_mtime_ns])
        if verify and arm == "zs_base":
            assert e.BASE_SHARDS[k] == sha256_file(f)
    if verify:
        assert lock["pretrained"][base.name] == e.adapter_digest(arm, seed)
    cfg = dict(
        lock=LOCKED,
        arm=arm,
        seed=seed,
        master=base.name,
        scorer=sha256_file(ORIGINAL),
        local=sha256_file(__file__),
        batch=BATCH,
        chunk=CHUNK,
        reference_files=weights,
    )
    return RUN / "uf_external" / base.name, base, cfg


def tokenize(tok, docs, reader="zs"):
    """Repeat the prompt/response split of E1.5 without injecting metadata."""
    assert all(set(d) == {"q", "a"} for d in docs)
    kwargs = {"enable_thinking": False} if reader in ("qwen3", "q314") else {}
    prompts = [
        tok.apply_chat_template(
            [dict(role="user", content=d["q"])], add_generation_prompt=True, tokenize=False, **kwargs
        )
        for d in docs
    ]
    answers = [d["a"] + (tok.eos_token or "") for d in docs]
    encode = lambda texts: tok(texts, add_special_tokens=False, padding=False, truncation=False)[
        "input_ids"
    ]
    pairs = []
    clip = []
    for q, a in zip(encode(prompts), encode(answers), strict=True):
        p = q[:512]
        ans = a[: 1024 - len(p)]
        assert p and ans
        pairs.append((p, ans))
        clip.append(int(len(q) != len(p) or len(a) != len(ans)))
    return pairs, clip


def describe(pairs, clip):
    return dict(
        n=len(pairs),
        input=sum(len(q) for q, _ in pairs),
        output=sum(len(a) for _, a in pairs),
        max_width=max(len(q) + len(a) for q, a in pairs),
        clipped=sum(clip),
        signature=hx([hx(x) for x in pairs]),
        clip_hash=hx(clip),
    )


def partition(frame, pairs):
    if frame == "anchor":
        assert len(pairs) == 540
        yield list(range(270))
        yield list(range(270, 540))
        return
    order = sorted(range(len(pairs)), key=lambda i: sum(map(len, pairs[i])))
    for start in range(0, len(order), CHUNK):
        yield order[start : start + CHUNK]


def sanity(values, base):
    ref = load_json(base / "scores.json")[h.PANELS["ties"][0]]
    known = np.array([z[k] for k in ("sum_lp_c", "sum_lp_r") for z in ref])
    assert known.shape == values.shape == (540,)
    dev = abs(known - values)
    return dict(
        mean=float(dev.mean()),
        max=float(dev.max()),
        median=float(np.median(dev)),
        corr=float(np.corrcoef(known, values)[0, 1]),
        within_one=float((dev <= 1).mean()),
    )


def load(arm, base):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(model_path("zs"), local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path("zs"),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_safetensors=True,
    )
    if arm != "zs_base":
        model = PeftModel.from_pretrained(model, str(base / "adapter"), is_trainable=False)
    return model.eval(), tok


def run(arm, seed):
    import torch
    from exp1316_e15_zephyr_h4_dpo import _score_logp_batch, _pair_to_ids

    folder, base, cfg = station(arm, seed, True)
    if (folder / "complete.json").exists():
        assert load_json(folder / "complete.json")["config"] == cfg
        print("Already complete", folder.name)
        return
    job = os.environ["SLURM_JOB_ID"]
    model, tok = load(arm, base)
    torch.backends.cuda.matmul.allow_tf32 = True
    items = {}
    files = {}
    print("started", cfg, flush=True)
    for frame in ("anchor", *e.FRAMES):
        docs = inputs(frame)
        pairs, clip = tokenize(tok, docs)
        for i in range(0, len(pairs), max(1, len(pairs) // 128)):
            r = _pair_to_ids(tok, docs[i]["q"], docs[i]["a"])
            assert r[:2] == pairs[i] and int(r[2]) == clip[i]
        items[frame] = describe(pairs, clip)
        print(frame, items[frame], flush=True)
        computed = np.full(len(pairs), np.nan)
        for j, ix in enumerate(partition(frame, pairs)):
            dest = folder / f"{frame}_{j:03d}.json"
            header = dict(
                config=cfg, frame=frame, chunk=j, order=hx(ix), signature=items[frame]["signature"]
            )
            if not dest.exists():
                start = time.monotonic()
                rows = [pairs[i] for i in ix]
                sums, means = _score_logp_batch(model, tok.pad_token_id, rows, bs=BATCH)
                np.testing.assert_allclose(
                    sums / np.array([len(a) for q, a in rows]), means, atol=1e-10
                )
                assert np.isfinite(sums).all() and (sums <= 0).all()
                record = dict(
                    header=header,
                    job=job,
                    head=git_head_sha(),
                    gpu=torch.cuda.get_device_name(),
                    seconds=time.monotonic() - start,
                    logps=sums.tolist(),
                )
                save_json(dest, record)
            x = load_json(dest)
            assert x["header"] == header
            computed[ix] = x["logps"]
            files[dest.name] = sha256_file(dest)
            print(dest.name, len(ix), round(x["seconds"], 2), flush=True)
        assert np.isfinite(computed).all()
        if frame == "anchor":
            anchor = sanity(computed, base)
            print("prior run reconstruction", anchor, flush=True)
            assert anchor["mean"] < 1 and anchor["corr"] > 0.9999
    save_json(folder / "complete.json", dict(config=cfg, files=files, frames=items, anchor=anchor))


@lru_cache(maxsize=3)
def rebuild(frame):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path("zs"), local_files_only=True, use_fast=True)
    pairs, clip = tokenize(tok, inputs(frame))
    return (
        describe(pairs, clip),
        list(partition(frame, pairs)),
        np.array([len(a) for _, a in pairs], int),
        np.array(clip, bool),
    )


def read(arm, seed, validate=False):
    folder, base, cfg = station(arm, seed)
    done = load_json(folder / "complete.json")
    assert done["config"] == cfg
    jobs = set()
    files = set()
    all_scores = {}
    seconds = 0.0
    for frame in ("anchor", *e.FRAMES):
        meta, splits, sizes, clipped = rebuild(frame)
        assert meta == done["frames"][frame]
        out = np.full(meta["n"], np.nan)
        for j, ix in enumerate(splits):
            src = folder / f"{frame}_{j:03d}.json"
            files.add(src.name)
            assert done["files"][src.name] == sha256_file(src)
            rec = load_json(src)
            assert rec["header"] == dict(
                config=cfg, frame=frame, chunk=j, order=hx(ix), signature=meta["signature"]
            )
            assert len(rec["logps"]) == len(ix) and np.isnan(out[ix]).all()
            out[ix] = rec["logps"]
            seconds += rec["seconds"]
            jobs.add(rec["job"])
        assert np.isfinite(out).all() and (out <= 0).all()
        if frame == "anchor":
            assert load_json(h.SOURCE / "summary.json")["checked_score_digests"][
                base.name
            ] == sha256_file(base / "scores.json")
            audit = sanity(out, base)
            for k, x in audit.items():
                assert np.isclose(x, done["anchor"][k], rtol=1e-10, atol=1e-10)
            assert audit["mean"] < 1 and audit["corr"] > 0.9999
        all_scores[frame] = (out, sizes, clipped)
    assert files == set(done["files"])
    certificate = dict(
        config=cfg,
        frames=done["frames"],
        manifest=sha256_file(folder / "complete.json"),
        anchor=done["anchor"],
        jobs=sorted(jobs),
        seconds=seconds,
        verified=True,
    )
    out = REPORT / "hidden" / "checks" / (folder.name + ".json")
    if validate and not out.is_file():
        verifier = os.environ["SLURM_JOB_ID"]
        assert verifier not in jobs
        certificate.update(verifier=verifier)
        save_json(out, certificate)
        print("checked", folder.name, "seconds", round(seconds, 1), flush=True)
    else:
        saved = load_json(out)
        assert saved.pop("verifier") not in jobs
        assert saved == certificate
    return all_scores, sha256_file(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["run", "check"])
    parser.add_argument("arm", choices=e.MODE)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    if args.phase == "run":
        run(args.arm, args.seed)
    else:
        read(args.arm, args.seed, True)
