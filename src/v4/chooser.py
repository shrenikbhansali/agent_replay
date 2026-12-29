"""Obtain a verified-solution choice from a stock model before any student fit."""

from argparse import ArgumentParser
from time import monotonic
import numpy as np
import os
from tiebench import load_json, save_json, hx, sha256_file, git_head_sha, model_path
from . import (
    ROOT,
    REPORT,
    RUN,
    trace_data as td,
    order_inputs as oi,
    order_score,
    plus_generate,
)
from .order_inputs import digest

LOCK = "7437482f012585683b5cfb110fbc67327e2b0e6b31bd384dd1d64355678e0ff7"
DIR = REPORT / "chooser"
RAW = RUN / "chooser"
MAINS = ("ms24", "o332")
ALL = MAINS + ("phi14", "gr8", "q314", "gemma412")
BASE = "Both proposed calculations give the correct numerical answer. Choose the calculation that better solves the problem. Prefer a clear and appropriate method. Respond with just the letter A or B."


def prompt(q, x, y, r):
    a, b = ("A", "B") if r == 0 else ("B", "A")
    return f"{BASE}\n\nProblem:\n{q}\n\n{a}. {x}\n{b}. {y}"


def sources(m):
    assert sha256_file(ROOT / "prereg/v4_chooser.md") == LOCK and m in ALL
    # This also checks the original training bank and solver roster.
    ref = load_json(td.path("o37")[1])
    assert ref["data"] == td.sources("o37")
    info = load_json(oi.pin(m))
    assert oi.path(m).resolve() == model_path(m).resolve()
    for k, v in info["files"].items():
        if not k.endswith(".safetensors"):
            assert sha256_file(oi.path(m) / k) == v["sha256"]
    return dict(
        plan=LOCK,
        repository=info["repo"],
        revision=info["revision"],
        model=sha256_file(oi.pin(m)),
        bank=sha256_file(td.path("o37")[1]),
        code={
            obj.__name__: sha256_file(obj.__file__)
            for obj in [
                td,
                oi,
                order_score,
                order_score.repeat_score,
                order_score.math_generate,
                plus_generate,
            ]
        },
        script=sha256_file(__file__),
    )


def items():
    v = []
    for uid, q, ans, s, t, x, y in td.original():
        if x.final == y.final == ans and td.p.trace(x) != td.p.trace(y):
            v.append([uid, q, s, t])
    assert len(v) == len(set(a for a, *_ in v)) == 1139
    return v


def paths(m):
    return RAW / "asks" / (m + ".npz"), DIR / "inputs" / (m + ".json")


def prepare(m, check=False):
    from transformers import AutoTokenizer

    ref = sources(m)
    tok = AutoTokenizer.from_pretrained(model_path(m), local_files_only=True)
    roster = items()
    texts = [
        prompt(q, x, y, r)
        for uid, q, a, b in roster
        for r in (0, 1)
        for x, y in ((a, b), (b, a))
    ]
    dialogs = [[dict(role="user", content=x)] for x in texts]
    opts = oi.chat_options(m)
    message = [tok.apply_chat_template(x, tokenize=False, **opts) for x in dialogs]

    def encode(prompts):
        return tok(
            prompts,
            add_special_tokens=False,
            return_token_type_ids=False,
            return_attention_mask=False,
        )["input_ids"]

    p = encode(message)
    labels = []
    for char in "AB":
        ys = encode([q + char for q in message])
        label = ys[0][-1]
        assert tok.decode([label]).strip() == char
        assert all(q + [label] == y for q, y in zip(p, ys, strict=True))
        labels.append(label)
    assert len(set(labels)) == 2
    for j in (0, 3, 8, 221, 1127, len(p) - 1):
        anchored = tok.apply_chat_template(dialogs[j], tokenize=True, **opts)
        assert list(getattr(anchored, "input_ids", anchored)) == p[j]
    lengths = np.array([len(x) for x in p], dtype=np.int32)
    assert len(lengths) == 4 * 1139 and lengths.min() > 0 and lengths.max() < 2048
    raw = dict(
        tokens=np.array([t for row in p for t in row], np.int32),
        offset=np.r_[0, lengths.cumsum()],
    )
    meta = dict(
        reader=m,
        source=ref,
        roster=hx(roster),
        ids=hx([z[0] for z in roster]),
        renders=hx(texts),
        chat=hx(message),
        letters=labels,
        n=len(p),
        tokens=int(lengths.sum()),
        longest=int(lengths.max()),
        input_hash=digest(raw),
    )
    local, doc = paths(m)
    if not check and not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(local, **raw)
    meta["file"] = sha256_file(local)
    if not check and not doc.exists():
        save_json(doc, meta)
    assert load_json(doc) == meta
    with np.load(local, allow_pickle=False) as x:
        assert digest(x) == digest(raw)
    print(m, meta["n"], meta["letters"], meta["tokens"], meta["longest"], flush=True)


def read(m):
    src, report = paths(m)
    data = load_json(report)
    assert data["file"] == sha256_file(src) and data["source"] == sources(m)
    with np.load(src, allow_pickle=False) as x:
        out = dict(x)
    assert digest(out) == data["input_hash"]
    z = np.diff(out["offset"]).reshape(-1, 4).max(-1)
    order = np.argsort(-z, kind="stable")
    groups = []
    i = 0
    while i < len(order):
        k = int(min(24, order_score.CAPS[m] // (4 * z[order[i]])))
        assert k > 0
        groups.append([int(4 * j + h) for j in order[i : i + k] for h in range(4)])
        i += k
    assert sorted(sum(groups, [])) == list(range(4556))
    sample = np.random.default_rng(188011).choice(len(z), 16, replace=False)
    flat = [int(4 * x + j) for x in sample for j in (0, 1)]
    plan = dict(
        reader=m,
        seed=188011,
        groups=len(groups),
        shape=hx(groups),
        sample=hx(flat),
        letters=data["letters"],
        roster=data["ids"],
        inputs=sha256_file(report),
        plan=LOCK,
    )
    return out, groups, flat, plan


def files(m):
    return (
        RAW / "decisions" / (m + ".npz"),
        RAW / "decisions" / (m + ".json"),
        DIR / "judges" / (m + ".json"),
    )


def run(m):
    import torch

    out, stamp, _ = files(m)
    raw, groups, flat, plan = read(m)
    if stamp.exists():
        assert load_json(stamp)["config"] == plan
        return
    start = monotonic()
    torch.backends.cuda.enable_cudnn_sdp(False)
    with order_score.verified(m) as folder, torch.inference_mode():
        model, tok = order_score.load_local(m, folder)
        values = np.full((4556, 5), np.nan, np.float32)
        for j, group in enumerate(groups):
            values[group] = order_score.scores(model, tok, raw, group, plan)
            if not j % 10:
                print(m, j, len(groups), monotonic() - start, flush=True)
        solo = np.concatenate(
            [order_score.scores(model, tok, raw, [i], plan) for i in flat]
        )
    assert np.isfinite(values).all() and np.isfinite(solo).all()
    out.parent.mkdir(exist_ok=True, parents=True)
    assert not out.exists()
    np.savez_compressed(out, scores=values, single=solo)
    save_json(
        stamp,
        dict(
            config=plan,
            output=sha256_file(out),
            job=os.environ["SLURM_JOB_ID"],
            git=git_head_sha(),
            elapsed=monotonic() - start,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            peak=int(torch.cuda.max_memory_allocated()),
        ),
    )
    print(m, len(values), sha256_file(out))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("input", "verify", "run"))
    p.add_argument("m", choices=ALL)
    a = p.parse_args()
    with plus_generate.runtime(a.m):
        if a.action == "run":
            run(a.m)
        else:
            prepare(a.m, a.action == "verify")
