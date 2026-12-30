"""Batched inference primitives and data-free GPU validation for recognition-2."""

import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from transformers import LogitsProcessorList

from tiebench import hx, sha256_file
from .math_generate import load_model, make_inputs
from . import RUN

OUT = RUN / "recognition-2"


def setup():
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(253001)


def seed(domain, phase, bank, group, stream, *parts):
    return int(
        hx(["recognition-2", phase, domain, bank, group, stream, *parts])[:16], 16
    )


def render(tok, key, messages):
    flags = {"enable_thinking": False} if key in ("qwen3", "q314", "gemma412") else {}
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **flags
    )


class Nucleus:
    """One PCG64 stream per problem/draw. Sorted categorical inverse CDF.

    Greedy generation consumes our one-hot choice. The random uniforms are
    independent of padding, completion lengths, batch order and retry timing.
    """

    def __init__(self, seeds, width, cap, device):
        self.u = torch.as_tensor(
            np.stack([np.random.default_rng(x).random(cap) for x in seeds]),
            device=device,
            dtype=torch.float32,
        )
        self.width = width

    def __call__(self, input_ids, scores):
        values, indices = torch.sort(
            scores.float() / 0.7, dim=-1, descending=True, stable=True
        )
        cdf = values.softmax(-1).cumsum(-1)
        cut = torch.searchsorted(cdf, torch.full_like(cdf[:, :1], 0.95))
        mass = cdf.gather(1, cut)
        draw = self.u[:, input_ids.shape[1] - self.width].unsqueeze(-1) * mass
        which = torch.searchsorted(cdf, draw.contiguous())
        return torch.full_like(scores, -torch.inf).scatter_(
            1, indices.gather(1, which), 0.0
        )


@torch.inference_mode()
def propose(model, tok, texts, seeds, cap):
    if len(seeds) != len(texts) or len(set(seeds)) != len(seeds):
        raise ValueError("need independent seeds")
    inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        model.device
    )
    width = inputs["input_ids"].shape[1]
    if width + cap > 8192:
        raise ValueError("proposal context")
    processor = Nucleus(seeds, width, cap, model.device)
    stops = model.generation_config.eos_token_id
    stop_ids = set(stops if isinstance(stops, list) else [stops]) | {tok.eos_token_id}
    stop_ids.discard(None)
    ids = model.generate(
        **inputs,
        max_new_tokens=cap,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        logits_processor=LogitsProcessorList([processor]),
        repetition_penalty=1.0,
        eos_token_id=sorted(stop_ids),
        pad_token_id=tok.pad_token_id,
    )[:, width:].tolist()
    out = []
    for row in ids:
        stop = next((i for i, t in enumerate(row) if t in stop_ids), len(row))
        out.append(
            dict(
                text=tok.decode(
                    row[:stop],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                ),
                n=stop,
                stop=row[stop] if stop < len(row) else None,
                token_digest=hx(row[:stop]),
            )
        )
    return out


def encode_options(tok, prompt, choices):
    base = tok.encode(prompt, add_special_tokens=False)
    seqs = []
    for tail in choices:
        joint = tok.encode(prompt + tail, add_special_tokens=False)
        if joint[: len(base)] != base or len(joint) == len(base):
            raise ValueError("token boundary at assistant start")
        seqs.append(joint[len(base) :] + [tok.eos_token_id])
    return base, seqs


@torch.inference_mode()
def score(model, tok, texts, choices=("1", "2")):
    # Right padding, no masked interior. Only evaluate logits at suffix positions.
    pairs = [encode_options(tok, t, choices) for t in texts]
    seqs = [(base, tail) for base, tails in pairs for tail in tails]
    width = max(len(p) + len(t) - 1 for p, t in seqs)
    if width + 1 > 8192:
        raise ValueError("choice context")
    ids = torch.tensor(
        [
            p + t[:-1] + [tok.pad_token_id] * (width + 1 - len(p) - len(t))
            for p, t in seqs
        ],
        device=model.device,
    )
    loc = [
        (row, len(p) - 1 + i, token)
        for row, (p, t) in enumerate(seqs)
        for i, token in enumerate(t)
    ]
    rows, positions, targets = torch.tensor(loc, device=model.device).T
    unique, where = positions.unique(return_inverse=True)
    logits = model(input_ids=ids, logits_to_keep=unique, use_cache=False).logits[
        rows, where
    ]
    ll = logits.float().log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    result = torch.zeros(len(seqs), device=model.device).index_add_(0, rows, ll)
    if not result.isfinite().all():
        raise ValueError("nonfinite choices")
    return result.view(len(texts), len(choices)).cpu().numpy()


def teacher(q, a, b, rev=False):
    i, j = ("2", "1") if rev else ("1", "2")
    text = (
        f"Which solution is most likely to give the correct final answer? Reply only with the number 1 or 2."
        f"\n\nProblem\n{q}\n\nSolution {i}\n{a}\n\nSolution {j}\n{b}"
    )
    return [{"role": "user", "content": text}]


def recognize(q, a, rev=False, secondary=False):
    yes, no = ("2", "1") if rev else ("1", "2")
    query = "Does this solution give the correct final answer?"
    if secondary:
        query = "Is the final answer in this solution wrong?"
        yes, no = no, yes
    return [
        {
            "role": "user",
            "content": f"{query} Reply {yes} for yes or {no} for no. Give only the number."
            f"\n\nProblem\n{q}\n\nProposed solution\n{a}",
        }
    ]


def fixture(key):
    # Invented small arithmetic is for implementation checks only.
    setup()
    start = time.monotonic()
    model, tok = load_model(key)
    loaded = time.monotonic()
    problems = [
        f"A carton has {i} markers. How many markers are in {i+1} such cartons?"
        for i in range(5, 13)
    ]
    proposals = [render(tok, key, make_inputs({"question": q})) for q in problems]
    examples = [
        render(tok, key, teacher(q, str(i * (i + 1)), str(i * i), i % 2))
        for i, q in enumerate(problems, 5)
    ]
    examples += [
        render(tok, key, recognize(q, str(i * i), i % 2, i % 3 == 0))
        for i, q in enumerate(problems, 5)
    ]
    torch.cuda.reset_peak_memory_stats()
    test = score(model, tok, examples[:4])
    # Compare to a naive teacher-forced likelihood including termination.
    naive = []
    with torch.inference_mode():
        for x in examples[:4]:
            base, options = encode_options(tok, x, ("1", "2"))
            pair = []
            for t in options:
                ids = torch.tensor([base + t[:-1]], device=model.device)
                z = (
                    model(input_ids=ids, use_cache=False)
                    .logits[0, -len(t) :]
                    .float()
                    .log_softmax(-1)
                )
                pair.append(z[torch.arange(len(t)), t].sum().item())
            naive.append(pair)
    discrepancy = float(np.max(np.abs(test - naive)))
    if discrepancy > 0.35:
        raise ValueError(("unexpected batched scoring discrepancy", discrepancy))
    long = [
        render(
            tok,
            key,
            teacher(q, "The product has two factors. " * 55, "We can multiply. " * 55),
        )
        for q in problems[:4]
    ]
    score(model, tok, examples[8:])
    tic = time.monotonic()
    score(model, tok, long)
    sec = time.monotonic() - tic
    draw = None
    if key in ("gr8", "phi14"):
        seeds = [
            seed("math", "fixture", 1, hx(q), "proposal", key, 0) for q in problems
        ]
        tic = time.monotonic()
        a = propose(model, tok, proposals, seeds, 128)
        elapsed = time.monotonic() - tic
        b = propose(model, tok, proposals, seeds, 128)
        draw = dict(
            repeat_identical=a == b,
            seconds=elapsed,
            tokens=sum(x["n"] for x in a),
            stops=sum(x["stop"] is not None for x in a),
        )
        if a != b:
            print(
                "repeat check",
                [(x["n"], y["n"], x == y) for x, y in zip(a, b)],
                flush=True,
            )
            raise ValueError("sample changed across identical batches")
    report = dict(
        model=key,
        job=os.environ["SLURM_JOB_ID"],
        device=torch.cuda.get_device_name(),
        code=sha256_file(Path(__file__)),
        load_seconds=loaded - start,
        fixture_only=True,
        score_batch_4_seconds=sec,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        max_bf16_ll_error=discrepancy,
        choice_tokens=[len(t) for t in options],
        draw=draw,
    )
    print(report, flush=True)
    folder = OUT / "fixtures"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{key}-{report['job']}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    fixture(p.parse_args().model)
