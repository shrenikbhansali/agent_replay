"""Full-vocabulary greedy generation and eight sequence likelihoods on one fit."""

from itertools import product
import os
from time import monotonic
import argparse

import numpy as np
from tiebench import (
    sha256_file,
    hx,
    load_json,
    save_json,
    git_head_sha,
    assert_privacy_clean,
)
from . import mode_run as d
from . import math_generate

LOCK = "b40224e6f3bc4c5c6a7d8f98d7192b65a992f8cb69574723110dc747cc26b853"
OUT = d.REPORT / "mode_likelihood"
SIZE = {"bird": 460, "spider": 305, "apps": 192}
SCHEMA = ("logp", "head", "at_branch", "min_top_margin")


def trial(mode, reader, arm, seed):
    assert sha256_file(d.ROOT / "prereg/v4_mode_probability.md") == LOCK
    source, train = d.station(mode, reader, arm, seed)
    init = d.enrollment(mode, reader, seed)
    seed1 = d.enrollment(mode, reader, d.SEEDS[0])
    config = dict(
        protocol=LOCK,
        training=train,
        inputs=sha256_file(init),
        prompt_bank_sha=sha256_file(seed1),
        schema=list(SCHEMA),
        source_digests=[
            sha256_file(k) for k in (__file__, d.__file__, math_generate.__file__)
        ],
    )
    assert_privacy_clean(config)
    return d.RUN / "mode_likelihood" / source.name, config


def data(task, cfg, tok):
    mode, reader = cfg["mode"], cfg["reader"]
    assert task in d.SPLITS[mode]
    group = d.sample_bank(task)
    p, _, _, ix = group
    old = load_json(d.enrollment(mode, reader, d.SEEDS[0]))["panels"][task]
    assert p.hashes == old["bank"] and old["n"] == len(ix) == SIZE[task]
    messages = {}
    headings = [d.head(tok, s) for s in d.grid.HEADS]
    for v, items in d.prompts(task, group):
        block = [d.encode(tok, reader, m) for m in items]
        assert old["headers"][v]["digest"] == hx([hx(t) for t in block])
        messages[v] = block
    bodies = []
    for i in ix:
        texts = [p.proposals[m][i] for m in d.PAIR[mode]]
        y = [
            d.names.response(tok, mode, s)
            if s or mode == "python"
            else [tok.eos_token_id]
            for s in texts
        ]
        assert all(
            v[-1] == tok.eos_token_id and tok.eos_token_id not in v[:-1] for v in y
        )
        bodies.append(y)
    lengths = [
        len(messages["free" + str(f)][i]) + 2 + max(map(len, bodies[i]))
        for i in range(len(ix))
        for f in range(2)
    ]
    assert (
        max(lengths)
        <= load_json(d.model_path(reader) / "config.json")["max_position_embeddings"]
    )
    labels = [p.ok[k][ix].astype(int) for k in d.PAIR[mode]]
    assert np.all(labels[0] + labels[1] == 1)
    receipt = dict(
        n=len(ix),
        heads=hx(headings),
        bodies=hx(bodies),
        orig=old,
        longest=max(lengths),
        total=sum(lengths),
        identical=sum(a == b for a, b in bodies),
    )
    assert_privacy_clean(receipt)
    return (
        [messages["free0"], messages["free1"]],
        headings,
        bodies,
        labels[1],
        p.cluster[ix],
        receipt,
    )


def batches(x, cfg):
    order = sorted(range(len(x)), key=lambda i: -len(x[i]))
    k = 0
    while k < len(order):
        bag = order[
            k : k + min(cfg["batch"], max(1, cfg["budget"] // len(x[order[k]])))
        ]
        yield bag
        k += len(bag)


def greedy(model, tok, x, cfg):
    replies = [None] * len(x)
    for batch in batches(x, cfg):
        inp = tok.pad(
            {"input_ids": [x[i] for i in batch]},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(model.device)
        suffix = model.generate(
            **inp,
            max_new_tokens=cfg["cap"],
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for k, row in zip(
            batch, suffix[:, inp.input_ids.shape[1] :].tolist(), strict=True
        ):
            if tok.eos_token_id in row:
                row = row[: row.index(tok.eos_token_id) + 1]
            assert 1 <= len(row) <= cfg["cap"] and (
                row[-1] == tok.eos_token_id or len(row) == cfg["cap"]
            )
            replies[k] = row
    return replies


def divergence(y):
    return next((j + 2 for j, (a, b) in enumerate(zip(*y)) if a != b), 0)


def requests(prompts, heads, bodies):
    n = len(bodies)
    order = sorted(
        product(range(n), range(2)),
        key=lambda z: -(len(prompts[z[1]][z[0]]) + 2 + max(map(len, bodies[z[0]]))),
    )
    todo = []
    width = 0
    for i, f in order:
        for h, b in product(range(4), range(2)):
            answer = heads[h] + bodies[i][b]
            ex = prompts[f][i] + answer[:-1]
            width = max(width, len(ex))
            if todo and (width * (len(todo) + 1) > 17500 or len(todo) >= 32):
                yield todo
                todo = []
                width = len(ex)
            todo.append(((i, f, h, b), ex, answer, divergence(bodies[i])))
    if todo:
        yield todo


def score(model, tok, todo, single=False):
    import torch

    width = max(len(x) for key, x, y, j in todo)
    inp = torch.tensor(
        [x + [tok.pad_token_id] * (width - len(x)) for key, x, y, j in todo],
        device=model.device,
    )
    if single:
        assert len(todo) == 1
        logits = model(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            logits_to_keep=len(todo[0][2]),
            use_cache=False,
        ).logits[0]
        hidden = logits
    else:
        # Causal right padding never lies in a scored prefix. Project only
        # the tokens predicting the reply via the same, unmerged LM head.
        t = model.model(input_ids=inp, use_cache=False).last_hidden_state
        hidden = torch.cat(
            [t[i, len(x) - len(y) : len(x)] for i, (_, x, y, j) in enumerate(todo)]
        )
    target = torch.tensor(
        [a for k, x, y, j in todo for a in y], device=model.device, dtype=torch.long
    )
    assert len(target) == len(hidden)
    chunks = []
    for a, b in zip(hidden.split(192), target.split(192), strict=True):
        z = (a if single else model.lm_head(a)).float()
        prob = z.log_softmax(-1)
        chosen = prob.gather(1, b[:, None])[:, 0]
        chunks.append(torch.stack([chosen, chosen - prob.amax(-1)], 1))
    v = torch.cat(chunks).double().cpu().numpy()
    assert np.isfinite(v).all() and v.max() <= 1e-6
    offset = 0
    out = []
    for key, x, y, j in todo:
        part = v[offset : offset + len(y)]
        offset += len(y)
        out.append([part[:, 0].sum(), part[0, 0], part[j, 0], part[:, 1].min()])
    return out


def anchors(n):
    return np.random.default_rng(162401).choice(n, 4, replace=False).tolist()


def likelihood(model, tok, x, h, b):
    n = len(b)
    values = np.full((n, 2, 4, 2, len(SCHEMA)), np.nan)
    ix = anchors(n)
    fresh = np.full_like(values[ix], np.nan)
    start = monotonic()
    for k, batch in enumerate(requests(x, h, b)):
        for (ids, seq, y, j), v in zip(batch, score(model, tok, batch), strict=True):
            i, f, u, r = ids
            assert np.isnan(values[ids]).all()
            values[ids] = v
            if i in ix:
                fresh[ix.index(i), f, u, r] = score(
                    model, tok, [(ids, seq, y, j)], True
                )[0]
        if k % 100 == 0:
            print("logprob batches", k, round(monotonic() - start, 2), flush=True)
    assert np.isfinite(values).all() and np.isfinite(fresh).all()
    return values, fresh


def run(mode, reader, arm, seed):
    import torch
    import transformers

    folder, contract = trial(mode, reader, arm, seed)
    out = folder / "complete.json"
    if out.is_file():
        assert load_json(out)["config"] == contract
        return
    folder.mkdir(parents=True, exist_ok=True)
    t = monotonic()
    job = os.environ["SLURM_JOB_ID"]
    model, tok = math_generate.load_model(reader)
    cfg = contract["training"]
    model, stats = d.nr.fit(model, tok, cfg, d)
    model.eval()
    base = model.get_base_model()
    assert any("lora_" in name for name, _ in base.named_parameters())
    tok.padding_side = "left"
    tasks = {}
    with torch.inference_mode():
        for task in d.SPLITS[mode]:
            x, h, b, _, _, receipt = data(task, cfg, tok)
            print("start", task, receipt["n"], receipt["longest"], flush=True)
            stamp = monotonic()
            output = [greedy(model, tok, v, cfg) for v in x]
            mid = monotonic()
            print("generation", task, round(mid - stamp, 2), flush=True)
            a, z = likelihood(base, tok, x, h, b)
            f = folder / f"{task}_{job}.npz"
            np.savez_compressed(f, values=a, anchors=z)
            digest = save_json(
                folder / f"{task}_{job}.json", output, privacy_check=False
            )
            tasks[task] = dict(
                data=receipt,
                free_sha=digest,
                score_sha=sha256_file(f),
                decode_seconds=mid - stamp,
                score_seconds=monotonic() - mid,
            )
            print("finished", task, round(monotonic() - stamp, 2), flush=True)
    assert d.nr.weights(model) == stats["final"]
    assert contract == trial(mode, reader, arm, seed)[1]
    save_json(
        out,
        dict(
            config=contract,
            train=stats,
            head=git_head_sha(),
            tasks=tasks,
            job=job,
            software=[str(torch.__version__), str(transformers.__version__)],
            gpu=torch.cuda.get_device_name(),
            peak=torch.cuda.max_memory_allocated(),
            seconds=monotonic() - t,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=d.SPLITS)
    cli.add_argument("reader", choices=d.READERS)
    cli.add_argument("arm", choices=d.ARMS)
    cli.add_argument("seed", type=int, choices=d.SEEDS)
    run(**vars(cli.parse_args()))
