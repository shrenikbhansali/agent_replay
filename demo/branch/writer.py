"""Train one of the registered adapters and score held-out problems.

This is optional. The list and label check in lists.py does not load a model.
The scored traces for the paired bootstrap remain local to the user.
"""

from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import time

import history

import numpy as np

import mechanics as m
from lists import digest, encoded, LOCK, SEEDS, local_tokenizer


def load_cache(path):
    if digest(path) != LOCK["sample"]["digest"]:
        raise ValueError("Unrecognized local list cache")
    return json.loads(path.read_bytes())


def prompts(cache, tok, cfg):
    r = cfg["reader"]
    outcomes = LOCK["seeds"][r][str(cfg["seed"])]
    # Original order can be one of the two endpoint views. Decode it once.
    where = {}
    inputs = []
    table = {}
    for name, ids, v, claim in m.views(cfg, tok, cache[1]):
        assert claim == outcomes["views"][name]
        order = []
        for key, x in zip(ids, v, strict=True):
            if key is None:
                raise ValueError()
            h = m.hx(x)
            if h not in where:
                where[h] = (len(inputs), key)
                inputs.append(x)
            ix, k = where[h]
            assert inputs[ix] == x and k == key
            order.append(ix)
        assert len(set(order)) == len(cache[1])
        table[name] = order
    return inputs, table


def run(a):
    cache = load_cache(a.cache)
    r = a.reader
    label = a.arm
    assert label != "base" or a.seed == SEEDS[0]
    cfg = dict(
        reader=r,
        seed=a.seed,
        arm=label,
        probe=False,
        limit=8192,
        cap=1536,
        budget=63500,
        batch=32,
    )
    out = a.output / f"{r}_{label}_{a.seed}.npz"
    if out.exists():
        raise FileExistsError(out)
    model_dir = a.inputs / r
    tok = local_tokenizer(a.inputs, r)
    inputs, order = prompts(cache, tok, cfg)
    stats = None
    start = time.monotonic()
    if not a.read:
        import torch
        from transformers import AutoModelForCausalLM

        if not torch.cuda.is_available():
            raise RuntimeError("Use one GPU for training or provide local generations.")
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            device_map={"": 0},
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
        ).eval()
        if label != "base":

            def training(settings, tok):
                if label in history.EXTRA:
                    arms, proof = history.crossed(settings, tok, cache)
                    if a.enrolled:
                        assert encoded(proof) == a.enrolled.read_bytes()
                    assert (
                        proof["arms"][label]["mask"]["longest"]
                        <= model.config.max_position_embeddings
                    )
                    return arms[label], proof
                seq, _, proof = m.prepare(settings, tok, cache)
                proof.pop("configuration")
                assert proof == LOCK["seeds"][r][str(a.seed)]["train"]
                return seq, proof

            model, stats = m.fit(model, tok, cfg, SimpleNamespace(training=training))
            print("Adapter digests", stats["initial"], stats["final"], flush=True)
            model = model.merge_and_unload(safe_merge=True)
        assert model.dtype == torch.bfloat16 and not any(
            "lora_" in n for n, _ in model.named_parameters()
        )
        model.eval()
        before = time.monotonic()
        y = m.infer(model, tok, list(range(len(inputs))), inputs, cfg)
    else:
        # Optional independent rescoring of generations from this same recipe.
        y = json.loads(a.read.read_bytes())
    assert len(inputs) == len(y)
    for i, (item, x) in enumerate(zip(y, inputs, strict=True)):
        assert item["id"] == i and item["n_in"] == len(x)
        assert 1 <= item["n_out"] <= cfg["cap"] and (
            item["ended"] or item["n_out"] == cfg["cap"]
        )
    z = m.scores(cache[1], y, order)
    a.output.mkdir(exist_ok=True, parents=True)
    if a.save:
        assert not a.read
        import transformers

        trace = out.with_suffix(".local.json")
        with trace.open("xb") as f:
            f.write(encoded(y))
        receipt = dict(
            config=cfg,
            train=stats,
            generated=sum(r["n_out"] for r in y),
            unique=len(y),
            encodings=m.hx([m.hx(x) for x in inputs]),
            ordering=m.hx(order),
            elapsed=round(time.monotonic() - start, 3),
            generation=round(time.monotonic() - before, 3),
            digest=digest(trace),
            gpu=torch.cuda.get_device_name(),
            peak=torch.cuda.max_memory_allocated(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
        )
        with out.with_suffix(".json").open("xb") as f:
            f.write(encoded(receipt))
    with out.open("xb") as f:
        np.savez_compressed(f, metadata=m.hx(cfg), **z)
    print(
        label,
        r,
        a.seed,
        "first last original (%)",
        np.mean(z["pass"], 0) * 100,
        flush=True,
    )


def enroll(a):
    cache = load_cache(a.cache)
    tok = local_tokenizer(a.inputs, a.reader)
    cfg = dict(reader=a.reader, seed=a.seed, limit=8192)
    _, proof = history.crossed(cfg, tok, cache)
    with a.result.open("xb") as f:
        f.write(encoded(proof))
    print("Verified", a.reader, a.seed, digest(a.result))


def report(a):
    test = load_cache(a.cache)[1]
    arms = {
        "log": ["Logged", "Draw"],
        "factorial": ["Logged", "Draw", "Restore", "Whole", "Shared"],
        "restore": ["Restore", "Whole"],
        "controls": ["Early", "Late"],
        "all": [*m.ARMS, "base"],
    }[a.panel]
    records = {}
    for label in arms:
        files = SEEDS[: 1 if label == "base" else a.n]
        samples = []
        for seed in files:
            cfg = dict(
                reader=a.reader,
                seed=seed,
                arm=label,
                probe=False,
                limit=8192,
                cap=1536,
                budget=63500,
                batch=32,
            )
            with np.load(
                a.directory / f"{a.reader}_{label}_{seed}.npz", allow_pickle=False
            ) as f:
                assert str(f["metadata"]) == m.hx(cfg)
                samples.append({k: f[k] for k in f.files if k != "metadata"})
        records[label] = {k: np.stack([r[k] for r in samples]) for k in samples[0]}
    out = {}
    for name, mask, metric in (
        ("all", np.ones(len(test), bool), "pass"),
        ("rational", np.array([m.strict_eval(r) for r in test]), "strict"),
    ):
        if not mask.any():
            continue
        rows = [r for t, r in zip(mask, test, strict=True) if t]
        table = m.panel(records, mask, metric)
        table["endpoints"] = {
            v: 100
            * sum(r["jud_idx"] == (0 if v == "first" else r["k"] - 1) for r in rows)
            / len(rows)
            for v in ("first", "last")
        }
        out[name] = table
        print(
            name,
            "paired estimates",
            [(k, c["gap"]) for k, c in table["contrasts"].items()],
            flush=True,
        )
    with a.result.open("xb") as f:
        f.write(encoded(out))


if __name__ == "__main__":
    assert __debug__
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("reader", choices=m.READERS)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("enroll")
    p.add_argument("inputs", type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("result", type=Path)
    p.set_defaults(action=enroll)
    p = sub.add_parser("score")
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("arm", choices=[*m.ARMS, *history.EXTRA, "base"])
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--enrolled", type=Path)
    p.add_argument("--save", action="store_true")
    p.add_argument("--read", type=Path)
    p.set_defaults(action=run)
    p = sub.add_parser("report")
    p.add_argument("directory", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--n", type=int, choices=[1, 3], default=3)
    p.add_argument(
        "--panel",
        choices=["log", "controls", "all", "restore", "factorial"],
        default="log",
    )
    p.set_defaults(action=report)
    a = parser.parse_args()
    a.action(a)
