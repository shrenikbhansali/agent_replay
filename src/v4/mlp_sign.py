"""Measure which orientation a frozen-head adapter favors without running the model."""

import argparse
import os
import time
from hashlib import sha256

import numpy as np

from tiebench import load_json, save_json, sha256_file, model_path, hx
from tiebench import adapters as ad
from . import ROOT, REPORT
from . import (
    blind_probe as bp,
    uf_bank as b,
    uf_design as d,
    uf_dpo as fit,
    uf_lexical as lex,
    uf_free as free,
    context_fit as ctx,
)

PRE = "f6f1231919a855d34e5c62463a40bb2f36161e90b68e292e21a3d23ba6de2860"
TRIALS = ("natural", "short", "full", "bridge", "unseen")


def state(root):
    """Open only the requested final tensors from the local safetensors files."""
    import torch
    from safetensors import safe_open

    conf = load_json(root / "config.json")
    assert conf["model_type"] in ("qwen3", "mistral", "olmo3")
    assert conf["hidden_act"] == "silu" and not conf.get("mlp_bias", False)
    assert not conf.get("tie_word_embeddings", False)
    post = conf["model_type"] == "olmo3"
    base = "model.layers." + str(conf["num_hidden_layers"] - 1) + "."
    idx = root / "model.safetensors.index.json"
    lookup = load_json(idx)["weight_map"]
    hidden = conf["hidden_size"]
    mid = conf["intermediate_size"]
    vocab = conf["vocab_size"]
    signatures = {}

    def read(k, shape):
        path = root / lookup[k]
        assert path.parent == root
        with safe_open(path, framework="pt", device="cpu") as f:
            tensor = f.get_tensor(k)
            assert tensor.dtype in (torch.float16, torch.float32, torch.bfloat16)
            assert tuple(tensor.shape) == shape
            signatures[k] = sha256(tensor.view(torch.uint8).numpy().data).hexdigest()
            return tensor.double().numpy()

    start = time.monotonic()
    gamma = read("model.norm.weight", (hidden,))
    variance = np.ones(hidden)
    if post:
        gamma *= read(base + "post_feedforward_layernorm.weight", (hidden,))
    else:
        variance = read(base + "post_attention_layernorm.weight", (hidden,)) ** 2
    layer = base + "mlp."
    parts = [read(layer + k + "_proj.weight", (mid, hidden)) for k in ("gate", "up")]
    parts.append(read(layer + "down_proj.weight", (hidden, mid)))
    parts.extend([variance, gamma])

    def project(directions):
        assert directions.shape[0] == hidden and np.isfinite(directions).all()
        out = np.zeros((directions.shape[1], vocab))
        name = "lm_head.weight"
        file = root / lookup[name]
        assert file.parent == root
        h = sha256()
        with safe_open(file, framework="pt", device="cpu") as f:
            matrix = f.get_slice(name)
            assert tuple(matrix.get_shape()) == (vocab, hidden)
            for offset in range(0, vocab, 4096):
                row = slice(offset, min(vocab, offset + 4096))
                w = matrix[row]
                assert w.dtype in (torch.float16, torch.float32, torch.bfloat16)
                h.update(w.view(torch.uint8).numpy().data)
                out[:, row] = (w.double().numpy() @ directions).T
        signatures[name] = h.hexdigest()
        assert np.isfinite(out).all()
        return out

    meta = dict(
        index=sha256_file(idx),
        config=sha256_file(root / "config.json"),
        tensors=signatures,
        start_seconds=round(time.monotonic() - start, 3),
    )
    return layer, vocab, parts, meta, project


def factors(directory, prefix):
    from safetensors import safe_open

    cfg = load_json(directory / "adapter_config.json")
    assert cfg["bias"] == "none" and cfg["peft_type"] == "LORA"
    assert not any(
        cfg.get(k)
        for k in (
            "modules_to_save",
            "use_dora",
            "use_rslora",
            "fan_in_fan_out",
            "alpha_pattern",
            "rank_pattern",
        )
    )
    assert "lm_head" not in cfg["target_modules"]
    rank = cfg["r"]
    multiplier = cfg["lora_alpha"] / rank
    assert multiplier > 0
    prefix = "base_model.model." + prefix
    result = {}
    with safe_open(
        directory / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as f:
        assert not any("lm_head" in k or "embed_tokens" in k for k in f.keys())
        for stem in ("gate", "up", "down"):
            name = prefix + stem + "_proj."
            a, bmat = (
                f.get_tensor(name + q + ".weight").double().numpy()
                for q in ("lora_A", "lora_B")
            )
            assert a.shape[0] == bmat.shape[1] == rank
            result[stem] = bmat * multiplier, a
    return result


def answer(a, i):
    o = a["offset"]
    y = a["tokens"][o[i] + a["q"][i] : o[i + 1]]
    assert len(y) > 0
    return y


def counts(docs, v):
    vals = np.concatenate(docs)
    assert np.min(vals) >= 0 and np.max(vals) < v
    return np.bincount(vals, minlength=v)


def binary(a, ids, v):
    assert ids.ndim == 2 and ids.shape[1] == 2
    return tuple(counts([answer(a, i) for i in col], v)[None, :] for col in ids.T)


def bridge(a, v):
    grouped = {g: [] for g in d.G}
    for ids, row in zip(a["bridge"], d.read("bridge"), strict=True):
        if not row["tie"]:
            continue
        x, y = row["sources"]
        assert (x in d.G) != (y in d.G)
        src = x if x in d.G else y
        grouped[src].append(ids if x in d.G else ids[::-1])
    assert all(len(arr) == 256 for arr in grouped.values())
    hist = np.stack(
        [np.stack(binary(a, np.array(grouped[g]), v))[:, 0, :] for g in d.G]
    )
    external = {g: {} for g in d.G}
    for ids, row in zip(
        a["alpaca"], d.banks.load_frame("alpaca", "pairs"), strict=True
    ):
        for name, i in zip(row["models"], ids, strict=True):
            if name in d.G:
                assert external[name].setdefault(row["group"], int(i)) == int(i)
    sets = [set(x.keys()) for x in external.values()]
    assert len(sets[0]) == 796 and all(z == sets[0] for z in sets)
    table = np.array(
        [counts([answer(a, i) for i in external[g].values()], v) for g in d.G]
    )
    return {
        "training": (hist[:, 0], hist[:, 1]),
        "directory": (table, np.broadcast_to(table.mean(0), table.shape)),
    }


def inputs(r, task, v):
    if task in ("short", "full"):
        assert r != "zs"
        loader = ctx.t if task == "short" else ctx.bank
        a, _, proof = loader.read(r)
        return dict(training=binary(a, a["inverted"][:, ::-1], v)), proof
    if r == "zs":
        assert task == "natural"
        lex.verify()
        rows, proof = lex.training()
        assert proof == load_json(lex.LOCK)["train"]
        return dict(
            training=tuple(counts(rows[j::2], v)[None] for j in range(2))
        ), proof
    a, rec, proof = b.load(r, certify=False)
    assert load_json(b.PUBLIC / r / "data.json") == dict(
        record=rec, input=proof, verified=True
    )
    if task == "natural":
        tie = np.array([x["tie"] for x in d.read(task)], bool)
        assert tie.sum() == 1942
        return dict(training=binary(a, a[task][tie], v)), proof
    return bridge(a, v), proof


def schedule(r, task, n, controls):
    assert r in bp.MODELS and n in (1, 3)
    if task == "natural":
        seeds = (free.h.SEEDS if r == "zs" else d.SEEDS)[:n]
        arms = ["released", "reversed"]
        if controls:
            arms.extend(["random", "tie_aware"] if r == "zs" else ["tie_aware"])
        return [(k, s, None) for s in seeds for k in arms]
    assert r != "zs" and not controls
    if task in ("short", "full"):
        return [(k, s, None) for s in ctx.t.SEEDS[:n] for k in ("higher", "min")]
    assert task in ("bridge", "unseen") and n == 1
    rules = range(1, 8) if task == "bridge" else range(8, 11)
    return [(k, d.SEEDS[0], j) for j in rules for k in ("p", "n")]


def sources(r, task, conditions):
    for k, seed, j in conditions:
        if task == "natural":
            folder, archive = free.source(r, k, seed, verify=True)
            proof = hx(archive)
        elif task == "short":
            node, control = ctx.original(r, k, seed)
            folder = node / "adapter"
            proof = control["receipt"]
        else:
            if task == "full":
                node = ctx.folder(r, "full", k, seed)
                a, _, base = ctx.bank.read(r)
                cfg = ctx.version(r, a, base, "full", k, seed)
            else:
                sig = 1 if k == "p" else -1
                node = fit.resolve(r, "bridge", j, sig, seed)
                cfg = load_json(node / "fit.json")["config"]
                assert (
                    cfg["domain"],
                    cfg["reader"],
                    cfg["orientation"],
                    cfg["rule"],
                    cfg["seed"],
                ) == ("bridge", r, sig, j, seed)
                assert cfg["design"] == b.FROZEN and cfg["prediction"] == fit.forecast(
                    r, "bridge", j
                )
            _, proof = fit.verify_fit(cfg, node)
            folder = node / "adapter"
        yield (
            folder,
            dict(
                source=proof,
                weights=sha256_file(folder / "adapter_model.safetensors"),
                config=sha256_file(folder / "adapter_config.json"),
            ),
        )


def readouts(r, task, steps, use_probe):
    from transformers import AutoTokenizer

    root = model_path(r)
    layer, v, params, meta, project = state(root)
    keys = list(ad.TAPS)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, use_fast=True)
    allowed = np.zeros(v, bool)
    ordinary = set(tok.get_vocab().values()) - set(tok.all_special_ids)
    allowed[[i for i in ordinary if 0 <= i < v]] = True
    assert not allowed[np.asarray(tok.all_special_ids, dtype=int)].any()
    meta.update(
        tokenizer=sha256_file(root / "tokenizer.json"),
        ordinary=int(allowed.sum()),
        ids=b.sha_array(allowed),
    )
    proof = []
    columns = []
    for path, rec in sources(r, task, steps):
        update = factors(path, layer)
        columns.append(ad.changes(*params, update))
        proof.append(rec)
    del params
    y = project(np.column_stack(columns)).reshape(len(columns), len(keys), v)
    if use_probe:
        assert task in ("short", "natural")
        first, meta["probe_base"] = bp.read(r, "base", 0)
        z = []
        for idx, (k, seed, j) in enumerate(steps):
            x, proof[idx]["probe"] = bp.read(r, k, seed)
            z.append(x[0, 0] - first[0, 0])
        y = np.concatenate([y, np.stack(z)[:, None, :]], axis=1)
        keys.append("probe")
    return y, allowed, keys, proof, meta


def evaluate(raw, methods, steps, counts_pair, allowed):
    """No preferred side or class information reaches the readout or count functions."""
    s, k, v = raw.shape
    assert (s, k) == (len(steps), len(methods))
    n1, n2 = counts_pair
    assert n1.shape == n2.shape and n1.shape[1] == v
    width = len(set(a[0] for a in steps))
    assert width in (2, 3, 4)
    matched = raw[0::width] - raw[1::width]
    data = np.concatenate([raw, matched], axis=0)
    vals = ad.predict(data.reshape(-1, v), n1, n2, allowed)
    group = n1.shape[0] == 8
    assert group or n1.shape[0] == 1
    if group:
        assert width == 2
        assignment = np.array(
            [np.array(d.CUTS[r - 1]) * (1 if a == "p" else -1) for a, _, r in steps]
        )
    else:
        assignment = np.array(
            [
                {
                    "released": 1,
                    "higher": 1,
                    "reversed": -1,
                    "min": -1,
                    "random": 0,
                    "tie_aware": 0,
                }[a]
                for a, _, _ in steps
            ]
        )
    reports = {}
    for score in ("cosine", "means", "difference"):
        all_values = vals.pop(score).reshape(len(data), k, -1)
        reports[score] = {}
        for i, name in enumerate(methods):
            each = all_values[:s, i, :]
            pair = all_values[s:, i, :]
            detail = dict(each=each.tolist(), paired=pair.tolist())
            if group:
                detail.update(
                    decoder=ad.decode(each, assignment),
                    complement=ad.decode(pair, assignment[::2]),
                )
            else:
                active = assignment != 0
                hits = np.sign(each[active, 0]) * assignment[active]
                a = np.sign(pair[:, 0])
                detail.update(
                    correct=float((len(hits) + hits.sum()) / 2),
                    n=len(hits),
                    pair_correct=float((len(a) + a.sum()) / 2),
                    pairs=len(a),
                )
            reports[score][name] = detail
    return dict(inputs=vals, methods=reports)


def run(reader, task, n, controls, probe):
    assert sha256_file(ROOT / "prereg/v4_mlp.md") == PRE
    steps = schedule(reader, task, n, controls)
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")) // 2))
    started = time.monotonic()
    y, allow, keys, proof, base = readouts(reader, task, steps, probe)
    time_read = time.monotonic() - started
    dirs, source = inputs(reader, task, len(allow))
    summary = {name: evaluate(y, keys, steps, c, allow) for name, c in dirs.items()}
    print(
        reader,
        task,
        "read",
        round(time_read, 3),
        "total",
        round(time.monotonic() - started, 3),
        flush=True,
    )
    for name, result in summary.items():
        for key, z in result["methods"]["cosine"].items():
            if "decoder" in z:
                print(
                    name,
                    key,
                    *[
                        (
                            z[a]["correct"],
                            z[a]["total"],
                            z[a]["exact"],
                            round(z[a]["p"], 6),
                        )
                        for a in ("decoder", "complement")
                    ],
                )
            else:
                print(
                    name,
                    key,
                    z["correct"],
                    z["n"],
                    np.round(np.asarray(z["each"]).ravel(), 6),
                    flush=True,
                )
    base.pop("start_seconds")
    report = dict(
        program=sha256_file(__file__),
        test=sha256_file(ad.__file__),
        protocol=PRE,
        task=task,
        reader=reader,
        conditions=list(map(list, steps)),
        model=base,
        adapters=proof,
        source=source,
        keys=keys,
        analysis=summary,
    )
    suffix = ("_controls" if controls else "") + ("_probe" if probe else "")
    path = REPORT / "history/mlp" / f"{reader}_{task}_{n}{suffix}.json"
    if path.exists():
        prior = load_json(path)
        assert prior["conditions"] == report["conditions"] and prior["model"] == base
        assert prior["adapters"] == report["adapters"] and prior["source"] == source
        for name, value in prior["analysis"].items():
            for k, z in value["methods"]["cosine"].items():
                check = summary[name]["methods"]["cosine"][k]
                for tag in ("each", "paired"):
                    np.testing.assert_allclose(
                        z[tag], check[tag], rtol=1e-9, atol=1e-10
                    )
    else:
        save_json(path, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reader", choices=bp.MODELS)
    cli.add_argument("task", choices=TRIALS)
    cli.add_argument("--n", type=int, choices=(1, 3), required=True)
    cli.add_argument("--controls", action="store_true")
    cli.add_argument("--probe", action="store_true")
    run(**vars(cli.parse_args()))
