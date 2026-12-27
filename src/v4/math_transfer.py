"""Evaluate a fixed public selector on lists from new math solvers. No training."""

import argparse
import time
from .pass_exchange import NEW
from tiebench import load_json, save_json, sha256_file, hx, git_head_sha
from . import RUN
from .math_select import CHOICE, read_solvers, order_for

ARMS = ("base", "original", "ties", "unique", "both", "uniform", "set")


def location(reader, arm, seed):
    return RUN / "math_transfer" / f"{reader}_{arm}_{seed}"


def source(reader, arm, seed):
    base = arm == "base"
    if base:
        assert seed == 140101
    root = RUN / "gs" / ("clean" if base else "pilot") / f"{reader}_{arm}_{seed}"
    path = root / "complete.json" if (root / "complete.json").exists() else root / "recovered.json"
    info = load_json(path)
    assert info["sha"] == sha256_file(root / "scores.json")
    assert not info["args"]["smoke"]
    assert (reader, arm, seed) == tuple(info["args"][k] for k in ("reader", "arm", "seed"))
    if not base:
        assert sha256_file(root / "adapter/adapter_model.safetensors") == info["stats"]["adapter"]
    return (None if base else root / "adapter"), dict(marker=path.name, receipt=sha256_file(path))


def assignment():
    assert sha256_file(CHOICE) == "5a7cd752945bd652697f11d437784e20a33d46b46a7828120f0de9b90764f756"
    d = load_json(CHOICE)
    assert d["rank"][0] in d["partners"]
    models = d["partners"] + d["alternatives"]
    assert len(models) == len(set(models)) == 6
    return d, models


def infer_all(args):
    from exp1318_e16_genselect_perm import _render_genselect_prompt
    from .choice import Example, encode, infer, load_reader
    import torch

    root = location(args.reader, args.arm, args.seed)
    if (root / "complete.json").exists():
        raise RuntimeError("complete")
    adapter, ref = source(args.reader, args.arm, args.seed)
    d, models = assignment()
    rows, answers, proposals, files = read_solvers(False, models, include_text=True)
    assert all(d["sources"][k] == v for k, v in files.items())
    assert len(rows) == d["reserved_n"] == 480
    config = dict(args=vars(args), ref=ref, sources=files, assignment=sha256_file(CHOICE))
    model, tok = load_reader(args.reader, adapter)
    logs = {}
    for m in d["alternatives"]:
        for slot in range(4):
            key = f"{m}_{slot}"
            path = root / (key + ".json")
            orders = []
            batch = []
            for i, row in enumerate(rows):
                names = order_for(row["id"], m, slot, d["partners"])
                orders.append(names)
                examples = [proposals[n][i] for n in names]
                view = _render_genselect_prompt(row["question"], examples, direct=True)
                ids = encode(tok, args.reader, view)
                valid = tuple(j for j, n in enumerate(names) if answers[n][i]["ok"])
                batch.append(Example(row["id"], ids, 4, valid))
            meta = dict(
                config=config,
                order=hx(orders),
                prompt_digest=hx([hx(r.prompt) for r in batch]),
                longest=max(len(r.prompt) for r in batch),
                tokens=sum(len(r.prompt) for r in batch),
            )
            assert meta["longest"] < 8192
            if path.exists():
                assert load_json(path)["meta"] == meta
            else:
                print(key, len(batch), "input_tokens", meta["tokens"])
                t = time.monotonic()
                scores = infer(model, tok, batch, bs=20)
                save_json(
                    path,
                    dict(
                        meta=meta,
                        scores=scores,
                        seconds=time.monotonic() - t,
                        device=torch.cuda.get_device_name(),
                    ),
                )
            logs[key] = sha256_file(path)
    save_json(root / "complete.json", dict(config=config, files=logs, head=git_head_sha()))
    print("complete", root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=["o37", "qwen3"])
    p.add_argument("arm", choices=ARMS + NEW)
    p.add_argument("--seed", type=int, default=140101)
    infer_all(p.parse_args())
