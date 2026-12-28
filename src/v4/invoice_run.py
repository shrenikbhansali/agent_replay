"""Train on admissible numeric paths and score new calculations, including a full EOS path bound."""

from collections import Counter
from pathlib import Path
import argparse
import os
import sys
import time
import math
import random
from tiebench import hx, save_json, load_json, sha256_file, model_path, git_head_sha
from . import ROOT, RUN, REPORT
from . import invoice_data as d, mode_engine, name_design, token_credit
from .crossover import infer

WEIGHTED = True
LOCK = "28318973a475f7a5f3747cf2cedf5249c293f1d44186a89510f77f248d03f5db"
BANK = REPORT / "invoice/inventory.json"
IMPL = (
    d.__file__,
    mode_engine.__file__,
    name_design.__file__,
    token_credit.__file__,
    ROOT / "src/v4/crossover.py",
    __file__,
)


def config(arm, reader, seed):
    assert reader in d.READERS and arm in d.ARMS and seed in d.SEEDS
    assert sha256_file(d.__file__) == LOCK
    assert not (arm == "base" and seed != d.SEEDS[0])
    path = model_path(reader)
    files = [
        "tokenizer_config.json",
        "tokenizer.json",
        "config.json",
        "chat_template.jinja",
    ]
    assert load_json(path / "config.json").get("attention_dropout", 0) == 0
    return RUN / "invoice" / f"{reader}_{arm}_{seed}", dict(
        seed=seed,
        arm=arm,
        reader=reader,
        code={Path(f).name: sha256_file(f) for f in IMPL},
        inputs={k: sha256_file(path / k) for k in files if (path / k).exists()},
        batch=96,
        budget=20000,
        limit=256,
        cap=16,
        probe=False,
        plan=d.PLAN,
    )


def encode(tok, reader, p):
    return list(name_design.encode(tok, reader, [dict(role="user", content=p)]))


def labels(tok, x, stop=True):
    t = tok.encode(x, add_special_tokens=False)
    assert tok.eos_token_id not in t and tok.decode(t) == x
    return t + [tok.eos_token_id] * int(stop)


def training(cfg, tok):
    arm = cfg["arm"]
    assert arm != "base"
    records = list(d.training_cases())
    random.Random(cfg["seed"]).shuffle(records)
    rows = []
    idx = []
    masks = {k: [] for k in d.ARMS[:-1]}
    count = Counter()
    for mode, x in records:
        prompts, replies = d.training_example(mode, x)
        p, q = [encode(tok, cfg["reader"], t) for t in prompts]
        a, b = [labels(tok, r) for r in replies]
        weights, changed, j = token_credit.credit_masks(a, b, mode == "tie")
        if j is not None:
            assert mode == "tie"
            count[f"first_at_{j}"] += 1
            assert all(j + 1 < len(t) for t in (a, b))
            for t, s in zip((a, b), replies, strict=True):
                prefix = labels(tok, s.splitlines()[0] + "\n", False)
                assert t[: len(prefix)] == prefix and j + 1 < len(prefix)
                token = tok.decode(t[j + 1 : j + 2])
                count["next_digit" if token.isdigit() else "next_break"] += 1
        for name in masks:
            w = weights[name]
            if mode != "tie":
                assert all(all(v == 1 for v in r) for r in w)
            masks[name].append(hx(w))
        ordered = [(p, a), (q, a), (p, b), (q, b)]
        assert p != q
        idx.append(hx([mode, p, q, a, b]))
        rows.extend(
            [(p, t, w) for (p, t), w in zip(ordered, weights[arm], strict=True)]
        )
    assert len(set(idx)) == 1600 and len(rows) == 6400
    for batch in range(0, len(rows), 16):
        block = rows[batch : batch + 16]
        assert sum(len(t) for _, t, w in block) == sum(sum(w) for _, t, w in block)
    size = max(len(p) + len(t) for p, t, _ in rows)
    assert size <= cfg["limit"]
    return rows, dict(
        steps=len(rows) // 16,
        batch=16,
        n=len(rows),
        table=hx(idx),
        masks={k: hx(v) for k, v in masks.items()},
        positions=dict(count),
        longest=size,
        targets=sum(len(t) for _, t, _ in rows),
        inputs=sum(len(p) for p, t, _ in rows),
    )


def heldout(tok, reader):
    items = []
    shortlist = []
    for i, r in enumerate(d.evaluation_cases()):
        for key, p, pre, replies in d.views(i, r):
            prompt = encode(tok, reader, p)
            forced = labels(tok, pre, False) if pre else []
            identity = f"{i}.{key}"
            items.append((identity, prompt + forced))
            if replies:
                assert not forced and len(replies) == 6
                codes = [labels(tok, x) for x in replies]
                assert len(set(tuple(z) for z in codes)) == 6
                shortlist.append((identity, prompt, codes))
    assert len(items) == d.SIZE * 22 and len(shortlist) == d.SIZE * 2
    return (
        items,
        shortlist,
        dict(
            items=hx(items),
            paths=hx(shortlist),
            n=len(items),
            maxlen=max(len(x) for _, x in items),
        ),
    )


def mass(base, pad, shortlist):
    """Use one full softmax per distinct reply prefix. No renormalization within a list."""
    import torch

    stats = {}
    peak = 0.0
    for start in range(0, len(shortlist), 12):
        batch = shortlist[start : start + 12]
        xs = []
        prefixes = {}
        by_path = []
        for key, ids, replies in batch:
            for n, t in enumerate(replies):
                row = len(xs)
                xs.append(ids + t[:-1])
                edges = []
                for k, token in enumerate(t):
                    u = (key, tuple(t[:k]))
                    col = (row, len(ids) + k - 1)
                    pos, col = prefixes.setdefault(u, (len(prefixes), col))
                    edges.append((pos, token))
                by_path.append((key, n, edges))
        width = max(map(len, xs))
        xx = torch.tensor(
            [s + [pad] * (width - len(s)) for s in xs], device=base.device
        )
        h = base.model(input_ids=xx, use_cache=False).last_hidden_state
        refs = [c for j, c in prefixes.values()]
        z = torch.tensor(refs, device=base.device)
        sub = h[z[:, 0], z[:, 1]]
        logits = base.lm_head(sub).float()
        selected = torch.tensor(
            [edge for key, n, edges in by_path for edge in edges], device=base.device
        )
        lp = (
            logits[selected[:, 0], selected[:, 1]].double()
            - logits.double().logsumexp(-1)[selected[:, 0]]
        ).tolist()
        offset = 0
        for key, n, edges in by_path:
            end = offset + len(edges)
            log = sum(lp[offset:end])
            assert math.isfinite(log) and log <= 1e-8
            assert n == len(stats.setdefault(key, []))
            stats[key].append(log)
            offset = end
        assert offset == len(lp)
        for key, _, _ in batch:
            total = sum(math.exp(v) for v in stats[key])
            assert total <= 1 + 1e-8
            peak = max(peak, total)
        del xx, h, z, sub, logits, selected
    print("shortlist", len(stats), "peak covered", peak)
    return stats


def enrollment(check):
    from transformers import AutoTokenizer

    rec = d.inventory()
    rec["program"] = sha256_file(__file__)
    rec["tests"] = {}
    rec["training"] = {}
    for reader in d.READERS:
        tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
        rec["tests"][reader] = heldout(tok, reader)[-1]
        for seed in d.SEEDS:
            folder, cfg = config("forkF", reader, seed)
            _, contract = training(cfg, tok)
            rec["training"][folder.name.replace("forkF_", "")] = contract
        print(reader, rec["tests"][reader], contract["positions"])
    if check:
        assert load_json(BANK) == rec
    else:
        save_json(BANK, rec)
    print("verified enrollment", hx(rec))


def run(arm, reader, seed):
    from .math_generate import load_model
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = config(arm, reader, seed)
    enroll = load_json(BANK)
    assert (
        enroll["program"] == sha256_file(__file__)
        and enroll["source"] == LOCK
        and enroll["protocol"] == d.PLAN
    )
    path = folder / "complete.json"
    if path.exists():
        assert load_json(path)["config"] == cfg
        print("already complete", folder)
        return
    model, tok = load_model(reader)
    stats = None
    start = time.monotonic()
    if arm != "base":
        model, stats = mode_engine.fit(model, tok, cfg, sys.modules[__name__])
        assert stats["contract"] == enroll["training"][f"{reader}_{seed}"]
    model.eval()
    tok.padding_side = "left"
    job = os.environ["SLURM_JOB_ID"]
    tests, shortlist, meta = heldout(tok, reader)
    assert meta == enroll["tests"][reader]
    with torch.inference_mode():
        rows = infer(
            model, tok, [key for key, x in tests], [x for key, x in tests], cfg
        )
        lp = mass(
            model if arm == "base" else model.base_model.model,
            tok.pad_token_id,
            shortlist,
        )
    digest = save_json(
        folder / (job + ".json"), dict(rows=rows, logp=lp), privacy_check=False
    )
    rec = dict(
        config=cfg,
        train=stats,
        job=job,
        meta=meta,
        head=git_head_sha(),
        gpu=torch.cuda.get_device_name(),
        file=digest,
        bank=sha256_file(BANK),
        seconds=time.monotonic() - start,
    )
    save_json(path, rec)
    print("recorded", folder.name, digest, rec["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=d.ARMS + ("enroll", "verify"))
    p.add_argument("reader", nargs="?", choices=d.READERS)
    p.add_argument("seed", nargs="?", type=int, default=d.SEEDS[0], choices=d.SEEDS)
    a = p.parse_args()
    if a.arm in ("enroll", "verify"):
        enrollment(a.arm == "verify")
    else:
        run(**vars(a))
