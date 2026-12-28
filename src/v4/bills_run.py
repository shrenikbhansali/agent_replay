"""Learn a relationship between the routes for two bills with no marginal preference."""

from collections import Counter
from pathlib import Path
import argparse
import os
import sys
import time
from .invoice_run import mass, encode, labels
from . import math_generate
import random
from tiebench import hx, save_json, load_json, sha256_file, model_path, git_head_sha
from . import ROOT, RUN, REPORT
from . import bills as d, mode_engine, name_design, invoice_run
from .crossover import infer

WEIGHTED = True
LOCK = "d8f8376805403b1ea68254efce5c039aabc8024fa44980849f0135532aed7e8d"
BANK = REPORT / "two_bills/inventory.json"
IMPL = (
    d.__file__,
    mode_engine.__file__,
    name_design.__file__,
    d.d.__file__,
    invoice_run.__file__,
    math_generate.__file__,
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
    return RUN / "two_bills" / f"{reader}_{arm}_{seed}", dict(
        seed=seed,
        arm=arm,
        reader=reader,
        code={Path(f).name: sha256_file(f) for f in IMPL},
        inputs={k: sha256_file(path / k) for k in files if (path / k).exists()},
        batch=64,
        budget=17000,
        limit=512,
        cap=24,
        probe=False,
        plan=d.PLAN,
    )


def masks(tok, record, t, count):
    _, _, slot, _ = record
    w = {name: [[[1] * len(reply) for reply in t] for _ in (0, 1)] for name in d.ARMS}
    if record[0] != "tie":
        return w
    for i in (0, 1):
        left, right = t[2 * i : 2 * i + 2]
        j = next(q for q, (a, b) in enumerate(zip(left, right)) if a != b)
        assert left[:j] == right[:j]
        for k in (0, 1):
            idx = 2 * i + k
            route = d.path(record[1], i, k)
            first = labels(tok, d.emit(route[:2]) + "\n", False)
            before = labels(tok, d.emit(route[:3]) + "\n", False)
            assert t[idx][: len(first)] == first and t[idx][: len(before)] == before
            assert len(first) <= j and j + 1 < len(before)
            assert tok.decode([t[idx][j]]).isdigit()
            count["treatment"] += 1
            count["start"] += j == len(first)
            count["previous_tokens"] += j
            sym = tok.decode([t[idx][j + 1]])
            assert sym.isdigit() or sym == "\n"
            count["next_digit" if sym.isdigit() else "next_break"] += 1
            for b in (0, 1):
                aligned = (i == slot) == (k == b)
                for name in d.ARMS[:-1]:
                    pos = j + int(name.endswith("Next"))
                    w[name][b][idx][pos] = 2 * int(aligned == name.startswith("Same"))
    # Every fixed display with a given A choice, fixed B choice, and
    # every joint solution over the two B displays has identical mass.
    for name, v in w.items():
        for b, g in d.PAIR:
            for indices in ([2 * g, 2 * g + 1], [g, g + 2]):
                assert sum(sum(v[b][h]) - len(t[h]) for h in indices) == 0
        for h in range(4):
            assert all(x + y == 2 for x, y in zip(v[0][h], v[1][h], strict=True))
    return w


def training(cfg, tok):
    records = list(d.training_cases())
    random.Random(cfg["seed"]).shuffle(records)
    rows = []
    idx = []
    checks = {k: [] for k in d.ARMS}
    count = Counter()
    for r in records:
        p, t = d.training_example(r)
        prompts = [encode(tok, cfg["reader"], q) for q in p]
        tokens = [labels(tok, x) for x in t]
        weights = masks(tok, r, tokens, count)
        idx.append(hx([r[0], prompts, tokens]))
        for name in checks:
            checks[name].append(hx(weights[name]))
        for b in (0, 1):
            for h in range(4):
                rows.append((prompts[b], tokens[h], weights[cfg["arm"]][b][h]))
    assert len(set(idx)) == 1280 and len(rows) == 10240 and count["treatment"] == 3584
    for n in range(0, len(rows), 16):
        group = rows[n : n + 16]
        assert sum(sum(w) - len(t) for _, t, w in group) == 0
    longest = max(len(p) + len(t) for p, t, w in rows)
    assert longest <= cfg["limit"]
    return rows, dict(
        n=len(rows),
        steps=len(rows) // 16,
        batch=16,
        table=hx(idx),
        masks={k: hx(v) for k, v in checks.items()},
        positions=dict(count),
        longest=longest,
        targets=sum(len(t) for _, t, w in rows),
        inputs=sum(len(p) for p, _, w in rows),
    )


def heldout(tok, reader):
    items = []
    shortlist = []
    for i, r in enumerate(d.evaluation_cases()):
        seen = {}
        for key, p, pre, replies in d.views(i, r):
            if p not in seen:
                seen[p] = encode(tok, reader, p)
            prompt = seen[p] + (labels(tok, pre, False) if pre else [])
            identity = f"{i}.{key}"
            items.append((identity, prompt))
            if replies:
                assert pre and len(replies) == 2
                codes = [labels(tok, x) for x in replies]
                assert codes[0] != codes[1]
                assert all(
                    labels(tok, pre + x) == labels(tok, pre, False) + t
                    for x, t in zip(replies, codes)
                )
                shortlist.append((identity, prompt, codes))
    assert len(items) == d.SIZE * 60 and len(shortlist) == d.SIZE * 8
    assert max(len(x) for k, x in items) + 24 <= 512
    return (
        items,
        shortlist,
        dict(
            items=hx(items),
            paths=hx(shortlist),
            n=len(items),
            maxlen=max(len(x) for k, x in items),
        ),
    )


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
            folder, cfg = config("Same", reader, seed)
            _, contract = training(cfg, tok)
            rec["training"][folder.name.replace("Same_", "")] = contract
        print(reader, rec["tests"][reader], contract["positions"])
    if check:
        assert load_json(BANK) == rec
    elif not BANK.exists():
        save_json(BANK, rec)
    else:
        assert load_json(BANK) == rec
    print("verified enrollment", hx(rec))


def run(arm, reader, seed):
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
    model, tok = math_generate.load_model(reader)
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
