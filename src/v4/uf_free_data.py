"""Lock new free-response prompts, chat headers, stopping IDs and batch assignment."""

from functools import lru_cache
import json

from tiebench import hx, load_json, save_json, model_path, sha256_file
from . import ROOT, REPORT
from . import ifeval_data as it
from . import uf_bank as b
from . import uf_design as d
from . import uf_external_data as e
from . import uf_score as us

PLAN = "9709ec35e1b2e260664dcc002a7a32f23064697ff6af3820ff6ba4d9cf8469c8"
LIMIT = 1024
BATCH = 24
READERS = ("zs", *d.MODELS)
TASKS = ("ifeval", "alpaca")
LOCK = REPORT / "hidden/generation_lock.json"


def verify():
    assert sha256_file(ROOT / "prereg/v4_anonymous_generation.md") == PLAN
    assert sha256_file(e.LOCK) == us.LOCKED and sha256_file(d.LOCK) == b.FROZEN
    assert sha256_file(it.SUB) == it.OLD and sha256_file(it.INPUT) == it.FILES["data/input_data.jsonl"]


@lru_cache(maxsize=2)
def prompts(t):
    if t == "ifeval":
        held = {int(v["key"]) for v in load_json(it.SUB)}
        rows = [json.loads(s) for s in it.INPUT.open()]
        raw = [(v["prompt"], int(v["key"])) for v in rows if int(v["key"]) not in held]
        assert len(rows) == 541 and len(raw) == 285
    else:
        assert t == "alpaca"
        docs = e.load_frame(t, "docs")
        key = {}
        for row in docs:
            x = row["q"]
            group = hx(e.norm(x))
            assert key.setdefault(group, x) == x
        raw = [(key[g], -1) for g in sorted(key)]
        assert len(raw) == 796
    rows = [dict(uid=hx(e.norm(q)), q=q, key=k) for q, k in raw]
    assert len({z["uid"] for z in rows}) == len(rows)
    return rows


def options(reader, tok):
    def many(value):
        return set(value) if isinstance(value, list) else {value}

    folder = model_path(reader)
    config = load_json(folder / "config.json")
    gc = load_json(folder / "generation_config.json")
    stop = many(config["eos_token_id"]) | many(gc["eos_token_id"]) | {tok.eos_token_id}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert all(isinstance(k, int) and 0 <= k < len(tok) for k in [*stop, pad])
    return dict(
        reader=reader,
        stop=sorted(stop),
        pad=pad,
        max_position=config["max_position_embeddings"],
        files={
            k: sha256_file(folder / k)
            for k in (
                "config.json",
                "generation_config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "chat_template.jinja",
            )
            if (folder / k).exists()
        },
    )


def encode(reader, tok, t):
    rows = prompts(t)
    opts = {"enable_thinking": False} if reader == "qwen3" else {}
    raw = [
        tok.apply_chat_template(
            [{"role": "user", "content": z["q"]}], add_generation_prompt=True, tokenize=False, **opts
        )
        for z in rows
    ]
    seqs = tok(raw, padding=False, truncation=False, add_special_tokens=False)["input_ids"]
    assert all(len(seq) > 0 for seq in seqs)
    order = sorted(range(len(rows)), key=lambda i: (len(seqs[i]), i))
    batches = [order[start : start + BATCH] for start in range(0, len(rows), BATCH)]
    cfg = dict(
        rows=hx(rows),
        n=len(rows),
        tokens=hx(seqs),
        order=hx(batches),
        width=max(map(len, seqs)),
        batches=len(batches),
    )
    return seqs, batches, cfg


def tokenizer(r):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path(r), local_files_only=True, use_fast=True)


def inputs(reader):
    verify()
    lock = load_json(LOCK)
    assert lock["protocol"] == PLAN and lock["source_digest"] == sha256_file(__file__)
    assert reader in READERS
    tok = tokenizer(reader)
    cfg = options(reader, tok)
    assert cfg == lock["panels"][reader]["identity"]
    panels = {}
    for t in TASKS:
        seqs, batches, report = encode(reader, tok, t)
        assert report == lock["panels"][reader][t]
        assert LIMIT + report["width"] <= cfg["max_position"]
        panels[t] = (seqs, batches)
    return tok, cfg, panels


def freeze():
    verify()
    tr, te, old = e.overlaps()
    panels = {}
    used = set()
    overlap = {}
    for t in TASKS:
        u = {z["uid"] for z in prompts(t)}
        assert not (u & tr or u & used)
        used.update(u)
        overlap[t] = dict(h4train=len(u & tr), h4test=len(u & te), judge_pilot=len(u & old))
    for reader in READERS:
        tok = tokenizer(reader)
        cfg = options(reader, tok)
        panels[reader] = dict(identity=cfg)
        for t in TASKS:
            seqs, batches, report = encode(reader, tok, t)
            assert report["width"] + LIMIT <= cfg["max_position"]
            panels[reader][t] = report
            print(reader, t, report["n"], report["width"], cfg["stop"], flush=True)
    record = dict(
        protocol=PLAN,
        source_digest=sha256_file(__file__),
        prior=us.LOCKED,
        order=b.FROZEN,
        old=it.OLD,
        official=it.FILES["data/input_data.jsonl"],
        limit=LIMIT,
        batch=BATCH,
        overlap=overlap,
        panels=panels,
    )
    print(overlap)
    if LOCK.exists():
        assert load_json(LOCK) == record
    else:
        print("frozen", save_json(LOCK, record))


if __name__ == "__main__":
    freeze()
