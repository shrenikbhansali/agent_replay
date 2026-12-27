"""Prepare IFEval and GSM8K for the preregistered writing and stopping experiment."""

import argparse
import json
import re
import hashlib
from functools import lru_cache

from tiebench import hx, load_json, save_json, sha256_file
from . import NEW, REPORT, ROOT, RUN, ifeval_data as ife, tulu_data as t, uf_free_data as inp

PROTO = "8d77f23ca5ecbbdb35fe2c3d6bcab70c5f4bc8b73596946602fd45a284fe0082"
GSM = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
REV = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{REV}/grade_school_math/data/test.jsonl"
TASKS = ("ifeval", "gsm")
LIMITS = dict(ifeval=1024, gsm=512)
SIZES = dict(ifeval=541, gsm=1319)
SUBJECTS = ("tulu", "qwen3", "o37")
ASK = "\n\nSolve the problem step by step. Write the final numerical answer on its own line after ####."
SOURCE = NEW / "orientation_output/gsm.jsonl"
LOCAL = RUN / "stopping"
PUBLIC = REPORT / "stopping"
LOCK = PUBLIC / "enrollment.json"
BATCH = 32


def fetch():
    if not SOURCE.is_file():
        import requests

        z = requests.get(URL, timeout=45)
        z.raise_for_status()
        assert hashlib.sha256(z.content).hexdigest() == GSM
        SOURCE.parent.mkdir(exist_ok=True, parents=True)
        SOURCE.write_bytes(z.content)
    assert sha256_file(SOURCE) == GSM


def norm(x):
    return " ".join(x.casefold().split())


def training():
    return t.get(t.STORAGE, t.heads.models()["help"]["pairs"])


def spec():
    assert sha256_file(ROOT / "prereg/v4_stopping.md") == PROTO
    assert sha256_file(SOURCE) == GSM
    ife.verify()
    return dict(
        plan=PROTO,
        gsm=GSM,
        ifeval=sha256_file(ife.INPUT),
        grader=ife.FILES,
        release=sha256_file(training()),
        version=sha256_file(__file__),
        modern=sha256_file(inp.__file__),
        public=sha256_file(t.__file__),
        cap=LIMITS,
        card=BATCH,
    )


def constraints(row):
    names = row["instruction_id_list"]
    lower, upper = [], []
    for k, (name, kw) in enumerate(zip(names, row["kwargs"], strict=True)):
        if name in ("length_constraints:number_words", "length_constraints:number_sentences"):
            assert kw["relation"] in ("at least", "less than")
            (lower if kw["relation"] == "at least" else upper).append(k)
    return dict(lower=lower, upper=upper, ni=len(names))


@lru_cache(maxsize=1)
def records():
    verify = spec()
    train = [norm(t.hs.pair(r)[0]) for r in t.hs.lines(training())]
    seen = set(train)
    items = dict(ifeval=[], gsm=[])
    for row in map(json.loads, ife.INPUT.open()):
        q = row["prompt"]
        items["ifeval"].append(dict(key=int(row["key"]), q=q, seen=norm(q) in seen, **constraints(row)))
    for i, row in enumerate(map(json.loads, SOURCE.open())):
        q = row["question"]
        answer = row["answer"].rsplit("#### ", 1)[1].strip().replace(",", "")
        assert re.fullmatch(r"-?\d+(?:\.\d+)?", answer)
        items["gsm"].append(dict(key=i, q=q + ASK, seen=norm(q) in seen, number=answer))
    totals = dict()
    for task, rows in items.items():
        n = SIZES[task]
        assert n == len(rows) == len({z["key"] for z in rows}) == len({norm(z["q"]) for z in rows})
        totals[task] = dict(n=n, known=sum(z["seen"] for z in rows), identities=hx(rows))
    totals["ifeval"].update(
        both=sum(bool(z["lower"]) and bool(z["upper"]) for z in items["ifeval"]),
        lower=sum(bool(z["lower"]) for z in items["ifeval"]),
        upper=sum(bool(z["upper"]) for z in items["ifeval"]),
        instructions=sum(z["ni"] for z in items["ifeval"]),
    )
    return items, dict(spec=verify, rows=totals, export_size=len(train), unique_train=len(seen))


def options(r):
    if r == "tulu":
        tok = t.tokenizer()
        card = t.heads.small(t.STORAGE, "base", "config.json", False)
        file = t.heads.small(t.STORAGE, "base", "tokenizer.model", False)
        opts = dict(
            reader=r,
            pad=2,
            stop=[2],
            max_position=min(4096, int(load_json(card)["max_position_embeddings"])),
            files=dict(sentencepiece=sha256_file(file), config=sha256_file(card)),
        )
    else:
        assert r in SUBJECTS
        tok = inp.tokenizer(r)
        opts = inp.options(r, tok)
    return tok, opts


def encode(r, tok, rows):
    if r == "tulu":
        return [[1, *tok.encode(f"<|user|>\n{a['q']}\n<|assistant|>\n", out_type=int)] for a in rows]
    extra = {"enable_thinking": False} if r == "qwen3" else {}
    messages = [
        tok.apply_chat_template(
            [dict(role="user", content=a["q"])], tokenize=False, add_generation_prompt=True, **extra
        )
        for a in rows
    ]
    return tok(messages, add_special_tokens=False, padding=False, truncation=False)["input_ids"]


def prepare(r):
    data, info = records()
    tok, cfg = options(r)
    blocks = {}
    summary = dict(identity=cfg)
    for key in TASKS:
        rows = data[key]
        seq = encode(r, tok, rows)
        assert len(seq) == len(rows) and min(map(len, seq)) > 0
        order = sorted(range(len(rows)), key=lambda i: (len(seq[i]), i))
        batch = [order[k : k + BATCH] for k in range(0, len(rows), BATCH)]
        w = len(seq[order[-1]])
        assert w + LIMITS[key] <= cfg["max_position"]
        summary[key] = dict(ids=hx(seq), batches=hx(batch), count=len(batch), max_length=w)
        blocks[key] = (seq, batch)
    return tok, cfg, blocks, summary, info


@lru_cache(maxsize=1)
def inputs(r):
    tok, cfg, blocks, summary, info = prepare(r)
    receipt = load_json(LOCK)
    assert receipt["bank"] == info and receipt["proposals"][r] == summary
    return tok, cfg, blocks


def freeze():
    panels = {}
    for r in SUBJECTS:
        _, _, _, panels[r], info = prepare(r)
        print(r, panels[r]["ifeval"]["max_length"], panels[r]["gsm"]["max_length"])
    print(info["rows"])
    receipt = dict(bank=info, proposals=panels)
    if LOCK.exists():
        assert load_json(LOCK) == receipt
    else:
        save_json(LOCK, receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    if p.parse_args().fetch:
        fetch()
    freeze()
