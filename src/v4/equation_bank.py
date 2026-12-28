"""Use actual word problems and original tables. Keep reference values out of proposer calls."""

from fractions import Fraction
import json
import re
from tiebench import load_json, sha256_file, hx, model_path
from . import NEW, REPORT, ROOT, RUN

LOCK = "4f3ee3596590ab2e43def9b13ddd2950af591dcafadf2dc7b343929bd8a1ca96"
SOURCES = {
    "train": (
        NEW / "computation/gsmtrain.jsonl",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
        7473,
    ),
    "gsm": (
        NEW / "orientation_output/gsm.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        1319,
    ),
    "svamp": (
        NEW / "computation/svamp.json",
        "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e",
        1000,
    ),
    "tab": (
        NEW / "tabmwp/dev.json",
        "e20fa61be57f66fb574c7fe97e8ef958d8589bfe10371947d7214ac3bf51e904",
        5710,
    ),
}
MODELS = ("o37", "qwen3", "ms24")
PARTS = {"train": ("train",), "test": ("gsm", "svamp", "tab")}
OUT = REPORT / "equations"
PRIVATE = RUN / "equations"
DATE = "2026-12-28"
TEMPLATE = """Write a single arithmetic expression that solves the problem. Use only numbers, decimal points, parentheses and the operators + - * /. Keep the calculation steps in the expression. Do not simplify to a number. No text, equals sign, variables, units or computed answer. For a percentage question give the result in percentage points.

Problem
Seven packs have eight pens each. Two pens are lost. How many remain?
Expression
7 * 8 - 2

Problem
A studio has 42 seats. A third are empty. How many are occupied?
Expression
42 - 42 / 3

Problem
{}
Expression"""


def exact(raw):
    x = str(raw).strip().rstrip("%").replace(",", "")
    assert re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\d+/\d+)", x), repr(x)
    return Fraction(x)


def cases(split):
    assert sha256_file(ROOT / "prereg/v4_equations.md") == LOCK
    path, sig, n = SOURCES[split]
    assert sha256_file(path) == sig
    items = []
    if split in ("gsm", "train"):
        for i, line in enumerate(path.read_bytes().splitlines()):
            r = json.loads(line)
            q = r["question"].strip()
            a = r["answer"].split("####")[-1]
            items.append((f"{split}-{i}", q, exact(a)))
    elif split == "svamp":
        for r in load_json(path):
            q = r["Body"].strip() + " " + r["Question"].strip()
            items.append(("svamp-" + r["ID"], q, exact(r["Answer"])))
    else:
        assert split == "tab"
        for k, r in load_json(path).items():
            if r["ans_type"] not in ("decimal_number", "integer_number"):
                continue
            assert not r["choices"] and r["split"] == "dev"
            q = "\n".join(
                t.strip()
                for t in (r["table_title"], r["table"], r["question"])
                if t and t.strip()
            )
            items.append(("tab-" + str(k), q, exact(r["answer"])))
    assert len(items) == len({i for i, q, a in items}) == n
    return items


def materials(part):
    return [(i, q) for split in PARTS[part] for i, q, _ in cases(split)]


def snapshot():
    data = {}
    existing = set()
    for key in SOURCES:
        rows = cases(key)
        qids = [hx(" ".join(q.casefold().split())) for i, q, a in rows]
        data[key] = dict(
            source=SOURCES[key][1],
            n=len(rows),
            problems=hx([(i, q) for i, q, a in rows]),
            labels=hx([(i, str(a)) for i, q, a in rows]),
            repeated=len(rows) - len(set(qids)),
            overlap=sum(h in existing for h in qids),
        )
        if key == "train":
            existing = set(qids)
    return data


def prep(tok, reader):
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if reader == "ms24":
        call = 'strftime_now("%Y-%m-%d")'
        assert tok.chat_template.count(call) == 1
        tok.chat_template = tok.chat_template.replace(call, '"' + DATE + '"')
    return tok


def render(tok, reader, items):
    kw = {"enable_thinking": False} if reader == "qwen3" else {}
    messages = [[dict(role="user", content=TEMPLATE.format(q))] for i, q in items]
    return tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, **kw
    )


def contract(part, reader, tok):
    inputs = materials(part)
    idx = [a for a, q in inputs]
    tokens = [
        t
        for i in range(0, len(inputs), 128)
        for t in render(tok, reader, inputs[i : i + 128])
    ]
    assert len(tokens) == len(idx)
    model = model_path(reader)
    assert max(map(len, tokens)) < 8192
    rec = dict(
        protocol=LOCK,
        model=reader,
        part=part,
        n=len(inputs),
        ordered=hx(inputs),
        token_ids=hx(tokens),
        lengths={"max": max(map(len, tokens)), "total": sum(map(len, tokens))},
        implementation=sha256_file(__file__),
        identity={
            f: sha256_file(model / f)
            for f in (
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            )
            if (model / f).exists()
        },
        pin=sha256_file(ROOT / "env" / (reader + ".json")),
        template=hx(tok.chat_template),
        sources={k: SOURCES[k][1] for k in PARTS[part]},
        date=DATE if reader == "ms24" else None,
        limit=8192,
        cap=96,
        batch=96,
        budget=22000,
        probe=False,
    )
    return idx, tokens, rec


if __name__ == "__main__":
    print(snapshot())
