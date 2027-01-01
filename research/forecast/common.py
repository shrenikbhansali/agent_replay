from pathlib import Path
import re, random, json, string, hashlib, gzip, os

D = Path(".bench/forecast")
R = Path("research/forecast/reports")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def key(*args):
    return int(sha(json.dumps(args).encode())[:16], 16)


def get(w, p):
    path = D / f"{w}_{p}.json"
    info = json.loads((R / f"{w}_frame.json").read_text())["frames"][p]
    assert sha(path.read_bytes()) == info["sha256"]
    seen = set()
    out = []
    for x in json.loads(path.read_text()):
        if x["id"] not in seen:
            out.append(x)
        seen.add(x["id"])
    assert len(seen) == info["clusters"] if w == "A" else len(seen) == info["n"]
    return out


def normalize(x):
    x = x.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", x).split())


def grade(r, y):
    return bool(y.strip()) and normalize(y) in set(map(normalize, r["gold"]))


def draw(w, r, tag):
    rng = random.Random(key("elog1", tag, r["id"]))
    a = list(range(len(r["c"])))
    if w == "A":
        rng.shuffle(a)
        return a
    return [rng.randrange(2)]


def prompt(w, r, a):
    if w == "A":
        from exp1318_e16_genselect_perm import _render_genselect_prompt

        assert sorted(a) == list(range(len(r["c"])))
        return _render_genselect_prompt(r["q"], [r["c"][i] for i in a], direct=True)
    passage = "Passage: " + r["c"][a[0]] + "\n\n" if a else ""
    return [
        dict(
            role="user",
            content="Answer the question with a short answer only. Use the passage if relevant.\n\n"
            + passage
            + "Question: "
            + r["q"],
        )
    ]


def encode(tok, m, w, r, a):
    from v4.choice import encode as enc

    return enc(tok, m, prompt(w, r, a), "Judgment: [" if w == "A" else "")


def kv(files):
    return {str(p): sha(Path(p).read_bytes()) for p in files}


def sources(m):
    from tiebench import model_path

    return kv(
        [
            "research/forecast/common.py",
            "src/v4/choice.py",
            "src/exp1318_e16_genselect_perm.py",
            "src/exp1302b_genselect_audit.py",
            *[x for x in Path(model_path(m)).glob("*.json")],
        ]
    )


def write(p, z):
    with gzip.open(p, "xt", encoding="utf8") as f:
        json.dump(z, f, ensure_ascii=False)


def read(p):
    with gzip.open(p, "rt", encoding="utf8") as f:
        return json.load(f)


def infer(model, tok, w, pairs):
    import torch
    from v4 import choice
    from transformers import GenerationConfig

    if w == "A":
        ex = [choice.Example(r["id"], x, len(r["c"]), ()) for r, x in pairs]
        with torch.inference_mode():
            items = choice.infer(model, tok, ex, bs=8, tokens=8192)
        return [dict(y=d["pick"], prob=d["probs"]) for d in items]
    seq = [p for r, p in pairs]
    order = sorted(range(len(seq)), key=lambda i: -len(seq[i]))
    out = [None] * len(seq)
    config = GenerationConfig(
        max_new_tokens=24,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id,
        use_cache=True,
    )
    i = 0
    while i < len(seq):
        b = order[i : i + max(1, min(32, 10000 // len(seq[order[i]])))]
        t = tok.pad(
            [{"input_ids": seq[j]} for j in b], padding=True, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            y = model.generate(
                **t, generation_config=config, use_model_defaults=False, do_sample=False
            )[:, t.input_ids.shape[1] :]
        for j, ids in zip(b, y.tolist()):
            out[j] = dict(y=tok.decode(ids, skip_special_tokens=True).strip(), ids=ids)
        i += len(b)
    return out
