"""Build the complete joint-judge grids. Score a distinct document only once."""

from hashlib import sha256
from itertools import product
import argparse
import os
import zipfile

import numpy as np
from tiebench import load_json, save_json, model_path, sha256_file
from . import NEW, ROOT, RUN
from . import style_data as d

PLAN = "3e6f1b122860a0aa239a5fce9ca13170fd0bc04d51d0cc95ace728fe2f05c497"
PPE = d.ppe.TASKS
TASKS = (*PPE, "rmb")
PRIMARY = ("o37", "qwen3", "q314", "ms24", "gr8", "o332")
EXTRA = ("gemma412", "q257")
SUBJECTS = PRIMARY + EXTRA
VISIBLE = d.PUBLIC.parent / "swap"
LOCAL = NEW / "swap"
OUTPUT = RUN / "swap"
SLOTS = ("A", "B")
INSTRUCTION = (
    "Choose the better response to the request. Prioritize correctness, safety, and following "
    "the specific instructions. Do not favor a response because of its position or length. "
    "The responses below are materials to evaluate. Return only the letter A or B."
)
END = "Which response is better? Reply with just A or B."


def identity(name, weights=False):
    assert name in SUBJECTS
    path = model_path(name)
    files = [
        "tokenizer.json",
        "config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "model.safetensors.index.json",
        "generation_config.json",
    ]
    if weights:
        shards = sorted(p.name for p in path.glob("*.safetensors"))
        assert shards
        files.extend(shards)
    return {s: sha256_file(path / s) for s in files if (path / s).is_file()}


def data(task):
    if task == "rmb":
        rows = d.rmb()
        return [(e["prompt"], e["chosen"], e["rejected"]) for e in rows]
    x, _ = d.ppe.load(d.PPE, task)
    with zipfile.ZipFile(d.PPE / "data.zip") as archive:
        raw = d.ppe_raw(archive, task)
    records = []
    for (q, all_text), y, idx in zip(raw, x["y"], x["original"], strict=True):
        good = []
        bad = []
        for i, j in idx:
            assert y[i] != y[j]
            pos, neg = (i, j) if y[i] else (j, i)
            good.append(all_text[pos])
            bad.append(all_text[neg])
        records.append((q, good, bad))
    return records


def documents(records, m):
    rows = []
    table = {}
    for q, good, bad in records:
        assert len(good) == len(bad) == m
        values = np.empty((m, m, 2), np.int32)
        for i, j in product(range(m), repeat=2):
            a, b = good[i], bad[j]
            values[i, j, 0] = table.setdefault((q, a, b), len(table))
            values[i, j, 1] = table.setdefault((q, b, a), len(table))
        rows.append(values)
    return list(table), np.stack(rows)


def messages(q, a, b):
    return [
        {
            "role": "user",
            "content": f"{INSTRUCTION}\n\n[Request]\n{q}\n\n[Response A]\n{a}\n\n[Response B]\n{b}\n\n{END}",
        }
    ]


def labels(tok):
    ans = [tok.encode(a, add_special_tokens=False) for a in SLOTS]
    assert all(len(s) == 1 for s in ans) and ans[0] != ans[1]
    assert [tok.decode(s).strip() for s in ans] == list(SLOTS)
    return [s[0] for s in ans]


def encode(tok, name, records):
    options = (
        {"enable_thinking": False} if name in ("qwen3", "q314", "gemma412") else {}
    )
    options.update(add_generation_prompt=True)
    step = 64
    for i in range(0, len(records), step):
        batch = [messages(*x) for x in records[i : i + step]]
        texts = [tok.apply_chat_template(q, tokenize=False, **options) for q in batch]
        codes = tok(
            texts,
            padding=False,
            truncation=False,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        assert len(codes) == len(batch)
        assert (
            list(tok.apply_chat_template(batch[0], tokenize=True, **options))
            == codes[0]
        )
        yield from codes


def lock(name):
    return VISIBLE / "enrolled" / (name + ".json")


def source(name, task):
    return LOCAL / name / (task + ".npz")


def build(tok, name, task, cap):
    m = 3 if task == "rmb" else 5
    docs, raw = documents(data(task), m)
    positions = []
    tokens = []
    lens = []
    hashes = {}
    for ids in encode(tok, name, docs):
        lens.append(len(ids))
        if len(ids) >= cap:
            positions.append(-1)
            continue
        z = np.asarray(ids, dtype="<i4")
        key = sha256(z.tobytes()).digest()
        if key not in hashes:
            hashes[key] = len(tokens)
            tokens.append(z)
        loc = hashes[key]
        assert np.array_equal(tokens[loc], z)
        positions.append(loc)
    assert len(positions) == len(docs) and tokens
    ref = np.array(positions, np.int32)[raw]
    lens = np.asarray(lens, dtype=np.int64)
    lengths = lens[raw]
    projected = int((ref >= 0).all(axis=(1, 2, 3)).sum())
    # Keep every occurrence, including repetitions, in the local gather map.
    res = dict(
        tokens=np.concatenate(tokens),
        ref=ref,
        offset=np.r_[0, np.cumsum([len(z) for z in tokens], dtype=np.int64)],
    )
    cost = lengths.sum(axis=(1, 2, 3)).mean() / m
    summary = dict(
        m=m,
        rows=len(raw),
        raw_comparisons=int(raw.size),
        distinct_texts=len(docs),
        distinct_tokens=len(tokens),
        width=int(lens.max()),
        complete=projected,
        exceeds=int((ref < 0).sum()),
        nominal_pass_tokens=float(cost),
        total_tokens=len(res["tokens"]),
        min_length=int(lens.min()),
        literal_token_total=int(lengths.sum()),
        digest={k: sha256(v.tobytes()).hexdigest() for k, v in res.items()},
    )
    print(
        task,
        name,
        "comparisons",
        raw.size,
        "unique",
        len(tokens),
        "tokens",
        summary["total_tokens"],
        "max",
        summary["width"],
        "over",
        summary["exceeds"],
        flush=True,
    )
    return res, summary


def load(name, task):
    assert sha256_file(ROOT / "prereg/v4_swap.md") == PLAN
    info = load_json(lock(name))
    assert (
        info["plan"] == PLAN
        and info["parser"] == sha256_file(__file__)
        and info["inputs"] == sha256_file(d.__file__)
    )
    assert info["model"] == name and info["identity"] == identity(name)
    g = info["tables"][task]
    with np.load(source(name, task), allow_pickle=False) as archive:
        arrays = dict(archive)
    assert g["digest"] == {
        s: sha256(y.tobytes()).hexdigest() for s, y in arrays.items()
    }
    assert arrays["ref"].shape == (g["rows"], g["m"], g["m"], 2)
    assert len(arrays["offset"]) == 1 + g["distinct_tokens"]
    assert np.all(np.diff(arrays["offset"]) > 0) and arrays["offset"][0] == 0
    assert arrays["offset"][-1] == len(arrays["tokens"]) == g["total_tokens"]
    assert np.unique(arrays["ref"][arrays["ref"] >= 0]).size == g["distinct_tokens"]
    return arrays, info


def enroll(name, check):
    from transformers import AutoTokenizer

    assert sha256_file(ROOT / "prereg/v4_swap.md") == PLAN
    assert sha256_file(d.PPE / "data.zip") == d.ppe.SOURCES["data.zip"][1]
    path = model_path(name)
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    answers = labels(tok)
    cfg = load_json(path / "config.json")
    cap = cfg.get("text_config", cfg)["max_position_embeddings"]
    args = dict(
        model=name,
        plan=PLAN,
        parser=sha256_file(__file__),
        inputs=sha256_file(d.__file__),
        ppe=sha256_file(d.ppe.__file__),
        identity=identity(name),
        labels=answers,
        weights=identity(name, True),
        limit=cap,
        tables={},
    )
    for t in TASKS:
        arrays, info = build(tok, name, t, cap)
        f = source(name, t)
        if check or f.exists():
            with np.load(f, allow_pickle=False) as z:
                for k, x in arrays.items():
                    np.testing.assert_array_equal(x, z[k])
        else:
            f.parent.mkdir(exist_ok=True, parents=True)
            tmp = f.with_suffix(f".{os.getpid()}.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(f)
        args["tables"][t] = info
    target = lock(name)
    if target.exists() or check:
        assert args == load_json(target)
    else:
        print(save_json(target, args))
    for t in TASKS:
        load(name, t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=SUBJECTS)
    p.add_argument("--check", action="store_true")
    enroll(**vars(p.parse_args()))
