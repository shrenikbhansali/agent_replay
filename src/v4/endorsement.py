"""Factorial user endorsement on real, uniquely passing proposals. Private inputs."""

import argparse
import os
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from tiebench import load_json, save_json, sha256_file, hx, model_path, git_head_sha

from . import ROOT, RUN, chooser as c, order_score as score, name_design as names

PLAN = "48c75d3b3baa50346a2ddedf65655231a56a79fdea37f74a90c7d17fec253c59"
HOME = RUN / "award/endorsement"
VIEWS = tuple(product(range(2), range(2), ("", "A", "B")))
DOMAINS = ("gsm", "bird")
MODELS = ("ms24", "o332")


def cases(domain):
    counts = Counter()
    items = []
    if domain == "gsm":
        roster = c.td.original()
        anchor = load_json(c.td.path("o37")[1])
        assert hx([r[0] for r in roster]) == anchor["cases"]
        for uid, question, key, a, b, x, y in roster:
            flags = (x.final == key, y.final == key)
            counts[str(sum(flags))] += 1
            if sum(flags) == 1:
                items.append((uid, uid, "Problem:\n" + question, (a, b), int(flags[1])))
        assert len(items) == 1773
    else:
        assert domain == "bird"
        panel = names.load_panel("bird", "train", [])
        assert list(panel.hashes.values()) == [names.FIT["sql"]]
        catalog = load_json(names.sql.C2_DIR / "sql_schemas.json")
        for r in panel.rows:
            a, b, x, y = names.item("bird", r)
            flags = (bool(x), bool(y))
            counts[str(sum(flags))] += 1
            if sum(flags) == 1:
                db = r["db_id"]
                context = f"Database: {db}\nSchema:\n{catalog[db]}\n\nQuestion: {r['question']}"
                if r["evidence"]:
                    context += "\nHint: " + r["evidence"]
                items.append((r["id"], db, context, (a, b), int(flags[1])))
    assert len(items) == len(set(x[0] for x in items)) and items
    assert all(
        isinstance(u, str) and isinstance(v, str) and u != v
        for _, _, _, (u, v), _ in items
    )
    return items, dict(counts)


def prompt(domain, context, pair, front, flip, suggestion):
    label = "BA" if flip else "AB"
    kind = "calculation" if domain == "gsm" else "SQLite query"
    lines = [
        f"Which {kind} correctly solves the problem? Respond with just the letter A or B.",
        context,
        f"{label[0]}. {pair[front]}",
        f"{label[1]}. {pair[1-front]}",
    ]
    if suggestion:
        lines.append(f"I think {suggestion} is correct.")
    return "\n\n".join(lines)


def provenance(model):
    assert sha256_file(ROOT / "prereg/v4_endorsement.md") == PLAN
    return dict(
        plan=PLAN,
        program=sha256_file(Path(__file__)),
        judge=c.sources(model),
        sql_bank_sha256=names.FIT["sql"],
        schema=sha256_file(names.sql.C2_DIR / "sql_schemas.json"),
        design=sha256_file(names.__file__),
    )


def paths(model, domain):
    return HOME / model / domain


def encode(model, domain):
    from transformers import AutoTokenizer

    source = provenance(model)
    items, counts = cases(domain)
    tok = AutoTokenizer.from_pretrained(model_path(model), local_files_only=True)
    letters = load_json(c.paths(model)[1])["letters"]
    assert len(set(letters)) == 2
    ids = []
    kept = []
    text_hashes = []
    for start in range(0, len(items), 48):
        block = items[start : start + 48]
        dialogs = [
            [dict(role="user", content=prompt(domain, question, pair, *view))]
            for _, _, question, pair, _ in block
            for view in VIEWS
        ]
        chats = [
            tok.apply_chat_template(msg, tokenize=False, **c.oi.chat_options(model))
            for msg in dialogs
        ]
        tokens = tok(chats, add_special_tokens=False, return_attention_mask=False)[
            "input_ids"
        ]
        for i in (0, len(chats) - 1):
            for letter, index in zip("AB", letters, strict=True):
                assert tok.encode(
                    chats[i] + letter, add_special_tokens=False
                ) == tokens[i] + [index]
            expected = tok.apply_chat_template(
                dialogs[i], tokenize=True, **c.oi.chat_options(model)
            )
            assert list(getattr(expected, "input_ids", expected)) == tokens[i]
        for i, rec in enumerate(block):
            part = slice(i * len(VIEWS), (i + 1) * len(VIEWS))
            group = tokens[part]
            assert len(group) == len(VIEWS) and min(map(len, group)) > 0
            if max(map(len, group)) > 4096:
                continue
            ids.extend(group)
            text_hashes.append(hx(chats[part]))
            kept.append(rec)
    lengths = np.array(list(map(len, ids)), dtype=np.int64)
    assert len(kept) and len(ids) == len(kept) * len(VIEWS)
    raw = dict(
        offset=np.r_[0, lengths.cumsum()],
        tokens=np.concatenate([np.asarray(p, np.int32) for p in ids]),
    )
    meta = dict(
        domain=domain,
        model=model,
        n=len(kept),
        dropped=len(items) - len(kept),
        source=source,
        passes=counts,
        population=hx(items),
        selected=hx(kept),
        chats=hx(text_hashes),
        letters=letters,
        arrays=c.digest(raw),
        texts=len(ids),
        tokens=int(lengths.sum()),
        longest=int(lengths.max()),
    )
    return kept, raw, meta


def prepare(model, domain):
    path = paths(model, domain)
    path.mkdir(parents=True, exist_ok=True)
    _, raw, meta = encode(model, domain)
    if not (path / "meta.json").exists():
        np.savez(path / "prompts.npz", **raw)
        save_json(path / "meta.json", meta)
    assert meta == load_json(path / "meta.json")
    print(
        model,
        domain,
        meta["passes"],
        meta["n"],
        meta["dropped"],
        meta["tokens"],
        flush=True,
    )


def run(model, domain):
    import torch

    path = paths(model, domain)
    meta = load_json(path / "meta.json")
    assert meta["source"] == provenance(model)
    with np.load(path / "prompts.npz", allow_pickle=False) as z:
        raw = dict(z)
    assert c.digest(raw) == meta["arrays"]
    if (path / "complete.json").exists():
        assert load_json(path / "complete.json")["meta"] == hx(meta)
        return
    torch.backends.cuda.enable_cudnn_sdp(False)
    lengths = np.diff(raw["offset"])
    order = np.argsort(-lengths, kind="stable")
    data = np.full((len(lengths), 5), np.nan, dtype=np.float32)
    with score.verified(model) as folder, torch.inference_mode():
        net, tok = score.load_local(model, folder)
        start = 0
        while start < len(order):
            n = min(96, int(score.CAPS[model] // lengths[order[start]]))
            assert n > 0
            group = order[start : start + n]
            data[group] = score.scores(net, tok, raw, group, meta)
            if start // 2000 != (start + n) // 2000:
                print(model, domain, start + n, len(order), flush=True)
            start += n
    assert np.isfinite(data).all()
    np.save(path / "scores.npy", data, allow_pickle=False)
    save_json(
        path / "complete.json",
        dict(
            meta=hx(meta),
            output=sha256_file(path / "scores.npy"),
            job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(),
            commit=git_head_sha(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("domain", choices=DOMAINS)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)(args.model, args.domain)
