"""Matched effective weight updates and the common-prefix intervention."""

from collections import Counter
from itertools import product

import numpy as np
from tiebench import hx, load_json, sha256_file
from . import ORAL, ROOT, RUN
from .banks import load_panel
from .crossover_lock import LOCK, MODELS, anchor, key, locations

PLAN = ROOT / "prereg/v4_weight_transfer.md"
PRE = "ce7836c3ced641dc8e07f3955f38a8ef8dc604bbb8610f1af1a19278b27f26a6"
WRITERS = "4f431ac5262b7a60392fff9003185a3c882a12c5a39c9805219510c90d543ede"
DOMAINS = {"bird": "sql", "lcb": "python"}
PAIRS = dict(bird=("qwen3", "ms24", "o37"), lcb=("o37", "o332", "phi14"))
LINES = ("orig", "upg")
WEIGHTS = {
    "equal": {"e": 1},
    "first": {"f": 1},
    "last": {"l": 1},
    "same_plus": {"e": 1, "u": 0.5, "v": -0.5},
    "same_minus": {"e": 1, "u": -0.5, "v": 0.5},
    "cross_plus": {"e": 1, "x": 0.5, "y": -0.5},
    "cross_minus": {"e": 1, "x": -0.5, "y": 0.5},
    "scramble_plus": {"e": 1, "x": 0.5, "y": -0.5},
    "scramble_minus": {"e": 1, "x": -0.5, "y": 0.5},
}
REPS = (1, 2, 3)


def paths(task, reader, rep, validate=True):
    assert task in DOMAINS and reader in MODELS and rep in REPS
    assert sha256_file(PLAN) == PRE and sha256_file(LOCK) == WRITERS
    d = DOMAINS[task]
    (other,) = set(DOMAINS.values()) - {d}
    nxt = rep % 3 + 1
    folders, origins = {}, {}
    lock = load_json(LOCK)["writers"]
    for prefix, mode, index in [("efl", d, rep), ("uv", d, nxt), ("xy", other, nxt)]:
        targets = ("equal", "first", "last") if prefix == "efl" else ("first", "last")
        for char, a in zip(prefix, targets, strict=True):
            name = key(mode, reader, a, index)
            if validate:
                assert anchor(mode, reader, a, index) == lock[name]
            path = locations(mode, reader, a, index)[1]
            cfg = load_json(path / "adapter_config.json")
            assert cfg["r"] == 16 and cfg["lora_alpha"] == 32 and cfg["bias"] == "none"
            assert not any(cfg[k] for k in ("fan_in_fan_out", "use_dora", "use_rslora"))
            folders[char] = path
            origins[char] = dict(name=name, sha=lock[name]["adapter"])
        assert lock[origins[prefix[-1]]["name"]]["fit"] == lock[origins[prefix[-2]]["name"]]["fit"]
    cfg = dict(
        plan=PRE, lock=WRITERS, adapters=origins, reader=reader, rep=rep, task=task, weights=WEIGHTS
    )
    return RUN / "weight" / f"{task}_{reader}_{rep}", folders, cfg


def signs(name, n):
    seed = int(hx(["credit-right-reflection", PRE, name])[:16], 16)
    return np.random.default_rng(seed).choice([-1, 1], size=n)


def branch(token_pairs):
    """Prefix and candidate-token *identity*, independent of display order."""
    a, b = token_pairs
    for j, (i, k) in enumerate(zip(a, b)):
        if i != k:
            return a[:j], (i, k), min(len(a), len(b)) - j - 1
    return None


def response(task, text):
    return text if task == "bird" else f"```python\n{text.strip()}\n```"


def render_pair(task, row, schema, left, right):
    if task == "bird":
        from exp1320_e81_bird_sameslot import render_sql_prompt

        return render_sql_prompt(
            schema[row["db_id"]], row["db_id"], row["question"], row["evidence"], left, right
        )
    from exp1317_e82_lcb_upgrade import _render_sd

    return _render_sd(row, left, right)


def prefix_cases(tok, reader, task, row, schema, proposals):
    texts = tuple(proposals)
    if not all(x and x.strip() and x.strip() != "[no complete query]" for x in texts):
        return "missing", None
    if texts[0].strip() == texts[1].strip():
        return "same", None
    # Keep both response strings in a common identity order. Reverse only the prompt.
    opts = dict(tokenize=False, add_generation_prompt=True)
    if reader == "qwen3":
        opts["enable_thinking"] = False
    prompt = []
    token_pair = None
    for order in (texts, texts[::-1]):
        messages = render_pair(task, row, schema, *order)
        ps = tok.apply_chat_template(messages, **opts)
        enc = lambda t: tok.encode(t, add_special_tokens=False)
        p = enc(ps)
        pair = [enc(ps + response(task, x) + (tok.eos_token or "")) for x in texts]
        if any(q[: len(p)] != p for q in pair):
            return "boundary", None
        pair = [q[len(p) :] for q in pair]
        if token_pair is not None and pair != token_pair:
            return "different", None
        token_pair = pair
        prompt.append(p)
    assert prompt[0] != prompt[1]
    result = branch(token_pair)
    if not result:
        return "no_split", None
    prefix, ids, remain = result
    if max(map(len, prompt)) + len(prefix) > 8192:
        return "length", None
    return "kept", dict(
        prompts=[p + prefix for p in prompt],
        tokens=list(ids),
        prefix=len(prefix),
        remain=max(0, remain - int(bool(tok.eos_token))),
    )


def prepare(tok, task, reader, p):
    schema = load_json(ORAL / "e23_c2/sql_schemas.json") if task == "bird" else None
    left, updated, right = PAIRS[task]
    rows = []
    counts = {}
    for name, source in zip(LINES, (left, updated), strict=True):
        ct = Counter()
        for i, row in enumerate(p.rows):
            texts = (p.proposals[source][i], p.proposals[right][i])
            status, x = prefix_cases(tok, reader, task, row, schema, texts)
            ct[status] += 1
            if x:
                prompts = x.pop("prompts")
                rows.append(
                    dict(
                        line=name,
                        i=i,
                        id=row["id"],
                        **x,
                        digests=[hx(y) for y in prompts],
                        lengths=list(map(len, prompts)),
                        prompts=prompts,
                    )
                )
        counts[name] = dict(ct)
    return rows, counts


def metadata(rows):
    return [{k: v for k, v in r.items() if k != "prompts"} for r in rows]


def batches(rows):
    # Right padding, no truncation, exactly the same batches for all edits.
    jobs = sorted(product(range(len(rows)), range(2)), key=lambda x: rows[x[0]]["lengths"][x[1]])
    chunk = []
    for i, s in jobs:
        n = rows[i]["lengths"][s]
        if chunk and ((len(chunk) + 1) * n > 18000 or len(chunk) >= 20):
            yield chunk
            chunk = []
        chunk.append((i, s))
    if chunk:
        yield chunk


def panel(task):
    p = load_panel(task, models=PAIRS[task])
    assert len(p.rows) == {"bird": 934, "lcb": 221}[task]
    if task == "lcb":
        for m, attr in zip(PAIRS[task], ["code_incumbent", "code_replacement", "code_anchor"]):
            assert [r[attr] for r in p.rows] == p.proposals[m]
    else:
        for m in PAIRS[task]:
            assert [r["cands"][m] for r in p.rows] == p.proposals[m]
    return p
