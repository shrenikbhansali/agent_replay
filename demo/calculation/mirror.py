"""Prepare a public-list SFT history with the passing solutions in reverse order."""

import json
from pathlib import Path
import random

import mechanics as m

BASE = Path(__file__).resolve().parent


def permute(row):
    good = row["pass_idxs"]
    slots = list(range(row["k"]))
    for j, k in zip(good, reversed(good), strict=True):
        slots[j] = k
    assert all(i == slots[slots[i]] for i in range(len(slots)))
    x = dict(row, jud_idx=slots[row["jud_idx"]])
    for field in ("candidates", "cand_boxed"):
        x[field] = [row[field][i] for i in slots]
        assert row[field][row["jud_idx"]] == x[field][x["jud_idx"]]
    return x, slots


def paired(config, tok, cache, logged, original):
    """Keep each tokenized reply, changing only the order of passes in the prompt."""
    audit = json.loads((BASE / "pass_order.json").read_bytes())
    assert not audit["veto"]
    rows = list(cache[0])
    reader = config["reader"]
    order = [[r["id"], permute(r)[1]] for r in rows]
    assert audit["order"] == m.hx(order)
    random.Random(config["seed"]).shuffle(rows)
    signals = {}
    training = []
    moved = 0
    changed = 0
    for r, (before, reply, edit) in zip(rows, logged, strict=True):
        new, _ = permute(r)
        assert r == permute(new)[0]
        assert edit is None
        assert before == m.encode(tok, reader, r, "original")
        after = m.encode(tok, reader, new, "original")
        assert len(before) == len(after)
        assert len(after) + len(reply) <= config["limit"]
        assert (
            tok.encode(new["candidates"][new["jud_idx"]], add_special_tokens=False)
            + [tok.eos_token_id]
            == reply
        )
        assert (after != before) == (new["candidates"] != r["candidates"])
        changed += after != before
        moved += new["jud_idx"] != r["jud_idx"]
        i = r["id"]
        signals[i] = [i, m.hx(before), m.hx(after), m.hx(reply)]
        training.append((after, reply, None))
    out = m.hx([signals[i] for i in sorted(signals)])
    assert audit["writers"][reader]["digest"] == out
    assert len(training) == len(signals) == 2048
    assert changed == audit["counts"]["changed_prompt"] == 753
    assert moved == audit["counts"]["changed_position"] == 690
    assert sum(len(y) for x, y, e in training) == original["total_answers"]
    return training, dict(
        steps=original["steps"],
        paired=out,
        sequence=m.hx([signals[r["id"]] for r in rows]),
        replies=m.hx([m.hx(y) for x, y, e in training]),
        target_tokens=original["total_answers"],
    )
