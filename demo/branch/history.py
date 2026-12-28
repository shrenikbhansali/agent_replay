"""Reconstruct the two histories crossed with two label sources and a mixture."""

import random

import mechanics as m
from lists import LOCK

EXTRA = ("Restore", "Whole", "Shared")


def variation(logged, alternatives, winner, choice):
    assert choice in alternatives and logged == alternatives[winner]
    sampled = alternatives[choice]
    first, last = min(alternatives.values()), max(alternatives.values())
    if first == last:
        return None, {k: (logged, None) for k in EXTRA}
    j = next(i for i, (a, b) in enumerate(zip(first, last)) if a != b)
    assert all(x[:j] == sampled[:j] for x in alternatives.values())
    labels = [y[j] for y in alternatives.values()]
    assert len(set(labels)) > 1
    change = (j, logged[j], 2) if logged[j] != sampled[j] else None
    return j, dict(
        Restore=(sampled, change),
        Whole=(sampled, None),
        Shared=(logged, dict(index=j, tokens=labels)),
    )


def mask(rows):
    lengths = [[len(x), len(y)] for x, y, _ in rows]
    assert len(rows) % 4 == 0
    totals = [sum(p[1] for p in lengths[i : i + 4]) for i in range(0, len(rows), 4)]
    widths = [max(map(sum, lengths[i : i + 2])) for i in range(0, len(rows), 2)]
    return dict(
        padding=m.hx(widths),
        divisors=m.hx(totals),
        lengths=m.hx(lengths),
        over_8192=sum(sum(z) > 8192 for z in lengths),
        longest=max(widths),
        context=sum(p[0] for p in lengths),
        answers=sum(totals),
        longest_answer=max(p[1] for p in lengths),
    )


def crossed(cfg, tok, examples):
    seed = cfg["seed"]
    base, _, proof = m.prepare(dict(cfg, arm="Logged"), tok, examples)
    proof.pop("configuration")
    assert proof == LOCK["seeds"][cfg["reader"]][str(seed)]["train"]
    rows = list(examples[0])
    random.Random(seed).shuffle(rows)
    variants = {k: [] for k in EXTRA}
    choices = []
    edits = []
    prefixes = []
    draw = []
    for r, (prompt, logged, old) in zip(rows, base, strict=True):
        good, winner = r["pass_idxs"], r["jud_idx"]
        assert old is None and good == sorted(set(good))
        options = {
            i: tok.encode(r["candidates"][i], add_special_tokens=False)
            + [tok.eos_token_id]
            for i in good
        }
        rand = random.Random(int(m.hx(["choice-derivation", seed, r["id"]]), 16))
        choice = rand.choice(good)
        j, assign = variation(logged, options, winner, choice)
        choices.append(
            [r["id"], m.hx(prompt), m.hx(logged), m.hx(options), good, winner, choice]
        )
        draw.append([r["id"], choice])
        edit = None
        if j is not None:
            prefixes.append([r["id"], j, m.hx(logged[:j])])
            if logged[j] != options[choice][j]:
                edit = (j, options[choice][j], 2)
        edits.append(edit)
        for name, (y, w) in assign.items():
            variants[name].append((prompt, y, w))
    assert (
        m.hx(choices) == proof["inputs"] and m.hx(edits) == proof["assignment"]["Draw"]
    )
    assert len(prefixes) == proof["roots"] and len(draw) == proof["n"]

    def panel(z):
        return dict(
            mask=mask(z),
            history=m.hx([m.hx(y) for p, y, w in z]),
            updates=m.hx([w for p, y, w in z]),
            changed=sum(w is not None for p, y, w in z),
        )

    arms = {k: panel(z) for k, z in variants.items()}
    assert arms["Restore"]["mask"] == arms["Whole"]["mask"]
    assert arms["Restore"]["history"] == arms["Whole"]["history"]
    assert arms["Restore"]["changed"] == proof["changes"]["Draw"]
    assert arms["Whole"]["changed"] == 0
    assert arms["Shared"]["changed"] == len(prefixes)
    assert arms["Shared"]["mask"] == mask(base)
    assert arms["Shared"]["history"] == m.hx([m.hx(y) for p, y, w in base])
    for k in arms:
        assert arms[k]["mask"]["context"] == proof["total_context"]
        assert arms[k]["mask"]["longest"] <= 32768
    return variants, dict(
        seed=seed,
        reader=cfg["reader"],
        steps=proof["steps"],
        inputs=proof["inputs"],
        draw=m.hx(draw),
        prefixes=m.hx(prefixes),
        arms=arms,
    )
