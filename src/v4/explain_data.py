"""Validate single-proposal explanations, freeze rows and count plan-specific numbers."""

from argparse import ArgumentParser
from collections import Counter
from random import Random
from pathlib import Path
import re
from fractions import Fraction
from tiebench import load_json, save_json, hx, sha256_file
from . import (
    explain_label as lab,
    prose,
    prose_check,
    path_values as p,
    path_pack as cache,
    path_check,
    mode_engine,
    token_credit,
)
from .explain_label import OUT, LOCAL, PLAN

BANK = OUT / "pack.json"
ARMS = ("forkF", "forkL", "wholeF", "wholeL", "sym")
SEEDS = (180001, 180002, 180003)
WEIGHTED = True
ROWS = ("gsm", "svamp", "tab")


def table(m):
    return LOCAL / "pack" / (m + ".gz")


def collect():
    items = lab.questions()
    replies = {}
    names = {}
    tok = p.tokenizers([lab.TEACHER])[lab.TEACHER]
    for shard in lab.PARTS:
        part = items[shard :: len(lab.PARTS)]
        folder, cfg = lab.station(shard, part)
        receipt, rows = lab.collect(folder, cfg)
        for (i, q), z in zip(part, rows, strict=True):
            assert z["id"] == i and i not in replies
            assert z["n_in"] == len(p.v.encode(tok, lab.TEACHER, q))
            replies[i] = z
        names[str(shard)] = dict(
            n=len(rows),
            source=sha256_file(folder / "complete.json"),
            file=receipt["file"],
        )
    return replies, names


def prompts(toks, q, s, t):
    return {
        m: [p.v.encode(tok, m, prose.text(q, s, t, mode)) for mode in prose.MODES[1:]]
        for m, tok in toks.items()
    }


def copies(x, y, text):
    """A plan-specific subtotal appears in digits before the box. Not semantic verification."""
    s = re.split(r"\\(?:boxed|fbox)\s*\{", text, maxsplit=1)[0]
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    found = {Fraction(n) for n in re.findall(r"(?<![\d.])[+-]?\d+(?:\.\d+)?(?!\d)", s)}
    unique = set(p.trace(x)[:-1]) - set(p.trace(y)) - {x.final}
    return bool(found & unique)


def collect_examples(toks):
    raw, history = collect()
    counts = Counter()
    valid = {1: [], 2: []}
    for i, q, g, s, t, x, y in lab.roster():
        which = [j for j, w in enumerate((x, y)) if w.final == g]
        d = len(which)
        counts[f"eligible_{d}"] += 1
        targets = [raw[i + ":" + str(j)] for j in which]
        yes = [prose_check.point(z, g, None)[3] for z in targets]
        counts["individual_pass"] += sum(yes)
        counts["individual_cap"] += sum(not z["ended"] for z in targets)
        if not all(yes):
            continue
        counts[f"correct_{d}"] += 1
        answers = [v["raw"] for v in targets]
        if len(set(answers)) != d:
            continue
        inp = prompts(toks, q, s, t)
        if d == 1:
            answers *= 2
        out = {
            m: [
                tok.encode(w, add_special_tokens=False) + [tok.eos_token_id]
                for w in answers
            ]
            for m, tok in toks.items()
        }
        if not all(
            toks[m].decode(t[:-1]) == a and toks[m].eos_token_id not in t[:-1]
            for m, pair in out.items()
            for t, a in zip(pair, answers, strict=True)
        ):
            continue
        if max(max(map(len, inp[m])) + max(map(len, out[m])) for m in toks) > 1536:
            continue
        aligned = d == 2 and copies(x, y, answers[0]) and copies(y, x, answers[1])
        valid[d].append((i, inp, out, d, aligned))
        counts[f"ready_{d}"] += 1
        counts["aligned"] += int(aligned)
    n = min(768, len(valid[2]), 2 * len(valid[1])) // 16 * 16
    print(dict(counts), n, flush=True)
    assert n >= 256
    examples = []
    for d in (2, 1):
        examples += sorted(
            valid[d], key=lambda row: hx(["explanation-keep", d, row[0]])
        )[: (n if d == 2 else n // 2)]
    counts.update(
        selected_ties=n,
        selected_winners=n // 2,
        selected_aligned=sum(int(v[-1]) for v in examples),
    )
    assert len({e[0] for e in examples}) == n + n // 2
    return examples, dict(counts), history


def evaluation():
    collection = list(prose.split())
    other = [i for _, (task, i, *_) in collection if task == "tab"]
    assert len(set(other)) == len(other) == 5710
    sample = set(sorted(other, key=lambda i: hx(["explanation-reference", i]))[:1000])
    for part, (task, i, q, g, (s, x), (t, y)) in collection:
        flags = path_check.conditions(q, g, x, y, s, t)
        use = task != "tab" or i in sample
        if use or flags["hidden"]:
            yield part, (task, i, q, g, (s, x), (t, y)), flags, use


def batch(z, m):
    data = []
    for part, (task, i, q, g, (s, x), (t, y)), flags, use in evaluation():
        for mo, ids in zip(prose.MODES[1:], prompts({m: z}, q, s, t)[m], strict=True):
            data.append([i + ":" + mo, ids])
    assert (
        2 * 3319 <= len(data) <= 2 * 3815 and max(len(ids) for k, ids in data) <= 2048
    )
    return data


def teach(rows, seed, arm):
    assert arm in ARMS and seed in SEEDS
    order = list(rows)
    Random(seed).shuffle(order)
    result = []
    changed = answers = total = zero = 0
    loc = []
    for k, (a, b), (x, y), n in order:
        assert (x != y) == (n == 2)
        masks, _, j = token_credit.credit_masks(x, y, n == 2)
        if n == 2:
            loc.append(j)
            zero += int(j == 0)
        credits = (
            masks[arm]
            if not arm.startswith("whole")
            else (
                [
                    [
                        (2 if ((arm == "wholeF") == (i in (0, 3))) else 0)
                        if n == 2
                        else 1
                    ]
                    * len(t)
                    for i, t in enumerate((x, x, y, y))
                ]
            )
        )
        for i, (q, t) in enumerate(((a, x), (b, x), (a, y), (b, y))):
            w = credits[i]
            assert len(t) == len(w)
            if i in (0, 2):
                assert all(u + v == 2 for u, v in zip(w, credits[i + 1], strict=True))
            result.append((q, t, w))
            total += len(t)
            answers += sum(w)
            changed += sum(s != 1 for s in w)
    assert answers == total and len(result) % 16 == 0
    if arm.startswith("fork"):
        assert changed == 4 * len(loc)
    return result, dict(
        steps=len(result) // 16,
        indices=hx([k for k, *_ in order]),
        tokens=total,
        rows=len(result),
        changes=changed,
        zero_at=zero,
        earlier=sum(loc),
        ties=len(loc),
        credit=hx(result),
    )


def info():
    return dict(
        plan=PLAN,
        training=sha256_file(__file__),
        teacher=sha256_file(lab.__file__),
        base=sha256_file(prose.BANK),
        code={
            Path(m.__file__).stem: sha256_file(m.__file__)
            for m in (prose_check, path_check, token_credit, mode_engine, cache)
        },
    )


def freeze(check):
    toks = p.tokenizers(p.READERS)
    examples, stats, teacher = collect_examples(toks)
    receipt = {}
    for m, tok in toks.items():
        tr = [[i, inputs[m], labels[m], n] for i, inputs, labels, n, _ in examples]
        ev = batch(tok, m)
        assert {z[0] for z in tr}.isdisjoint(x.rsplit(":", 1)[0] for x, y in ev)
        path = table(m)
        if not path.exists() and not check:
            cache.write(path, [tr, ev])
        assert list(cache.decode(path)) == [tr, ev]
        by = {str(seed): {a: teach(tr, seed, a)[1] for a in ARMS} for seed in SEEDS}
        receipt[m] = dict(
            file=sha256_file(path), schedules=by, tr=hx(tr), ev=hx(ev), length=len(ev)
        )
        print(m, by[str(SEEDS[0])][ARMS[0]], flush=True)
    doc = dict(summary=stats, collection=teacher, packed=receipt, protocol=info())
    if not check and not BANK.exists():
        save_json(BANK, doc)
    assert load_json(BANK) == doc


def training(cfg, tok):
    tr = next(cache.decode(table(cfg["model"])))
    data, out = teach(tr, cfg["seed"], cfg["arm"])
    assert out == cfg["contract"]
    return data, out


if __name__ == "__main__":
    p0 = ArgumentParser()
    p0.add_argument("--check", action="store_true")
    freeze(p0.parse_args().check)
