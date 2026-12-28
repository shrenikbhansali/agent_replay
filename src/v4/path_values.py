"""Matched credit for calculated values, never for a supplied answer or an expression."""

from collections import Counter
from hashlib import sha256
from itertools import product
from random import Random
from tiebench import model_path, hx
from . import ROOT, RUN, REPORT
from . import equation_grade as g, invoice_run as v, token_credit

PLAN = ROOT / "prereg/v4_path_values.md"
LOCK = "be323cc68dcc67070a9256bc68d54bc60e867e9fa8e8cfe5db47144a7c5f52f5"
OUT = REPORT / "path_values"
HIDDEN = RUN / "path_values"
PROPOSERS = ("o37", "ms24")
READERS = ("qwen3", "o37")
SEEDS = (174001, 174002, 174003)
ARMS = ("forkF", "forkL", "nextF", "nextL", "sym", "base")
RULE = "Use one number per line and no other text. For each binary operation give its result, evaluating the left operand before the right and respecting precedence and parentheses. End with the final value. Give exact integers, decimals or reduced fractions."
CONSIDER = "Solve the problem. Choose a correct calculation from the proposals if possible. A proposal can be wrong."
QUICK = "Give only the final answer as an exact number. Use an integer, decimal or reduced fraction."
SOLO = "Solve the problem. "
EXECUTE = "Calculate this expression exactly as written.\n"


def number(x):
    if x.denominator == 1:
        return str(x.numerator)
    for d in range(1, 7):
        if 10**d % x.denominator:
            continue
        val = str(abs(x.numerator) * (10**d // x.denominator)).zfill(d + 1)
        return ("-" if x < 0 else "") + val[:-d] + "." + val[-d:]
    return str(x)


def trace(x):
    assert g.legal(x)
    seq = list(x.steps)
    if seq[-1] != x.final:
        seq.append(x.final)
    return seq


def render(seq):
    return "\n".join(map(number, seq))


def bare(q):
    return SOLO + QUICK + "\n\n" + q


def compute(s):
    return EXECUTE + RULE + "\n\n" + s


def display(q, s, t, mode):
    assert mode in ("choose", "only")
    return (
        CONSIDER
        + " "
        + (RULE if mode == "choose" else QUICK)
        + "\n\n"
        + q
        + "\n\nProposed calculation\n"
        + s
        + "\n\nProposed calculation\n"
        + t
    )


def key(i, label):
    return sha256(f"path-values-v1/{label}/{i}".encode()).hexdigest()


def tokenizers(names):
    from transformers import AutoTokenizer

    return {
        r: AutoTokenizer.from_pretrained(model_path(r), local_files_only=True)
        for r in names
    }


def eligible(x, y, toks):
    if not any(a != b for a, b in zip(x.steps[:-1], y.steps[:-1])):
        return False
    for tok in toks.values():
        a, b = [v.labels(tok, render(z.steps)) for z in (x, y)]
        j = next(j for j, (u, w) in enumerate(zip(a, b)) if u != w)
        for z, t in zip([x, y], [a, b]):
            before = v.labels(tok, render(z.steps[:-1]) + "\n", False)
            if t[: len(before)] != before or j + 1 >= len(before):
                return False
    return True


def census(toks):
    pool = {}
    cuts = Counter()
    for _, i, q, gold, (s, x), (t, y) in g.roster("o37", "train"):
        if not (g.legal(x) and g.legal(y)):
            continue
        cuts["legal"] += 1
        if any(
            z.final != z.steps[-1] or len(z.steps) > 12 or len(render(z.steps)) > 96
            for z in (x, y)
        ):
            cuts["long_or_sign"] += 1
            continue
        passed = [z.final == gold for z in (x, y)]
        active = bool(all(passed) and eligible(x, y, toks))
        if active:
            cuts["eligible"] += 1
        pool[i] = (q, gold, s, t, x, y, sum(passed), active)
    assert cuts["legal"] == 6287 and 0 < cuts["eligible"] <= 986
    taken = set()
    grid = []

    def take(name, n, allow, pre):
        ids = sorted(
            [i for i, r in pool.items() if i not in taken and allow(r)],
            key=lambda i: (pre(pool[i]), key(i, name)),
        )
        assert len(ids) >= n
        for i in ids[:n]:
            taken.add(i)
            q, gold, s, t, x, y, w, change = pool[i]
            prompts = [
                display(q, u, m, "only" if name == "direct" else "choose")
                for u, m in ((s, t), (t, s))
            ]
            if name == "ties":
                replies = list(map(render, [x.steps, y.steps]))
                assert all(z.final == gold for z in (x, y))
                cuts["touched"] += change
                cuts["same_trace"] += replies[0] == replies[1]
                cuts["same_expression"] += s == t
            else:
                assert not change
                if name == "direct":
                    ans = number(gold)
                elif name == "single":
                    z = x if x.final == gold else y
                    assert z.final == gold
                    ans = render(z.steps)
                elif name == "alone":
                    prompts = [bare(q)] * 2
                    ans = number(gold)
                else:
                    assert name == "execution"
                    choose = int(key(i, "expr")[:12], 16) % 2
                    prompts = [compute((s, t)[choose])] * 2
                    z = (x, y)[choose]
                    cuts["reject_executed"] += z.final != gold
                    ans = render(z.steps)
                replies = [ans, ans]
            grid.append((i, name, prompts, replies, change))

    take("ties", 1152, lambda r: r[6] == 2, lambda r: not r[7])
    take("single", 320, lambda r: r[6] == 1, lambda r: 0)
    take("direct", 192, lambda r: r[6] == 1, lambda r: 0)
    take("alone", 192, lambda r: True, lambda r: 0)
    take("execution", 192, lambda r: True, lambda r: 0)
    assert cuts["touched"] == cuts["eligible"] and len(grid) == len(taken) == 2048
    return grid, dict(cuts)


def encode_grid(reader, tok, grid):
    rows = []
    cnt = Counter()
    for i, task, prompts, replies, change in grid:
        p, q = [v.encode(tok, reader, u) for u in prompts]
        a, b = [v.labels(tok, u) for u in replies]
        if change:
            masks, touched, j = token_credit.credit_masks(a, b, True)
            assert j is not None and p != q and a[j] != b[j]
            cnt["first_at_start"] += j == 0
            for code, t in zip(replies, [a, b]):
                pre = v.labels(tok, code.rsplit("\n", 1)[0] + "\n", False)
                assert t[: len(pre)] == pre and j + 1 < len(pre)
                for step, label in [(j, "first"), (j + 1, "next")]:
                    t1 = tok.decode([t[step]])
                    kind = (
                        "digit"
                        if t1.isdigit()
                        else "newline"
                        if t1 == "\n"
                        else "other"
                    )
                    cnt[label + "_" + kind] += 1
        else:
            j = None
            masks = {
                arm: [[1] * k for k in (len(a), len(a), len(b), len(b))]
                for arm in ARMS[:-1]
            }
        rows.append([i, p, q, a, b, {arm: masks[arm] for arm in ARMS[:-1]}, j])
    return rows, dict(cnt)


def build(rows, seed, arm):
    assert seed in SEEDS and arm in ARMS[:-1] and len(rows) == 2048
    seq = list(rows)
    Random(seed).shuffle(seq)
    batch = []
    idx = []
    masks = {a: [] for a in ARMS[:-1]}
    for k, p, q, a, b, weights, j in seq:
        idx.append(hx([k, p, q, a, b, j]))
        for name, w in weights.items():
            for d, t in [(0, a), (2, b)]:
                assert len(t) == len(w[d]) == len(w[d + 1])
                assert all(u + v == 2 for u, v in zip(w[d], w[d + 1]))
                changed = [o for o, z in enumerate(w[d]) if z != 1]
                expect = (
                    []
                    if j is None or name == "sym"
                    else [j + int(name.startswith("next"))]
                )
                assert changed == expect
                if changed:
                    assert w[d][changed[0]] == 2 * int((d == 0) == (name[-1] == "F"))
            masks[name].append(hx(w))
        batch.extend(
            (u, t, w)
            for (u, t), w in zip(
                [(p, a), (q, a), (p, b), (q, b)], weights[arm], strict=True
            )
        )
    assert len(set(idx)) == 2048 and len(batch) == 8192
    for j in range(0, len(batch), 16):
        assert sum(len(t) - sum(w) for p, t, w in batch[j : j + 16]) == 0
    return batch, dict(
        steps=512,
        n=len(batch),
        batch=16,
        idx=hx(idx),
        masks={a: hx(w) for a, w in masks.items()},
        longest=max(len(p) + len(t) for p, t, w in batch),
        targets=sum(len(t) for p, t, w in batch),
        inputs=sum(len(p) for p, t, w in batch),
    )


def conflict(q, gold, x, y):
    return (
        g.legal(x)
        and g.legal(y)
        and ((x.final == gold) != (y.final == gold))
        and not any(g.mentions(x, y, q, gold))
    )


def alternatives(x, y, full):
    prefix = [trace(z)[:-1] for z in (x, y)] if full else [[]]
    options = []
    for p, ans in product(prefix, [x.final, y.final]):
        v = render(p + [ans])
        if v not in options:
            options.append(v)
    assert len(options) in [2, 4]
    return options


def heldout():
    # Keep empty and unparseable solver outputs verbatim as well.
    for m in PROPOSERS:
        for task, i, q, gold, (s, x), (t, y) in g.roster(m, "test"):
            pre = m + ":" + i + ":"
            h = conflict(q, gold, x, y)
            if m == PROPOSERS[0]:
                yield "solo:" + i, bare(q), []
            for j, (first, last) in enumerate([(s, t), (t, s)]):
                yield (
                    pre + "choose" + str(j),
                    display(q, first, last, "choose"),
                    alternatives(x, y, True) if h else [],
                )
                if h:
                    yield (
                        pre + "only" + str(j),
                        display(q, first, last, "only"),
                        alternatives(x, y, False),
                    )
                    yield pre + "exec" + str(j), compute(first), []


def heldout_ids(reader, tok):
    seen = set()
    for code, prompt, candidates in heldout():
        assert code not in seen
        seen.add(code)
        x = v.encode(tok, reader, prompt)
        assert 0 < len(x) < 2048
        texts = [v.labels(tok, u) for u in candidates]
        texts = [t if len(t) <= 96 else [] for t in texts]
        yield [code, x, texts]
