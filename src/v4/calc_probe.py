"""A held-out operand intervention, selected without loading a writer's responses."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tiebench import hx, save_json, sha256_file, load_json

from . import ROOT, RUN, REPORT, exact_expression as expr, invoice_run as tokens
from . import path_values as p, path_run, path_pack
from . import equation_grade as g

LOCK = "065f43c0222045260bc85960757e1942475dd9c897406991c79ada3daa4ede7f"
SEEDS = p.SEEDS
MODELS = p.READERS
ARMS = p.ARMS[:2]
INTERNAL = RUN / "calculation"
OUT = REPORT / "calculation"
BANK = OUT / "enrollment.json"
STEPS = (1, -1, 2, -2, 3, -3, 5, -5, 10, -10)


def protect(q, s, t, x, y):
    answers = (x.final, y.final)
    text = q + "\n" + s + "\n" + t
    return all(
        p.number(a) not in text
        and a not in p.trace(x)[:-1]
        and a not in p.trace(y)[:-1]
        for a in answers
    )


def change(q, s, t, x, y, k):
    before = p.trace(y)[: k + 1]
    for z in reversed(list(expr.LEX.finditer(t))):
        if not z.group().isdigit():
            continue
        v = int(z.group())
        for jump in STEPS:
            # Do not change sign, including for zero.
            if v == 0 or v + jump <= 0:
                continue
            u = t[: z.start()] + str(v + jump) + t[z.end() :]
            w = expr.parse(u)
            if not g.legal(w) or w.final in (x.final, y.final):
                continue
            if p.trace(w)[: k + 1] != before or len(p.trace(w)) != len(p.trace(y)):
                continue
            if not p.conflict(q, x.final, x, w) or not protect(q, s, u, x, w):
                continue
            assert len(y.literals) == len(w.literals)
            assert [b - a for a, b in zip(y.literals, w.literals) if a != b] == [jump]
            assert w.final not in p.trace(y)[:-1]
            return u, w, jump
    return None


def rows():
    for task, idx, q, gold, (s, x), (t, y) in g.roster("o37", "test"):
        if not p.conflict(q, gold, x, y):
            continue
        good = int(y.final == gold)
        if good:
            s, t, x, y = t, s, y, x
        assert x.final == gold and y.final != gold and g.legal(x) and g.legal(y)
        k = None
        altered = None
        if len(x.steps) > 1 and len(y.steps) > 1 and protect(q, s, t, x, y):
            k = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(p.trace(x)[:-1], p.trace(y)[:-1]))
                    if a != b
                ),
                None,
            )
            if k is not None:
                altered = change(q, s, t, x, y, k)
        yield dict(
            task=task,
            id=idx,
            q=q,
            gold=gold,
            good=good,
            correct=(s, x),
            bad=(t, y),
            k=k,
            edited=altered,
        )


def views(index, r):
    s, x = r["correct"]
    k = r["k"]
    for side in (0, 1):
        for edit in (0, 1):
            if edit and r["edited"] is None:
                continue
            t, y = (r["edited"] if edit else r["bad"])[:2]
            prompt = p.display(r["q"], *((s, t) if not side else (t, s)), "choose")
            key = f"{index}.{side}.{edit}."
            yield key + "free", prompt, "", ""
            if k is not None:
                for token, v in [("right", x), ("wrong", y)]:
                    tr = p.trace(v)
                    yield (
                        key + token,
                        prompt,
                        p.render(tr[: k + 1]) + "\n",
                        p.render(tr),
                    )


def ready(r):
    def labels(z):
        return [str(v) for v in p.trace(z)]

    return [
        r["task"],
        r["id"],
        r["good"],
        r["k"],
        labels(r["correct"][1]),
        labels(r["bad"][1]),
        [r["edited"][0], labels(r["edited"][1]), r["edited"][2]]
        if r["edited"]
        else None,
    ]


def encoded(tok, reader, bank):
    ops = []
    checks = []
    for n, rec in enumerate(bank):
        for key, q, pre, full in views(n, rec):
            context = tokens.encode(tok, reader, q)
            if pre:
                y = tokens.labels(tok, pre, False)
                assert tokens.labels(tok, full)[: len(y)] == y
                context += y
            assert 0 < len(context) < 2048
            ops.append((key, context))
            if key.endswith(".0.free"):
                checks.append((key, context))
    assert len(checks) == 2 * len(bank)
    assert len(set(k for k, x in ops)) == len(ops)
    return (
        ops,
        checks,
        dict(
            full=hx(ops),
            raw=hx(checks),
            items=len(ops),
            longest=max(len(x) for k, x in ops),
        ),
    )


def inventory(verify=False):
    assert sha256_file(ROOT / "prereg/v4_calculation_replay.md") == LOCK
    bank = list(rows())
    assert len(bank) == 924 and len(set(x["id"] for x in bank)) == 924
    codes = Counter()
    tasks = {}
    for t, total in zip(("gsm", "svamp", "tab"), [247, 181, 496], strict=True):
        cases = [v for v in bank if v["task"] == t]
        assert len(cases) == total
        for v in cases:
            if v["edited"]:
                codes[str(v["edited"][2])] += 1
        tasks[t] = dict(
            n=total,
            ids=hx([v["id"] for v in cases]),
            force=sum(v["k"] is not None for v in cases),
            edit=sum(bool(v["edited"]) for v in cases),
            distinct=hx([ready(v) for v in cases]),
        )
    prompts = {}
    for m, tok in p.tokenizers(MODELS).items():
        ops, refs, receipt = encoded(tok, m, bank)
        needed = {
            f"o37:{v['id']}:choose{j^v['good']}": f"{i}.{j}.0.free"
            for i, v in enumerate(bank)
            for j in range(2)
        }
        a, meta = path_pack.read(m, "test")
        assert dict(refs) == {needed[k]: x for k, x, _ in a if k in needed}
        prompts[m] = dict(
            **receipt,
            train=sha256_file(path_pack.paths(m, "train")[1]),
            test=sha256_file(path_pack.paths(m, "test")[1]),
        )
    rec = dict(
        protocol=LOCK,
        inputs=prompts,
        tasks=tasks,
        changes=dict(codes),
        code={
            Path(u.__file__).name: sha256_file(u.__file__)
            for u in (p, g, expr, path_pack, path_run, tokens)
        },
        generator=sha256_file(__file__),
    )
    if not BANK.exists() and not verify:
        save_json(BANK, rec)
    assert load_json(BANK) == rec
    print(
        "verified",
        [(k, m["n"], m["force"], m["edit"]) for k, m in tasks.items()],
        codes,
        hx(rec),
    )


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--verify", action="store_true")
    inventory(**vars(a.parse_args()))
