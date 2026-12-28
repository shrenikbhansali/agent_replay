"""One expression, two legal orders, no proposed solution, grade or prefill at free test."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from operator import add, mul
from random import Random
import re
from tiebench import load_json, save_json, hx, sha256_file
from . import (
    ROOT,
    REPORT,
    RUN,
    group_data as d,
    group_bank,
    group_run,
    invoice_run as v,
    path_pack as pack,
)

PLAN = "983dc649f81be744e0d047fb35010b74c9a08a0d0772e89a91c5a976fc68a968"
LOCAL = RUN / "round_number"
OUT = REPORT / "round_number"
BANK = OUT / "inputs.json"
SYNTH = ("product", "sum")
PANELS = SYNTH + d.ACADEMIC + ("implicit",)
KINDS = ("work", "direct", "supply0", "supply1", "only0", "only1")
READERS = d.WRITERS
SEEDS = d.SEEDS
ARMS = d.ARMS
DOSE = (0, 256)


def legal(m, n, a, s):
    return (
        m in READERS
        and n in DOSE
        and a in ARMS
        and s in SEEDS
        and (n == 0 or a in ARMS[:2])
        and (a != "base" or s == SEEDS[0])
    )


def table(m):
    return LOCAL / "pack" / (m + ".gz")


def sources(m):
    assert sha256_file(ROOT / "prereg/v4_shortcut.md") == PLAN
    return dict(
        lock=PLAN,
        source=sha256_file(__file__),
        parent=sha256_file(group_bank.paths(m)[2]),
        bank=sha256_file(group_bank.__file__),
        trainer=sha256_file(group_run.__file__),
        data=sha256_file(d.__file__),
        tokenizer=sha256_file(v.__file__),
        encoding=sha256_file(pack.__file__),
    )


def carry(x, y, op):
    if op == "+":
        return any(int(i) + int(j) >= 10 for i, j in zip(str(x)[::-1], str(y)[::-1]))
    assert op == "*"
    # At least one elementary digit product or the sum in one raw column exceeds nine.
    counts = Counter()
    for i, u in enumerate(str(x)[::-1]):
        for j, w in enumerate(str(y)[::-1]):
            counts[i + j] += int(u) * int(w)
    return any(v >= 10 for v in counts.values())


def normalize(triple):
    return tuple(sorted(triple))


def academic(task, excluded):
    assert task in d.ACADEMIC
    for i, (q, pairs) in enumerate(d.public(task)):
        for form, label in pairs:
            try:
                x, values, which = d.parse(form)
                key = Fraction(str(label).strip())
            except (
                ValueError,
                TypeError,
                ZeroDivisionError,
                SyntaxError,
                KeyError,
                AttributeError,
            ):
                continue
            if (
                min(x) < 2
                or x[0] == x[-1]
                or values[0][1] != values[1][1]
                or key != values[0][1]
            ):
                continue
            if normalize(x) in excluded:
                continue
            if not (form.count("+") == 2 or form.count("*") == 2):
                continue
            op = "+" if form.count("+") == 2 else "*"
            f = add if op == "+" else mul
            a, b, c = x
            assert key == f(f(a, b), c) and len(re.findall(r"[+*]", form)) == 2
            yield task, i, x, op, q
            break


def inventory():
    train, dev = d.draw()
    taken = {normalize(x) for x, t in train}
    public = [r for k in d.ACADEMIC for r in academic(k, taken)]
    duplicate = Counter((t[3], min(t[2], t[2][::-1])) for t in public)
    taken.update(normalize(x) for x in dev)
    taken.update(normalize(t[2]) for t in public)
    rng = Random(182701)
    rows = []
    for op in ("*", "+"):
        key = SYNTH[op == "+"]
        idx = 0
        for size in (0, 1):
            for target in (100, 1000):
                pairs = []
                for a in range(2, target):
                    if op == "*" and target % a:
                        continue
                    b = target // a if op == "*" else target - a
                    if a != b and b > 1 and a % 10 and b % 10:
                        pairs.append((a, b))
                assert pairs
                for _ in range(64):
                    for trial in range(100000):
                        a, b = rng.choice(pairs)
                        c = rng.randint(13, 99) if not size else rng.randint(101, 999)
                        if (
                            c % 10 == 0
                            or c in (a, b)
                            or (b * c if op == "*" else b + c) % 10 == 0
                        ):
                            continue
                        triple = (a, b, c)
                        if normalize(triple) in taken:
                            continue
                        taken.add(normalize(triple))
                        break
                    else:
                        raise AssertionError("exhausted triple pool")
                    rows.append((key, idx, triple, op, ""))
                    idx += 1
    assert len(rows) == 512
    rows += public
    rows += [("implicit", i, t, "mixed", "") for i, t in enumerate(dev)]
    assert len(rows) == len(set(r[:2] for r in rows))
    for panel, i, (a, b, c), op, q in rows:
        mixed = panel == "implicit"
        if mixed:
            views, st, ed, j = d.expressions((a, b, c), panel)
            assert j == 1 and ed == (b * c, a + b * c)
            paths = (ed, st)
            valid_d = (1, 0)
            controls = (f"{b} * {c}", f"{c} * {b}")
        else:
            f = mul if op == "*" else add
            views = (f"{a} {op} {b} {op} {c}", f"{c} {op} {b} {op} {a}")
            total = f(f(a, b), c)
            paths = ((f(a, b), total), (f(b, c), total))
            assert f(a, f(b, c)) == total and paths[0][0] != paths[1][0]
            if panel in SYNTH:
                assert paths[0][0] in (100, 1000) and paths[1][0] % 10 > 0
            controls = (f"{paths[0][0]} {op} {c}", f"{a} {op} {paths[1][0]}")
            valid_d = (0, 1)
        for u, s in enumerate(views):
            args, marks, side = d.parse(s)
            assert (
                args == ((a, b, c) if u == 0 else (c, b, a))
                and marks[side][-1] == paths[0][-1]
            )
            assert marks[valid_d[u]] == paths[0] and marks[1 - valid_d[u]] == paths[1]
        unique = duplicate[(op, min((a, b, c), (c, b, a)))] <= 1
        yield dict(
            panel=panel,
            i=i,
            display=views,
            paths=paths,
            q=q,
            aux=controls,
            order=valid_d,
            large=(c > 100),
            unique=unique,
            carry=carry(b, c, op) if not mixed else False,
            product=op == "*",
            residual=a,
        )


def prompts(row):
    name = row["panel"]
    for j, f in enumerate(row["display"]):
        for mode in ("work", "direct"):
            yield f"{j}.{mode}", d.prompt(f, mode), None
        if name in SYNTH:
            for p in (0, 1):
                yield (
                    f"{j}.supply{p}",
                    d.prompt(f, "work"),
                    str(row["paths"][p][0]) + "\n",
                )
        if name == "implicit":
            yield f"{j}.supply0", d.prompt(f, "work"), str(row["paths"][0][0]) + "\n"
    if name in SYNTH or name == "implicit":
        for k, aux in enumerate(row["aux"]):
            yield f"only{k}", d.prompt(aux, "work"), None
    if row["q"]:
        assert name in ("svamp", "asdiv")
        for mode in ("work", "direct"):
            yield "bare." + mode, d.prompt(row["q"], mode), None


def encode(tok, m, rows):
    data = []
    for row in rows:
        for tag, question, prefix in prompts(row):
            key = f"{row['panel']}.{row['i']}.{tag}"
            x = v.encode(tok, m, question)
            if prefix is not None:
                label = v.labels(tok, prefix, False)
                assert (
                    v.labels(tok, prefix + str(row["paths"][0][1]))[: len(label)]
                    == label
                )
                x += label
            data.append([key, x])
    assert len(data) == len({z[0] for z in data})
    assert max(len(z[1]) for z in data) <= 2048
    return data


def enroll(check):
    items = list(inventory())
    summary = {}
    for k in PANELS:
        group = [t for t in items if t["panel"] == k]
        assert group
        summary[k] = dict(
            n=len(group),
            triples=hx(group),
            product=sum(v["product"] for v in group),
            unique=sum(v["unique"] for v in group),
            carry=sum(v["carry"] for v in group),
        )
    print(summary, flush=True)
    by = {}
    for m, tok in d.p.tokenizers(READERS).items():
        seq = encode(tok, m, items)
        path = table(m)
        if not check and not path.exists():
            pack.write(path, seq)
        assert list(pack.decode(path)) == seq
        by[m] = dict(
            source=sources(m), input=hx(seq), archive=sha256_file(path), n=len(seq)
        )
    card = dict(panels=summary, writer=by, cohort=hx(items))
    if not BANK.exists() and not check:
        save_json(BANK, card)
    assert load_json(BANK) == card
    print("verified", hx(card))


if __name__ == "__main__":
    flags = ArgumentParser()
    flags.add_argument("--check", action="store_true")
    enroll(flags.parse_args().check)
