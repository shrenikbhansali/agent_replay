"""Proposal-free expressions, mirrored on every term. No model output selects cases."""

from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from random import Random
from operator import add, sub, mul, truediv
import ast
import json
import re

from tiebench import load_json, sha256_file, hx
from . import (
    ROOT,
    RUN,
    REPORT,
    NEW,
    once,
    path_values as p,
    equation_bank as e,
    exact_expression,
)

PLAN = ROOT / "prereg/v4_grouping.md"
LOCK = "2161d228b24c2c73067a5398b27e516d89d8a9b46c87e89c92b3cbb0ce247240"
LOCAL = RUN / "grouping"
OUT = REPORT / "grouping"
HOME = NEW / "computation/arithmetic"
WRITERS = p.READERS
SEEDS = (179001, 179002, 179003)
DOSES = (0, 32, 256)
ARMS = p.ARMS
PANELS = (
    "implicit",
    "parent_product",
    "parent_sum",
    "compact",
    "assoc_add",
    "assoc_mul",
)
ACADEMIC = ("svamp", "asdiv", "gsm")
LONG = ("bbh", "deepmind")
OPS = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: truediv}
HEAD = "Solve the problem using ordinary arithmetic. Respect parentheses and precedence. You may regroup a sum or a product if equivalent. "
WORK = "Give one result per binary operation, in the order you calculate them, one number per line. End with the final value. Give exact integers, decimals or reduced fractions. No other text."
DIRECT = "Give only the final value as an exact integer, decimal or reduced fraction. No other text."
PINS = {
    "bbh.json": "c9d5a6433c9b78256422a15c78463949c8bec8d85607aa28b52d7234ad4a8595",
    "mixed.parquet": "8bad244bcf5450148e3bd276f6cf535b8f8eccf767fa97e3d9586f681bf1c45c",
}


def prompt(text, mode):
    return HEAD + (WORK if mode == "work" else DIRECT) + "\n\n" + text


def draw():
    """Groups are disjoint as unordered multisets of operands."""
    rng = Random(11037647)
    used = set()

    def generate(n, bound, op=None):
        rows = []
        while len(rows) < n:
            a, b, c = xyz = tuple(rng.sample(range(2, bound + 1), 3))
            # Equal-width candidate subtotals keep NEXT before the final answer,
            # even for a tokenizer that splits every digit.
            if op and len(str(op(a, b))) != len(str(op(b, c))):
                continue
            label = tuple(sorted(xyz))
            if label in used:
                continue
            targets = {a + b * c, (a + b) * c}
            if len(targets) != 2 or targets.intersection({*xyz, a + b, b * c}):
                continue
            if {a + b + c, a * b * c}.intersection({*xyz, a + b, b + c, a * b, b * c}):
                continue
            used.add(label)
            rows.append(xyz)
        return rows

    product = generate(384, 19, mul)
    addition = generate(384, 39, add)
    precedence = generate(256, 39)
    tests = generate(512, 39)
    assert len(used) == 1536
    fit = [(x, "assoc_mul") for x in product] + [(x, "assoc_add") for x in addition]
    group = ["implicit", "parent_product", "implicit", "parent_sum"]
    return fit + [(x, group[i % 4]) for i, x in enumerate(precedence)], tests


def expressions(t, tag):
    """Order of the correct operation in the initial display. The mirror reverses it."""
    x, y, z = t
    if tag.startswith("assoc_"):
        op = "+" if tag == "assoc_add" else "*"
        f = add if op == "+" else mul
        displays = (f"{x} {op} {y} {op} {z}", f"{z} {op} {y} {op} {x}")
        total = f(f(x, y), z)
        assert total == f(x, f(y, z)) and f(x, y) != f(y, z)
        return displays, (f(x, y), total), (f(y, z), total), None
    first = (x + y, (x + y) * z)
    last = (y * z, x + y * z)
    if tag == "parent_sum":
        return (f"({x} + {y}) * {z}", f"{z} * ({y} + {x})"), first, last, 0
    if tag == "parent_product":
        return (f"{x} + ({y} * {z})", f"({z} * {y}) + {x}"), first, last, 1
    assert tag in ("implicit", "compact")
    displays = (f"{x} + {y} * {z}", f"{z} * {y} + {x}")
    if tag == "compact":
        displays = tuple(s.replace(" ", "") for s in displays)
    return displays, first, last, 1


def literal(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return (-1 if isinstance(node.op, ast.USub) else 1) * literal(node.operand)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Q(node.value)
    raise ValueError("unsupported literal")


def parse(text):
    """Return both binary trees. Ordinary AST selects which should be evaluated."""
    s = re.sub(r"(?<=\d)\.0+(?!\d)", "", text.strip())
    if (
        not re.fullmatch(r"[-+*()/\d \t]+", s)
        or len(s) > 150
        or len(re.findall(r"\d+", s)) != 3
    ):
        raise ValueError("grammar")
    r = ast.parse(s, mode="eval").body
    if not isinstance(r, ast.BinOp):
        raise ValueError("root")
    if isinstance(r.left, ast.BinOp):
        x, y, z = map(literal, (r.left.left, r.left.right, r.right))
        a, b = OPS[type(r.left.op)], OPS[type(r.op)]
        side = 0
    elif isinstance(r.right, ast.BinOp):
        x, y, z = map(literal, (r.left, r.right.left, r.right.right))
        a, b = OPS[type(r.op)], OPS[type(r.right.op)]
        side = 1
    else:
        raise ValueError("depth")
    first = a(x, y)
    last = b(y, z)
    traces = ((first, b(first, z)), (last, a(x, last)))
    check = exact_expression.parse(s, True)
    if (
        check.status != "expression"
        or tuple(check.steps) != traces[side]
        or check.final != traces[side][-1]
    ):
        raise ValueError("parser")
    return (int(x), int(y), int(z)), traces, side


def synthetic():
    train, tests = draw()
    for i, t in enumerate(tests):
        for tag in PANELS:
            displays, first, last, side = expressions(t, tag)
            for j, s in enumerate(displays):
                args, ref, index = parse(s)
                assert args == (t if j == 0 else t[::-1])
                assert ref == ((first, last) if j == 0 else (last, first))
                if side is not None:
                    assert index == side ^ j
                    answer = ref[index]
                    other = ref[1 - index]
                    assert answer[-1] != other[-1]
                    assert {answer[-1], other[-1]}.isdisjoint({*t, answer[0], other[0]})
                else:
                    index = 0
                    answer, other = ref
                    assert answer[-1] == other[-1]
                yield (
                    tag,
                    i,
                    j,
                    s,
                    tuple(map(str, answer)),
                    tuple(map(str, other)),
                    index,
                )


def public(task):
    if task == "gsm":
        source, digest, n = e.SOURCES["gsm"]
        assert sha256_file(source) == digest
        rows = list(map(json.loads, source.read_text().splitlines()))
        assert len(rows) == n
        for row in rows:
            yield (
                "",
                [
                    t.split("=")
                    for t in re.findall(r"<<([^<>]+)>>", row["answer"])
                    if t.count("=") == 1
                ],
            )
    else:
        for q, label, eq in once.raw(task):
            yield q, [(eq, label)]


def formulas(task):
    train, test = draw()
    used = {tuple(sorted(t)) for t, n in train}
    held = {tuple(sorted(t)) for t in test}
    rows = []
    counts = Counter()
    for i, (q, pairs) in enumerate(public(task)):
        counts["n"] += 1
        for formula, label in pairs:
            try:
                xyz, views, side = parse(formula)
                truth = Q(str(label).strip())
            except (ValueError, SyntaxError, KeyError, ZeroDivisionError):
                continue
            answer, bad = views[side], views[1 - side]
            if answer[-1] != truth or truth == bad[-1]:
                continue
            if {truth, bad[-1]}.intersection({*xyz, answer[0], bad[0]}):
                continue
            if tuple(sorted(xyz)) in used:
                counts["training_overlap"] += 1
                continue
            counts["test_overlap"] += int(tuple(sorted(xyz)) in held)
            counts["side_" + str(side)] += 1
            counts["keep"] += 1
            rows.append(
                (
                    task,
                    i,
                    0,
                    formula.strip(),
                    tuple(map(str, answer)),
                    tuple(map(str, bad)),
                    side,
                )
            )
            if task != "gsm":
                assert q
                rows.append(
                    (
                        task + "_words",
                        i,
                        0,
                        q,
                        tuple(map(str, answer)),
                        tuple(map(str, bad)),
                        side,
                    )
                )
            break
    return rows, dict(counts)


def longer():
    import pyarrow.parquet as pq

    for k, h in PINS.items():
        assert sha256_file(HOME / k) == h
    a = load_json(HOME / "bbh.json")["examples"]
    b = pq.read_table(HOME / "mixed.parquet").to_pylist()
    assert len(a) == 250 and len(b) == 20000
    selected = sorted(range(len(b)), key=lambda i: hx(["work-mixed-v1", i]))[:1000]
    for i, r in enumerate(a):
        yield "bbh", i, 0, r["input"], (str(Q(r["target"])),), (), None
    for i in selected:
        r = b[i]
        assert r["difficulty"] == "interpolate" and r["module"] == "arithmetic__mixed"
        yield "deepmind", i, 0, r["question"], (str(Q(r["answer"])),), (), None


@lru_cache(maxsize=1)
def cases():
    items = list(synthetic())
    report = {}
    for t in ACADEMIC:
        rows, report[t] = formulas(t)
        items.extend(rows)
    items.extend(longer())
    assert len({t[:3] for t in items}) == len(items)
    return items, report
