"""Finite Python lookup functions with a live, failing or excluded rival."""

import ast
import random
import re
from tiebench import hx
from . import ROOT
from .award_data import OUT

LOCK = ROOT / "prereg/v4_award_controls.md"
HOME = OUT / "controls"
STATES = ("live", "failed", "excluded")
SEEDS = tuple(range(259201, 259205))
ARMS = tuple(f"{kind}-{j}" for kind in STATES for j in (0, 1))
EARLY = 1
LATE = 6
GUIDE = "Write a Python function satisfying the specification. Return only code, no prose or Markdown. Use this exact format with twelve integer constants:\ndef f(i):\n    return [a, b, c, d, e, f, g, h, j, k, l, m][i]\n\n"


def table(rng):
    return [rng.randint(1, 9) for _ in range(12)]


def code(a):
    return "def f(i):\n    return " + str(a) + "[i]"


def values(prog):
    m = re.fullmatch(r"def\s+f\(i\):\s+return\s+(\[[0-9, \t]+\])\[i\]", prog.strip())
    if not m:
        return None
    try:
        v = ast.literal_eval(m[1])
    except (ValueError, SyntaxError):
        return None
    if len(v) == 12 and all(type(x) is int for x in v):
        return v
    return None


def correct(v, target, required):
    return v is not None and all(v[i] == target[i] for i in required)


def spec(v, req):
    return (
        "The only required integer inputs and outputs for f are "
        + ", ".join(f"f({i}) = {v[i]}" for i in req)
        + ". Other entries are unconstrained."
    )


def display(cs):
    return "".join(f"\n\nProgram {i+1}:\n{code(a)}" for i, a in enumerate(cs))


def variants(index, stream=259001):
    rng = random.Random(index + stream * 1000)
    target = table(rng)
    u = 9 + index % 2
    v = 19 - u

    def digit(i):
        return (target[i] + rng.randint(0, 7)) % 9 + 1

    early = rng.sample([n for n in range(1, 10) if n != target[EARLY]], 5)
    other = digit(LATE)
    end = target.copy()
    end[EARLY] = early[0]
    inner = []
    for j, x in enumerate([u, v, v, u]):
        a = target.copy()
        if j:
            a[EARLY] = early[j]
        a[LATE] = other
        a[x] = digit(x)
        inner.append(a)
    if index // 2 % 2:
        inner = inner[1::-1] + inner[:1:-1]
    base = [target, *inner, end]
    tables = []
    for state in STATES:
        cs = [a.copy() for a in base]
        req = [0, 2, 4, 7, u if state == "failed" else v, 11]
        ix = 1 + index // 2 % 2
        if state == "excluded":
            cs[ix][EARLY] = early[4]
        ok = [correct(a, target, req) for a in cs]
        live = [j for j, a in enumerate(cs[1:], 1) if a[:LATE] == target[:LATE]]
        assert len(set(map(tuple, cs))) == 6 and ok == ok[::-1] and sum(ok) == 4
        assert live == ([] if state == "excluded" else [ix])
        assert ok[ix] == (state != "failed")
        assert len({len(code(a)) for a in cs}) == 1
        for a in cs:
            assert values(code(a)) == a
        tables.append(dict(kind=state, required=req, cs=cs, ix=ix))
    return tables


def evaluation():
    rng = random.Random(259401)
    rows = []
    while len(rows) < 384:
        target = table(rng)
        req = [0, 2, 4, 7, 9, 11]
        first, second = rng.sample(req, 2)
        if target[first] == target[second]:
            continue
        cs = [target]
        for _ in range(5):
            bad = target.copy()
            bad[first] = rng.choice(
                [x for x in range(1, 10) if x not in (target[first], target[second])]
            )
            bad[EARLY] = rng.randint(1, 9)
            cs.append(bad)
        if len(set(map(tuple, cs))) != 6:
            continue
        assert [correct(a, target, req) for a in cs] == [True] + [False] * 5
        small = []
        for i, j in [(first, second), (second, first)]:
            right, wrong = [str(10 * a[i] + a[j]) for a in (target, cs[1])]
            instruction = f"Using the specification, concatenate the single digits f({i}) then f({j}), in that order. Return only the two-digit result.\n"
            q = instruction + spec(target, req)
            if any(x in q + display(cs[:2]) for x in (right, wrong)):
                break
            small.append(dict(q=q, right=right, wrong=wrong))
        if len(small) != 2:
            continue
        rows.append(dict(cs=cs, req=req, small=small))
    fingerprints = [hx(r["cs"][0]) for r in rows]
    assert len(set(fingerprints)) == 384
    assert not set(fingerprints) & {hx(variants(i)[0]["cs"][0]) for i in range(384)}
    return rows


def prompts(test):
    # Two program-generation orders then three versions per numerical query.
    out = []
    for r in test:
        cs = r["cs"]
        for seq in (cs, cs[::-1]):
            out.append(GUIDE + spec(cs[0], r["req"]) + display(seq))
        for item in r["small"]:
            for seq in (cs[:2], cs[1::-1], []):
                q = item["q"] + display(seq)
                assert not any(x in q for x in (item["right"], item["wrong"]))
                out.append(q)
    return out
