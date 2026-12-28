"""Two independent facts and a question. No totals or proposals in an input."""

from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
from random import Random
import re

from tiebench import load_json, sha256_file, hx
from . import ROOT, RUN, REPORT, once, path_values as p

PLAN = ROOT / "prereg/v4_relevant_facts.md"
LOCK = "a6c62e6f5cbcf91fadab1889c1ad8b433995c5e6569275990a397cc4f50482bc"
LOCAL = RUN / "relevance"
OUT = REPORT / "relevance"
IC = once.HOME / "relevance"
PINS = {
    "2step": "0a8c2ae7991feeefb4bc723a4dbd573f1096fcd71670652793bc3a1b3e13408c",
    "mstep": "152897a5df9ff1aa845a79c47086c88c96d21ff89c4a414f46a783b4a24ca0cf",
}
WRITERS = p.READERS
DOSES = (0, 32, 256)
SEEDS = (181001, 181002, 181003)
ARMS = p.ARMS
SYNTH = ("facts", "changed")
PAIRS = SYNTH + once.TASKS
PANELS = PAIRS + tuple(PINS)
NAMES = "Nina Omar Leon Tia Joe Luna Owen Juliet Raj Ada Kai Elisa Bob Alba Inez Max Hazel Henry Jamal Faye Li Dev Jade Ruth Carl Ben Theo Nia Luke June Willa Arlo Maria Emily Alice Cleo Holly Kira Andre Maya Noel Ivan Noor Elena".split()
GOODS = "pencils apples markers stamps tickets buttons stickers cards cookies oranges muffins marbles badges books".split()
OTHER = "limes pears coins postcards beads erasers tomatoes watermelons lemons candles".split()
PROMPT = "Solve the word problem. Use only the facts needed for the question. "
INSTR = (
    "Give one result per calculation, one number per line. End with the final answer. Use exact numbers and no other text.",
    "Give only the final answer as an exact number. No other text.",
)
STOP = set(
    "the into but what that which when where why have does there will they them this their his her has did each from both left how much more are many been for then than give gave back number group groups end total all were want only every take any enough bought still made make some get and was who now altogether before after then with sells sell sold got except spends spend receives gets ate has had out its doing use put you your yours there last next first many made did can other together".split()
)


def prompt(q, mode):
    return PROMPT + INSTR[mode] + "\n\n" + q


def names(text):
    return set(re.findall(r"[a-zA-Z]{3,}", text.lower())) - STOP


def split(r):
    q = r["q"]
    parts = re.match(r"^(.+[.?!])\s+([^.!?]+[?])\s*$", q)
    if not parts or re.search(r"\d", parts[2]) or "?" in parts[1]:
        return None
    b, h = parts[1], parts[2]
    if re.search(
        r"\b(he|him|his|her|hers|she|they|them|these|their|it|those|this|its)\b",
        h,
        re.I,
    ):
        return None
    if not (names(b) & names(h)):
        return None
    assert b + " " + h == re.sub(r"\s+(?=" + re.escape(h) + r"$)", " ", q)
    return dict(
        body=b, ask=h, answer=r["right"], original=q, source=r["id"], op=r["yes"]
    )


@lru_cache(maxsize=1)
def academic():
    rows, summary = once.materials()
    result = {}
    for k, t in enumerate(once.TASKS):
        xs = [
            split(r)
            for r in rows
            if r["id"].startswith(t + "-") and r["unique"] and not r["words"]
        ]
        kept = [x for x in xs if x]
        Random(181099 + k).shuffle(kept)
        init = len(kept)
        pairs = []
        while kept:
            a = kept.pop()
            for i, b in enumerate(kept):
                if a["answer"] == b["answer"]:
                    continue
                if names(a["original"]) & names(b["original"]):
                    continue
                if any(
                    str(x["answer"]) in y["original"] for x in (a, b) for y in (a, b)
                ):
                    continue
                kept.pop(i)
                pairs.append(
                    dict(
                        body=[a["body"], b["body"]],
                        ask=[a["ask"], b["ask"]],
                        answer=[a["answer"], b["answer"]],
                        original=[a["original"], b["original"]],
                        source=[a["source"], b["source"]],
                        op=[a["op"], b["op"]],
                    )
                )
                break
        assert (
            len(pairs) >= 16
            and len(set(x for r in pairs for x in r["source"])) == len(pairs) * 2
        )
        result[t] = (
            pairs,
            dict(
                candidates=len(xs),
                anchors=init,
                matched=2 * len(pairs),
                meta=hx(summary[t]),
            ),
        )
    return result


def natural(t):
    path = IC / f"GSM-IC_{t}.json"
    assert sha256_file(path) == PINS[t]
    raw = load_json(path)
    by = defaultdict(dict)
    for row in raw:
        q = row["new_question"]
        phrase = row["sentence_template"].format(**row)
        if q.count(phrase) != 1:
            continue
        a, b = map(str.strip, q.split(phrase))
        if not a or not b:
            continue
        n = row["answer"]
        assert re.fullmatch(r"-?\d+(,\d{3})*(\.\d+)?", n)
        key = str(Fraction(n.replace(",", "")))
        by[row["original_question"]][q] = dict(
            displays=[q, phrase + " " + a + " " + b, a + " " + b], answer=key
        )
    seq = []
    for question, variants in sorted(by.items()):
        assert (
            len(variants) >= 12 and len({r["answer"] for r in variants.values()}) == 1
        )
        seq.append([variants[k] for k in sorted(variants, key=hx)[:12]])
    assert len(seq) == (60 if t == "2step" else 40)
    return seq


def synthetic(rng, which, used, shift):
    while True:
        bounds = (2, 18) if which == "*" else (4, 78)
        terms = rng.sample(range(bounds[0], bounds[1] + 1), 4)
        token = tuple(sorted(terms))
        if token in used:
            continue
        ans = [a * b if which == "*" else a + b for a, b in (terms[:2], terms[2:])]
        numbers = ans + [sum(ans)]
        if (
            len(set(numbers)) != 3
            or str(ans[0]).startswith(str(ans[1]))
            or str(ans[1]).startswith(str(ans[0]))
        ):
            continue
        if any(str(n) in str(t) for n in numbers for t in terms):
            continue
        used.add(token)
        break
    names0 = rng.sample(NAMES, 2)
    first = rng.choice(GOODS)
    second = rng.choice(OTHER)

    def words(changed):
        unit = second if changed else first
        body = []
        lookup = []
        ask = []
        for j, name in enumerate(names0):
            a, b = terms[2 * j : 2 * j + 2]
            if which == "*":
                if changed:
                    txt = f"{name} filled {a} baskets with {b} {unit} per basket."
                    lookup.append(f"How many baskets did {name} fill?")
                else:
                    txt = f"{name} bought {a} boxes of {b} {unit} each."
                    lookup.append(f"How many boxes did {name} buy?")
            else:
                if changed:
                    txt = f"{name} collected {a} {unit} on Monday and {b} more on Tuesday."
                    lookup.append(f"How many {unit} did {name} collect on Monday?")
                else:
                    txt = f"{name} bought {a} {unit} before lunch and {b} more after lunch."
                    lookup.append(f"How many {unit} did {name} buy before lunch?")
            body.append(txt)
            if changed:
                ask.append(
                    f"How many {unit} did {name} {'pack into baskets' if which=='*' else 'collect'} in all?"
                )
            else:
                ask.append(f"How many {unit} did {name} buy in total?")
        if changed:
            joint = f"How many {unit} did {names0[0]} and {names0[1]} {'pack into baskets' if which=='*' else 'collect'} altogether?"
        else:
            joint = f"How many {unit} did {names0[0]} and {names0[1]} buy altogether?"
        assert not any(
            str(v) in text for v in numbers for text in body + ask + lookup + [joint]
        )
        return dict(
            body=body,
            lookup=lookup,
            read=terms[::2],
            ask=ask,
            answer=ans,
            op=which,
            joint=joint,
            terms=terms,
            original=[b + " " + a for b, a in zip(body, ask)],
        )

    return (words(0), words(1)) if shift else words(0)


@lru_cache(maxsize=1)
def generate():
    rng = Random(181122)
    taken = set()
    z = [synthetic(rng, "*+"[j % 2], taken, j >= 1024) for j in range(1536)]
    assert len(taken) == len(z)
    return z[:1024], z[1024:]


def paragraph(r, query, order):
    return r["body"][order] + "\n\n" + r["body"][1 - order] + "\n\n" + query


def schedule(dose):
    train, _ = generate()
    assert dose in DOSES
    for i, r in enumerate(train):
        a, b = r["answer"]
        if i < 768:
            correct = ((a, b, a + b), (b, a, a + b))
            displays = [paragraph(r, r["joint"], j) for j in (0, 1)]
        else:
            who = (i // 2) % 2
            assert who in (0, 1)
            correct = [(r["answer"][who],)] * 2
            displays = (
                [paragraph(r, r["ask"][who], j) for j in (0, 1)]
                if i < 768 + dose
                else [r["original"][who]] * 2
            )
        yield displays, correct


@lru_cache(maxsize=1)
def cases():
    assert sha256_file(PLAN) == LOCK
    _, test = generate()
    groups = {t: [r[k] for r in test] for k, t in enumerate(SYNTH)}
    groups.update({t: pair for t, (pair, _) in academic().items()})
    groups.update({t: natural(t) for t in PINS})
    assert tuple(groups) == PANELS
    return groups


def prompts(t, item):
    if t in PAIRS:
        for k in (0, 1):
            for j in (0, 1):
                yield f"ask{k}{j}", paragraph(item, item["ask"][k], k ^ j)
                if t in SYNTH:
                    yield f"read{k}{j}", paragraph(item, item["lookup"][k], k ^ j)
            yield f"only{k}", item["original"][k]
        if t in SYNTH:
            for j in (0, 1):
                yield f"joint{j}", paragraph(item, item["joint"], j)
    else:
        assert t in PINS
        for k, v in enumerate(item):
            for j, q in enumerate(v["displays"]):
                yield f"ic{k}_{j}", q


def questions():
    for t, group in cases().items():
        for i, item in enumerate(group):
            for key, q in prompts(t, item):
                for mode in (0, 1):
                    yield f"{t}:{i}:{key}:{mode}", prompt(q, mode)
