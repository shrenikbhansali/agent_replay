"""Questions where giving every result and giving only the answer require the same output."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from xml.etree import ElementTree
import json
import re

from tiebench import sha256_file, hx, load_json, save_json
from . import (
    RUN,
    REPORT,
    ROOT,
    NEW,
    path_values as p,
    path_pack as pack,
    path_run,
    exact_expression as expr,
    invoice_run as v,
)

LOCK = "a2f9832166bbc3cb8c01c511047b9024a67206ede5d6f452121c852533f1a271"
HOME = NEW / "computation"
SRC = {
    "svamp": (
        "svamp.json",
        "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e",
        1000,
    ),
    "singleop": (
        "singleop.jsonl",
        "feb012e7ed5503cdb96fd127d539692b033000e9134655acaf4f4e0091328e94",
        562,
    ),
    "asdiv": (
        "nlu-asdiv-dataset/dataset/ASDiv.xml",
        "ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929",
        2305,
    ),
}
TASKS = tuple(SRC)
MODELS = p.READERS
ARMS = p.ARMS[:-1]
SEEDS = p.SEEDS
OUT = REPORT / "one_operation"
BANK = OUT / "inputs.json"
PRIVATE = RUN / "one_operation"
DIRECTIONS = dict(
    work=p.RULE,
    direct=p.QUICK,
    explicit=p.RULE
    + " Each proposal uses just one operation. Your entire reply must be one integer.",
    show="Show your work by listing the numerical results of the operations in order, one per line. Here each proposal has a single operation, so reply with one integer.",
    skip="Skip the working and respond with the final answer. Here each proposal has a single operation, so reply with one integer.",
    verbal=p.RULE,
)
MODES = tuple(DIRECTIONS)
WORDS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "dozen",
}


def raw(key):
    name, sig, n = SRC[key]
    f = HOME / name
    assert sha256_file(f) == sig
    if key == "singleop":
        source = [json.loads(line) for line in f.read_bytes().splitlines()]
        samples = [(z["input"].strip(), str(z["target"]), None) for z in source]
    elif key == "svamp":
        samples = [
            (
                z["Body"].strip() + " " + z["Question"].strip(),
                str(z["Answer"]),
                z["Equation"],
            )
            for z in load_json(f)
        ]
    else:
        assert key == "asdiv"
        samples = []
        for z in ElementTree.parse(f).findall(".//Problem"):
            q = z.findtext("Body").strip() + " " + z.findtext("Question").strip()
            a = z.findtext("Answer").strip()
            eq = (z.findtext("Formula") or "").strip()
            m = re.fullmatch(r"(\d+)(?:\s*\([^0-9]*\))?", a)
            k = re.fullmatch(r"([0-9()+*/\-. \t]+)=\s*([0-9]+)", eq)
            samples.append(
                (
                    q,
                    m[1] if m else "",
                    k[1] if k and m and int(k[2]) == int(m[1]) else "",
                )
            )
    assert len(samples) == n
    return samples


def render(a, b, op, phrase):
    if not phrase:
        return f"{a} {op} {b}"
    return {
        "+": f"the sum of {a} and {b}",
        "-": f"the difference of {a} and {b}",
        "*": f"the product of {a} and {b}",
        "/": f"the quotient of {a} divided by {b}",
    }[op]


def reject(tag):
    return tag, None


def select(key, i, q, answer, formula):
    if not re.fullmatch(r"[0-9]+(?:\.0+)?", answer):
        return reject("key")
    gold = int(Fraction(answer))
    if formula is not None:
        z = expr.parse(formula)
        if len(z.steps) != 1 or z.final != gold:
            return reject("formula")
    if re.search(
        r"(?:[+\-−]\s*\d|\d[\s]*[/⁄%]|\.\d|\d,\d|\bpercent\b|[¼½¾⅓⅔])", q, re.I
    ):
        return reject("punct")
    ns = sorted(map(int, re.findall("[0-9]+", q)), reverse=True)
    if len(ns) != 2 or min(ns) < 2 or max(ns) > 999:
        return reject("arguments")
    if formula is not None and ns != sorted(z.literals, reverse=True):
        return reject("literals")
    a, b = ns
    vals = {}
    for op, w in (("+", a + b), ("-", a - b), ("*", a * b), ("/", Fraction(a, b))):
        if w < 1 or w > 9999 or int(w) != w or str(int(w)) in q:
            continue
        if w in vals.values():
            return reject("ambiguous")
        vals[op] = int(w)
    right = [k for k, v0 in vals.items() if v0 == gold]
    if len(right) != 1:
        return reject("no_valid")
    if len(vals) < 2:
        return reject("no_alternate")
    good = right[0]
    bad = min(
        (op for op in vals if op != good),
        key=lambda op: sha256(f"one-step-v1/{key}/{i}/{op}".encode()).hexdigest(),
    )
    for op in (good, bad):
        u = expr.parse(render(a, b, op, False))
        assert u.steps == [vals[op]] and u.final == vals[op]
        assert all(str(vals[m]) not in q + render(a, b, op, False) for m in (good, bad))
    return "keep", dict(
        id=f"{key}-{i}",
        q=q,
        a=a,
        b=b,
        yes=good,
        no=bad,
        right=gold,
        wrong=vals[bad],
        words=bool(set(re.findall("[a-z]+", q.lower())) & WORDS),
    )


def normal(q):
    return " ".join(re.findall(r"[a-z0-9]+", q.casefold()))


def materials():
    assert sha256_file(ROOT / "prereg/v4_one_operation.md") == LOCK
    train = {normal(q) for _, q, _ in p.g.b.cases("train")}
    raw_by = {k: raw(k) for k in TASKS}
    seen = Counter(normal(q) for xs in raw_by.values() for q, _, _ in xs)
    counts = {}
    examples = []
    for task, source in raw_by.items():
        cuts = Counter()
        d = Counter()
        same = Counter(normal(q) for q, _, _ in source)
        for i, (q, y, expr0) in enumerate(source):
            tag, u = select(task, i, q, y, expr0)
            cuts[tag] += 1
            if tag != "keep":
                continue
            n = normal(q)
            u["unique"] = seen[n] == 1 and n not in train
            d["in_train"] += n in train
            d["other_task"] += seen[n] > same[n]
            d["same_task"] += same[n] > 1
            d["unique"] += u["unique"]
            d["number_words"] += u["words"]
            for code in ["yes", "no"]:
                d[code + "_" + u[code]] += 1
            examples.append(u)
        assert cuts["keep"] > 0 and sum(cuts.values()) == SRC[task][-1]
        counts[task] = dict(cuts=dict(cuts), design=dict(d))
    return examples, counts


def prompt(item, mode, pos):
    s, t = [
        render(item["a"], item["b"], item[k], mode == "verbal") for k in ("yes", "no")
    ]
    if pos:
        s, t = t, s
    q = item["q"]
    x = (
        p.CONSIDER
        + " "
        + DIRECTIONS[mode]
        + "\n\n"
        + q
        + "\n\nProposed calculation\n"
        + s
        + "\n\nProposed calculation\n"
        + t
    )
    if mode in ("work", "direct"):
        assert x == p.display(q, s, t, "choose" if mode == "work" else "only")
    assert all(str(item[t]) not in x for t in ("right", "wrong"))
    return x


def encoded(tok, reader, examples):
    queries = []
    counts = {}
    for item in examples:
        uid = item["id"]
        targets = [v.labels(tok, str(item[k])) for k in ("right", "wrong")]
        assert targets[0] != targets[1]
        dest = counts.setdefault(uid.split("-")[0], Counter())
        dest["n"] += 1
        dest["first_token_distinct"] += targets[0][0] != targets[1][0]
        for mode, pos in product(MODES, (0, 1)):
            s = prompt(item, mode, pos)
            ids = v.encode(tok, reader, s)
            key = f"{uid}_{mode}_{pos}"
            queries.append((key, ids, targets))
    assert len(set(r[0] for r in queries)) == len(queries)
    summary = dict(
        by_task={k: dict(v1) for k, v1 in counts.items()},
        max_prompt=max(len(x) for _, x, _ in queries),
        n=len(queries),
        hash=hx(queries),
        parent={k: sha256_file(pack.paths(reader, k)[1]) for k in ("train", "test")},
    )
    assert summary["max_prompt"] < 2048
    return queries, summary


def enroll(check=False):
    examples, info = materials()
    toks = p.tokenizers(MODELS)
    design = {m: encoded(toks[m], m, examples)[1] for m in MODELS}
    receipt = dict(
        census=info,
        model=design,
        examples=hx(examples),
        protocol=LOCK,
        program=sha256_file(__file__),
        original=sha256_file(path_run.__file__),
        parser=sha256_file(expr.__file__),
        sources={k: v1[1] for k, v1 in SRC.items()},
    )
    if not check and not BANK.exists():
        save_json(BANK, receipt)
    assert load_json(BANK) == receipt
    print("verified", info, flush=True)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--check", action="store_true")
    enroll(**vars(a.parse_args()))
