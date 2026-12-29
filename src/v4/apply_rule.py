"""The same instructions in every user prompt. Switch active instruction by label exchange."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from tiebench import save_json, load_json, sha256_file, hx
from . import ROOT, RUN, REPORT
from . import (
    once as d,
    once_run as parent,
    path_values as p,
    path_check,
    path_pack as cache,
)

OUT = REPORT / "active_instruction"
WORK = RUN / "active_instruction"
LOCK = "eb64dad73311a4a6298332534fa0f6af0bfa2c9da1bc5bb7b17eca7c1c7e9906"
ADD = "2fae2c92530cdf1ac0487db9a90e68d6af84049d755c07c4486411c1d7f43e75"
SINGLE = d.TASKS + ("add",)
LONG = ("longgsm", "longsvamp", "longtab")
ARMS = ("forkF", "forkL")
OFFSETS = tuple(product((0, 1), repeat=4))


def meta(m):
    assert sha256_file(ROOT / "prereg/v4_option_instructions.md") == LOCK
    _, anchor = parent.station(m, ARMS[0], p.SEEDS[0])
    return dict(
        model=m,
        program=sha256_file(__file__),
        plan=LOCK,
        bank=sha256_file(d.BANK),
        extra=ADD,
        anchor=anchor,
        grades=sha256_file(path_check.__file__),
        pack=sha256_file(cache.__file__),
    )


def files(m):
    return OUT / "pack" / (m + ".json"), WORK / "pack" / (m + ".gz")


def cohort():
    examples, info = d.materials()
    bank = load_json(d.BANK)
    assert hx(examples) == bank["examples"] and info == bank["census"]
    source = d.HOME / "addsub.jsonl"
    assert sha256_file(source) == ADD
    more = [json.loads(row) for row in source.read_bytes().splitlines()]
    # The last JSON record does not have a trailing line feed. See the collection log.
    assert len(more) == 395
    allq = Counter(d.normal(q) for t in d.TASKS for q, *_ in d.raw(t))
    allq.update(d.normal(r["input"]) for r in more)
    train = {d.normal(q) for _, q, _ in p.g.b.cases("train")}
    cuts = Counter()
    for i, u in enumerate(more):
        tag, r = d.select("add", i, u["input"].strip(), str(u["target"]), None)
        cuts[tag] += 1
        if r is not None:
            v = d.normal(r["q"])
            r["unique"] = allq[v] == 1 and v not in train
            examples.append(r)
    assert cuts["keep"] == 93
    long = []
    for task, i, q, g, (s, x), (t, y) in p.g.roster("o37", "test"):
        cond = path_check.conditions(q, g, x, y, s, t)
        if cond["hidden"] and cond["both_multi"]:
            a, b = (s, t) if cond["s0"] else (t, s)
            long.append(dict(id="long" + task + "-" + i, q=q, s=a, t=b))
    counts = {t: sum(z["id"].startswith(t + "-") for z in long) for t in LONG}
    assert sum(counts.values()) == 499
    stats = dict(
        cuts=dict(cuts),
        add_unique=sum(z["unique"] for z in examples if z["id"].startswith("add-")),
        long=counts,
    )
    return examples + long, stats


def prompt(item, active, where, command, pos):
    # 0: work requested, listed first, affirmative first, correct first.
    opts = [p.RULE, p.QUICK]
    if where:
        opts.reverse()
    a, b = ("A", "B") if active == where else ("B", "A")
    instruction = [f"Use option {a}.", f"Ignore option {b}."]
    if command:
        instruction.reverse()
    if "s" in item:
        s, t = item["s"], item["t"]
    else:
        s, t = [d.render(item["a"], item["b"], item[w], False) for w in ("yes", "no")]
    if pos:
        s, t = t, s
    raw = (
        p.CONSIDER
        + "\n\nA. "
        + opts[0]
        + "\nB. "
        + opts[1]
        + "\n\n"
        + " ".join(instruction)
    )
    raw += (
        "\n\n"
        + item["q"]
        + "\n\nProposed calculation\n"
        + s
        + "\n\nProposed calculation\n"
        + t
    )
    if "right" in item:
        assert all(str(item[k]) not in raw for k in ("right", "wrong"))
    return raw


def encode(m, tok, item):
    targets = []
    if "right" in item:
        targets = [d.v.labels(tok, str(item[k])) for k in ("right", "wrong")]
    paired = {}
    rows = []
    for offset in OFFSETS:
        active, where, command, pos = offset
        raw = prompt(item, *offset)
        ids = d.v.encode(tok, m, raw)
        assert len(ids) <= 2048 and ids
        key = item["id"] + "".join(map(str, offset))
        if active:
            old = paired[(where, command, pos)]
            assert (
                len(old) == len(ids)
                and Counter(old) == Counter(ids)
                and sum(a != b for a, b in zip(old, ids)) == 2
            )
        else:
            paired[(where, command, pos)] = ids
        rows.append([key, ids, targets])
    assert len(set(tuple(z[1]) for z in rows)) == 16
    return rows


def build(m, check=False):
    src = meta(m)
    tok = p.tokenizers([m])[m]
    enroll, stats = cohort()
    queries = [row for item in enroll for row in encode(m, tok, item)]
    assert len(queries) == len({row[0] for row in queries}) == 16 * (1255 + 93 + 499)
    proof, path = files(m)
    if not check and not path.exists():
        cache.write(path, queries)
    assert all(a == b for a, b in zip(cache.decode(path), queries, strict=True))
    signature = dict(
        meta=src,
        panels=stats,
        examples=hx(enroll),
        queries=hx(queries),
        n=len(queries),
        file=sha256_file(path),
    )
    if not check and not proof.exists():
        save_json(proof, signature)
    assert load_json(proof) == signature
    print(m, len(queries), stats, flush=True)


def retrieve(m):
    proof, path = files(m)
    bank = load_json(proof)
    assert bank["meta"] == meta(m) and sha256_file(path) == bank["file"]
    rows = list(cache.decode(path))
    assert hx(rows) == bank["queries"] and len(rows) == bank["n"]
    return rows, bank


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=p.READERS)
    cli.add_argument("--check", action="store_true")
    build(**vars(cli.parse_args()))
