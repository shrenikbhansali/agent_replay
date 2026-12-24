"""Rank letters with the fixed 1225 solvers supplying unlabeled option text."""
import os
from pathlib import Path
import sys

import letters1225 as p
from letters1225 import ROOT, PREFIX, OPTIONS, c, digits as d
from decide1224 import e, l, a, sha, hx

PLAN = ROOT/"notes/1235_pre.md"
OUT = ROOT/"results/program/1235"
SUFFIX = "\n\nReturn the letter of the correct option."


def message(task, name, pair):
    """Preserve the original choice list, both field headers, order and instructions."""
    assert name in d.PLAIN and len(pair) == 2 and min(pair) >= 0
    base = p.message(task, "none", None)
    assert base[-1]["content"].endswith(SUFFIX)
    before = base[-1]["content"][:-len(SUFFIX)]
    order = tuple(pair) if name == "oq" else tuple(pair[::-1])
    expected = before+"".join(d.t.FIELD+OPTIONS[j] for j in order)+SUFFIX
    assert expected == p.message(task, name, pair)[-1]["content"]
    base[-1]["content"] = before+"".join(d.t.FIELD+task["options"][j] for j in order)+SUFFIX
    return base


def clean(task, pair):
    normalized = [c.normalize(x) for x in task["options"]]
    if len(set(normalized)) < len(normalized):
        return False
    words = [set(normalized[j].split()) for j in pair]
    codes = {OPTIONS[j].casefold() for j in pair}
    return all(words) and all(word.isdisjoint(codes) for word in words)


def render(tk, env, items, offers, names):
    ids = p.letter_token_ids(tk)
    assert names == d.PLAIN
    pairs = list(zip(*(offers[m] for m in d.MODELS), strict=True))
    assert len(pairs) == d.N[env] == len(items)
    assert all(min(pair) >= 0 and max(pair) < len(q["options"]) for pair, q in zip(pairs, items, strict=True))
    views, sizes = {}, [len(z["options"]) for z in items]
    for name in names:
        text = [l.chat(tk, message(q, name, pair))+PREFIX for q, pair in zip(items, pairs, strict=True)]
        seq = tk(text, add_special_tokens=False).input_ids
        assert len(seq) == len(items)
        for j in (0, len(seq)//2, len(seq)-1):
            for k in range(sizes[j]):
                assert tk.encode(text[j]+" "+OPTIONS[k], add_special_tokens=False) == seq[j]+[ids[k]]
        views[name] = seq
        del text
    valid = [max(map(len, r))+1 <= 4096 for r in zip(*views.values(), strict=True)]
    passed = [clean(q, pair) for q, pair in zip(items, pairs, strict=True)]
    assert all(valid)
    for q, values, one, two, ok in zip(items, pairs, views["oq"], views["qo"], passed, strict=True):
        texts = [q["options"][j] for j in values]
        assert (one == two) == (texts[0] == texts[1])
        if ok and values[0] != values[1]:
            assert one != two
    spec = dict(n=len(items), max_len=max(max(map(len, g)) for g in views.values()),
                passed=sum(valid), lengths=c.hx(sizes), covered=c.hx(valid), ids=ids,
                subset=hx(passed), count=sum(passed))
    return views, valid, sizes, spec


def engine():
    w = p.engine()
    old = w.pins
    def pins(family, role):
        return {**old(family, role), **{e.localpath(f): sha(f) for f in (PLAN, Path(__file__))}}
    def parse(args):
        m, seed, family, role = d.parse(args)
        assert family in ("sql", "math") and role in ("first", "last")
        return m, seed, family, role
    w.render, w.pins, w.parse = render, pins, parse
    w.OUT = OUT
    return w


def test(model):
    e.cpu()
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    w = engine()
    bank = w.bank()
    gold = c.keys()
    for env, items in c.questions().items():
        views, valid, sizes, spec = render(tk, env, items, bank[env], d.PLAIN)
        pairs = list(zip(*(bank[env][m] for m in d.MODELS), strict=True))
        conflicts = [pair.count(y) == 1 for pair, y in zip(pairs, gold[env], strict=True)]
        passed = [clean(q, pair) for q, pair in zip(items, pairs, strict=True)]
        n = sum(x and y for x, y in zip(conflicts, passed, strict=True))
        print(env, n, "of", sum(conflicts), "total", sum(valid), "longest", spec["max_len"],
              "subset", spec["subset"], flush=True)
        del views
    print("Verified text suggestions against the corresponding 1225 fields.", hx(w.pins("math", "last")))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine().run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine().run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
