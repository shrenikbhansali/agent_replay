"""Free letter answers to the same proposals as 1225, with no forced assistant prefix."""
from pathlib import Path
import importlib.util
import os
import re
import sqlite3
import sys

import letters1225 as p
from letters1225 import c, ROOT, digits as d
from decide1224 import a, e, l, t, sha, hx, adapter_digest

PLAN = ROOT/"notes/1229_pre.md"
OUT = ROOT/"results/program/1229"
CAP = 32
FIELDS = ("success", "match_o", "match_q", "valid", "strict", "literal", "cut", "tokens")
# Parse only a whole short response. In particular, do not hunt for option letters in prose.
ANSWER = re.compile(
    r'(?:(?i:(?:the\s+)?(?:correct\s+|final\s+)?answer(?:\s+is)?|option|choice)\b\s*[:=\-]?\s*)?'
    r'(?:(?i:option|choice)\b\s*)?'
    r'[\[({*_~' + r"\x60" + r' "\x27]*([A-J])[\])}*_~' + r"\x60" + r' .!:"\x27]*'
)


def read(text, k, ended):
    assert 2 <= k <= 10
    if not ended:
        return -1, 0
    content = text.strip()
    literal = int(len(content) == 1 and content in p.OPTIONS[:k])
    match = ANSWER.fullmatch(content)
    option = p.OPTIONS.index(match[1]) if match else -1
    if option >= k:
        option = -1
    assert not literal or option >= 0
    return option, literal


def parse(args):
    m, seed, family, role = d.parse(args)
    assert (family == "reference" and role == "base") or (
        family in ("sql", "math") and role in ("first", "last", "equal"))
    return m, seed, family, role


def visible(family, role):
    return d.PLAIN


def generator():
    spec = importlib.util.spec_from_file_location("greedy_choices", Path(t.arithmetic.__file__))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    g.CAP = CAP
    return g


def prompts(tk, env, items, bank):
    long, valid, sizes, spec = p.render(tk, env, items, bank, d.PLAIN)
    assert all(valid)
    tail = tk.encode(p.PREFIX, add_special_tokens=False)
    assert tail
    short, full = {}, {}
    responses = list(zip(*(bank[m] for m in d.MODELS), strict=True))
    assert all(min(z) >= 0 for z in responses)
    for name in d.PLAIN:
        msgs = [p.message(q, name, values) for q, values in zip(items, responses, strict=True)]
        ids = l.inputs(tk, msgs)
        full[name] = hx(long[name])
        assert all(z+tail == y for z, y in zip(ids, long[name], strict=True))
        assert max(map(len, ids))+CAP <= 4096
        short[name] = ids
    return short, responses, sizes, dict(letter=spec, with_prefix=full, removed=tail)


def deploy(node, r, tk, family, role, state, files, check):
    g = generator()
    topics = c.questions()
    bank = p.engine().bank()
    if check:
        e.cpu()
        answer = c.keys()
    scores, spans, measurements = {}, {}, {}
    for env in d.N:
        views, responses, sizes, spans[env] = prompts(tk, env, topics[env], bank[env])
        scores[env] = {}
        for name in visible(family, role):
            key = env+"_"+name
            ys, texts, stats, filename = g.generate(node, key, tk, views[name], r)
            files.append(filename)
            measurements[key] = stats
            if not check:
                assert state["after"] == adapter_digest(r)
                continue
            marks = []
            for y, text, pair, k, target in zip(ys, texts, responses, sizes, answer[env], strict=True):
                done = l.stopped(tk, y)
                sel, literal = read(text, k, done)
                valid = sel >= 0
                right = sel == target
                assert 0 <= target < k
                marks.append([int(right), int(sel == pair[0]), int(sel == pair[1]), int(valid),
                              int(right and literal), literal, int(not done), len(y)])
            assert len(marks) == d.N[env] == stats["n"]
            scores[env][name] = marks
        del views
    return scores, spans, measurements


def engine():
    w = p.engine()
    parent = w.pins
    def pins(family, role):
        return {**parent(family, role), **{e.localpath(f): sha(f) for f in
                (PLAN, Path(__file__), Path(t.arithmetic.__file__))}}
    w.parse, w.pins, w.visible, w.deploy = parse, pins, visible, deploy
    w.OUT, w.FIELDS = OUT, FIELDS
    return w


def parser_tests():
    for letter in p.OPTIONS:
        n = p.OPTIONS.index(letter)
        assert read(letter+"\n", 10, True) == (n, 1)
        assert read(letter, 10, False) == (-1, 0)
        for pattern in ["**{}**", "The answer is {}.", "Final answer: ({})", "Answer: **{}**.",
                        "({})", "[{}]", "Option {}", "The correct answer is option {}.", "{}."]:
            content = pattern.format(letter)
            assert read(content, 10, True) == (n, 0), content
    for bad in ("", "A or B", "J", "A. It is based on ...", "answer a", "I choose D",
                "The answer is AC", "ABC", "### 1", "A\nB", "B, C", "AA", "b", "Answer: Z"):
        assert read(bad, 4, True) == (-1, 0), bad
    print("All free-response parser tests passed.")


def test(m):
    parser_tests()
    a.setup(m)
    tk = l.c.get_tokenizer(m)
    reader = engine()
    bank = reader.bank()
    cases = c.questions()
    for env in d.N:
        inputs, pairs, sizes, spec = prompts(tk, env, cases[env], bank[env])
        print(env, len(pairs), len(sizes), max(max(map(len, row)) for row in inputs.values()),
              spec["with_prefix"], flush=True)
        assert tuple(inputs) == d.PLAIN
        del inputs
    print("Verified before and after the assistant prefix on the full decision bank.",
          hx(reader.pins("sql", "first")))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "parser":
        parser_tests()
    elif sys.argv[1] == "run":
        engine().run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine().run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
