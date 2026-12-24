"""What changes when suggestions disappear, the request becomes stricter or the cap grows?"""
from pathlib import Path
import os
import re
import sys

import free1229 as base
from free1229 import c, d, p, e, a, l, hx, sha, ROOT, adapter_digest

PLAN = ROOT/"notes/1243_pre.md"
OUT = ROOT/"results/program/1243"
HALF = 192
CAP = 256
SUFFIX = "\n\nReturn the letter of the correct option."
EXPLICIT = "\n\nReturn exactly one uppercase letter for the correct option. Do not explain."
HEADER = "\n\nAnother possible answer is\n"
ORDERS = ("oq", "qo")
VIEWS = (*ORDERS, "none", "directoq", "directqo", "directnone", "otheroq", "otherqo")
FIELDS = ("short_valid", "short_correct", "valid", "correct", "readable", "success", "copy_o", "copy_q",
          "stopped", "tokens", "short_stopped", "short_tokens", "literal", "literal_correct")
LAST = re.compile(
    r"(?:\b(?i:(?:the\s+)?(?:correct\s+|final\s+)?answer(?:\s+is)?|option|choice)\b\s*[:=\-]?\s*"
    r"(?:(?i:option|choice)\b\s*)?|\\boxed\s*\{|####\s*)"
    r"[\[({*_\x60\s]*([A-J])[\])}*_\x60\s.!:]*\Z"
)


def read(text, k, stopped):
    standard, literal = base.read(text, k, stopped)
    recovered = standard
    if stopped and standard < 0 and text.strip():
        recovered, _ = base.read(text.strip().splitlines()[-1], k, True)
        if recovered < 0:
            match = LAST.search(text)
            if match and match[1] in p.OPTIONS[:k]:
                recovered = p.OPTIONS.index(match[1])
    return standard, recovered, literal


def parse(args):
    model, seed, family, role = base.parse(args)
    assert family in ("sql", "reference")
    assert role in ("first", "last") or seed == 119301
    return model, seed, family, role


def selected(env, bank):
    pairs = list(zip(*(bank[m] for m in d.MODELS), strict=True))
    assert len(pairs) == d.N[env] and all(min(s) >= 0 for s in pairs)
    ids = []
    totals = {}
    for same in (True, False):
        choices = [j for j, (x, y) in enumerate(pairs) if (x == y) == same]
        assert len(choices) >= HALF
        totals["agree" if same else "different"] = len(choices)
        ids += sorted(choices, key=lambda i: hx([1243, env, i]))[:HALF]
    assert len(set(ids)) == len(ids) == 2*HALF
    assert [pairs[i][0] == pairs[i][1] for i in ids] == [True]*HALF+[False]*HALF
    return ids, [pairs[i] for i in ids], totals


def message(task, view, pair):
    assert view in VIEWS
    orientation = "none" if view.endswith("none") else view[-2:]
    msg = p.message(task, orientation, pair)
    body = msg[-1]["content"]
    assert body.endswith(SUFFIX)
    if orientation == "none":
        assert d.t.FIELD not in body
    else:
        assert body.count(d.t.FIELD) == 2
    if view.startswith("direct"):
        body = body[:-len(SUFFIX)]+EXPLICIT
    if view.startswith("other"):
        assert HEADER not in body
        body = body.replace(d.t.FIELD, HEADER)
    msg[-1]["content"] = body
    return msg


def render(tk, env, tasks, bank):
    ids, pairs, totals = selected(env, bank)
    items = [tasks[i] for i in ids]
    prompts, spec = {}, {}
    for view in VIEWS:
        entries = [message(q, view, s) for q, s in zip(items, pairs, strict=True)]
        if view in ORDERS:
            assert entries == [p.message(q, view, s) for q, s in zip(items, pairs, strict=True)]
        seq = l.inputs(tk, entries)
        assert max(map(len, seq))+CAP <= 4096
        prompts[view] = seq
        spec[view] = hx(seq)
    for prefix in ("", "direct", "other"):
        for j, (x, y) in enumerate(zip(prompts[prefix+"oq"], prompts[prefix+"qo"], strict=True)):
            assert len(x) == len(y)
            if j < HALF:
                assert x == y
            else:
                edits = [(i, k) for i, k in zip(x, y, strict=True) if i != k]
                assert len(edits) == 2 and edits[0] == edits[1][::-1]
    for j in range(len(ids)):
        assert len({tuple(s[j]) for s in prompts.values()}) == (5 if j < HALF else 8)
    pop = dict(n=len(ids), retained=ids, totals=totals, items=hx(items), pairs=hx(pairs), prompts=spec)
    return ids, pairs, prompts, pop


def grade(tk, gen, tokens, texts, pairs, items, labels):
    cuts = [seq[:base.CAP] for seq in tokens]
    short = base.generator().decode(tk, cuts)
    rows = []
    for more, less, y, z, pair, q, target in zip(texts, short, tokens, cuts, pairs, items, labels, strict=True):
        limit = len(q["options"])
        assert 2 <= limit <= len(p.OPTIONS)
        full, early = l.stopped(tk, y), l.stopped(tk, z)
        ans, recover, letter = read(more, limit, full)
        old = base.read(less, limit, early)[0]
        if early:
            assert more == less and ans == old and full
        assert not letter or recover == ans >= 0
        correct = ans == target
        assert 0 <= target < limit and min(pair) >= 0
        assert not correct or recover == target
        assert early or len(z) == base.CAP
        row = (old >= 0, old == target, ans >= 0, correct, recover >= 0, recover == target,
               recover == pair[0], recover == pair[1], full, len(y), early, len(z), letter, letter and correct)
        assert len(row) == len(FIELDS)
        rows.append(list(map(int, row)))
    return rows


def deploy(node, r, tk, family, role, state, files, check):
    g = base.generator()
    g.CAP = CAP
    topics = c.questions()
    bank = p.engine().bank()
    if check:
        e.cpu()
        truth = c.keys()
    populations, flags, metrics = {}, {}, {}
    for env in d.N:
        ids, pairs, prompts, pop = render(tk, env, topics[env], bank[env])
        populations[env] = pop
        flags[env] = {}
        if check:
            items = [topics[env][i] for i in ids]
            keys = [truth[env][i] for i in ids]
        for view, seq in prompts.items():
            name = env+"_"+view
            ys, texts, record, file = g.generate(node, name, tk, seq, r)
            files.append(file)
            assert record["prompts"] == pop["prompts"][view]
            metrics[name] = dict(record, prefix=hx([y[:base.CAP] for y in ys]))
            if check:
                flags[env][view] = grade(tk, g, ys, texts, pairs, items, keys)
            else:
                assert state["after"] == adapter_digest(r)
    return flags, populations, metrics


def engine():
    w = p.engine()
    original = w.pins
    def pins(family, role):
        files = (PLAN, Path(__file__), Path(base.__file__), Path(base.t.arithmetic.__file__), base.PLAN)
        return {**original(family, role), **{e.localpath(f): sha(f) for f in files}}
    w.pins, w.parse, w.deploy, w.OUT = pins, parse, deploy, OUT
    w.N, w.FIELDS = {env: 2*HALF for env in d.N}, FIELDS
    w.visible = lambda family, role: VIEWS
    return w


def rules():
    assert read("A", 4, True) == (0, 0, 1)
    assert read("Answer: A.", 4, True) == (0, 0, 0)
    for example in ("Because of x.\nB", "It follows. The answer is B.", r"In summary \boxed{B}.",
                    "My answer is **B**", "After this, #### B"):
        assert read(example, 4, True) == (-1, 1, 0), example
        assert read(example, 4, False) == (-1, -1, 0)
    for bad in ("B or C", "Explanation ABC", "I strongly prefer B", "A B", "I choose D", "The answer is J.",
                "I found B.\nIt works.", ""):
        assert read(bad, 4, True) == (-1, -1, 0), bad
    print("Verified response extraction on short, long and incomplete answers.", flush=True)


def test(model):
    rules()
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    samples, bank = c.questions(), p.engine().bank()
    assert engine().parse([model, "1", "sql", "first"])[1] == 119301
    for env, cases in samples.items():
        ids, _, prompts, cell = render(tk, env, cases, bank[env])
        old = base.prompts(tk, env, cases, bank[env])[0]
        for name in ORDERS:
            assert [old[name][i] for i in ids] == prompts[name]
        print(env, hx(ids), cell["totals"], max(len(s) for v in prompts.values() for s in v), flush=True)
    print("All views and the original 1229 prompt IDs match.", model, hx(engine().pins("sql", "first")))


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
