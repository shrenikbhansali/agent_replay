"""Counterbalanced three-way assignment under a single neutral mode token."""
from collections import Counter
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from bxproof import ROOT, load, sha, freeze
import triads1241 as h
import withdraw1240 as b
from ties1219 import a, e, v, l, hx, arithmetic, MODELS, SQL_END, MATH_END, ORDERS

PLAN = ROOT/"notes/1249_pre.md"
OUT = ROOT/"results/program/1249"
LABELS = "ABC"
CODES = ("0", "1", "2")
ROLES = ("first", "last", "other")
VIEWS = tuple(view+ch for view in ORDERS for ch in LABELS)
MARK = "\n\nMode "


def parse(args):
    model, k, family, code = args
    assert model in MODELS and k in ("1", "2", "3")
    assert family in h.FAMILIES and code in CODES
    return model, 119300+int(k), family, code


def label(code, ch):
    assert code in CODES and ch in LABELS
    return (LABELS.index(ch)+int(code)) % 3


def pins():
    h.checked()
    files = (PLAN, Path(__file__), Path(b.__file__), h.CHECK, h.INDEX)
    return {**h.sources(), **{e.localpath(k): sha(k) for k in files}}


def marked(messages, ch, end):
    head, user = messages
    assert user["content"].endswith(end) and ch in LABELS
    prefix = user["content"][:-len(end)]
    return [head, dict(user, content=prefix+MARK+ch+end)]


def difference(tk, seqs):
    assert len(seqs) == len(LABELS) and len(set(map(len, seqs))) == 1
    (j,) = [i for i, vals in enumerate(zip(*seqs, strict=True)) if len(set(vals)) > 1]
    tokens = [z[j] for z in seqs]
    assert len(set(tokens)) == 3
    for ch, t in zip(LABELS, tokens, strict=True):
        assert l.c.decoded(tk, [t]).strip() == ch
    return tokens


def examples(row, code):
    fields = []
    for j, triple in enumerate(h.SLOTS):
        msg = h.message(row, *triple[:2])
        for ch in LABELS:
            target = row["answers"][triple[label(code, ch)]]
            key = str(row["id"])+"/"+str(j)+"/"+ch
            fields.append((key, marked(msg, ch, row["end"]), target, 1.))
    return fields


def inspect(tk, row, code, step):
    assert len(step) == 18
    targets, lengths, displays, copies = {}, [], {}, 0
    totals, pairs, joint, tag_ids = Counter(), Counter(), [], None
    for j, permutation in enumerate(h.SLOTS):
        rows = step[j*3:j*3+3]
        seqs = [q[1] for q in rows]
        marker = difference(tk, seqs)
        if tag_ids is None:
            tag_ids = marker
        assert marker == tag_ids
        displays[j] = hx(seqs)
        seen = set()
        for ch, (key, prompt, y, weight) in zip(LABELS, rows, strict=True):
            pos = label(code, ch)
            z = permutation[pos]
            assert key == str(row["id"])+"/"+str(j)+"/"+ch and weight == 1
            assert y[-1] == tk.eos_token_id and len(prompt)+len(y) <= 4096
            assert targets.setdefault(z, y) == y
            assert l.c.decoded(tk, y[:-1]) == row["answers"][z]
            assert z not in seen
            seen.add(z)
            copies += int(z in permutation[:2])
            totals[ch, z] += 1
            pairs[j, z] += 1
            joint.append((j, ch, z))
            lengths.append(len(prompt)+len(y))
    assert copies == 12 and len(set(displays.values())) == 6
    assert len(set(map(tuple, targets.values()))) == 3
    assert totals == Counter({(c, i): 2 for c in LABELS for i in range(3)})
    assert pairs == Counter({(j, i): 1 for j in range(6) for i in range(3)})
    return (hx(displays), hx(targets), hx(sorted(totals.items())), hx(sorted(pairs.items())),
            hx(sorted(lengths)), tag_ids), hx(joint)


def training(tk, family, seed, code):
    panel = h.checked()["families"][family]
    rows = load(h.PRIVATE)[family]
    assert panel["contents"] == hx(rows) and len(rows) == panel["selected"] == 512
    rows.sort(key=lambda row: hx([1241, seed, row["id"]]))
    ordered = [row["id"] for row in rows]
    steps = l.tokenize(tk, [examples(row, code) for row in rows])
    keys, mappings = zip(*(inspect(tk, r, code, q) for r, q in zip(rows, steps, strict=True)), strict=True)
    stats = l.summarize(steps)
    assert stats["steps"] == 512 and stats["n"] == stats["nonzero"] == stats["mass"] == 9216
    assert len(set(mappings)) == 1 and all(x[-1] == keys[0][-1] for x in keys)
    pairwise = dict(zip(("prompts", "targets", "tag_target", "pair_target", "lengths", "markers"),
                        [hx(list(v)) for v in zip(*keys, strict=True)], strict=True))
    fixed = dict(family=family, enrollment=panel, order=hx(ordered), pairwise=pairwise, stats=stats,
                 n_copy=6144, tag_counts=[2]*9, pair_counts=[1]*18)
    return steps, dict(fixed=fixed, code=code, mapping=[ROLES[label(code, ch)] for ch in LABELS],
                       triple=mappings[0], history=hx(steps))


def enroll(env, tk):
    is_sql = env in e.N
    if is_sql:
        full, previous, bare = h.sql.enroll(env, tk, None)
        goals, schemas, proposals = v.render(env, tk)
        def question(i, x, y):
            return h.sql.sql({goals[i]["db"]: schemas[i] or ""}, goals[i], x, y)
        end, cap = SQL_END, a.CAP
    else:
        full, previous, bare = h.math.enroll(env, tk)
        goals = arithmetic.m.resources()[1][env]
        proposals = arithmetic.offers()[env]
        def question(i, x, y):
            return h.sql.math(goals[i]["question"], x or arithmetic.m.MISSING, y or arithmetic.m.MISSING)
        end, cap = MATH_END, arithmetic.CAP
    groups, tokens, longest = {}, None, 0
    for j, view in enumerate(ORDERS):
        x, y = [proposals[m] for m in MODELS][::1 if j == 0 else -1]
        original = [question(i, x[i], y[i]) for i in full]
        assert l.inputs(tk, original) == bare[view]
        for ch in LABELS:
            name = view+ch
            groups[name] = l.inputs(tk, [marked(p, ch, end) for p in original])
            longest = max(longest, max(map(len, groups[name])))
        for rows in zip(*(groups[view+ch] for ch in LABELS), strict=True):
            ids = difference(tk, rows)
            if tokens is None:
                tokens = ids
            assert tokens == ids
    fit = [i for i in range(len(full)) if max(len(group[i]) for group in groups.values())+cap <= 4096]
    keep = [full[i] for i in fit]
    if not is_sql:
        assert keep == full
    cohorts = {k: [seq[i] for i in fit] for k, seq in groups.items()}
    pop = dict(parent=previous, parent_prompts={v: hx(bare[v]) for v in ORDERS}, n=len(goals),
               eligible=len(keep), retained=hx(keep), ids=keep, maximum=longest, markers=hx(tokens))
    return keep, pop, cohorts


def engine(model, family):
    r = b.isolated("math", "modes")
    def unpack(args):
        m, seed, origin, code = parse(args)
        assert model == m and family == origin
        return m, seed, code
    r.DOMAINS = b.DOMAINS[family]
    r.c = SimpleNamespace(resources=lambda: None)
    r.ORDERS, r.OUT, r.enroll, r.parse, r.pins = VIEWS, OUT, enroll, unpack, pins
    r.training = lambda tk, _, seed, code: training(tk, family, seed, code)
    return r


def test(model, family):
    e.cpu()
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    worker = engine(model, family)
    fixed, tables = [], {}
    for code in CODES:
        rows, conditions = training(tk, family, 119301, code)
        fixed.append(conditions["fixed"])
        tables[code] = conditions
        del rows
    assert len({hx(x) for x in fixed}) == 1 and len({x["triple"] for x in tables.values()}) == 3
    print("matched", family, model, fixed[0]["stats"], hx(fixed[0]), flush=True)
    panels = {}
    for env in worker.DOMAINS:
        keep, panel, views = enroll(env, tk)
        panels[env] = dict(spec=panel, prompts={k: hx(v) for k, v in views.items()})
        print(env, len(keep), panel["n"], panel["maximum"], hx(views), flush=True)
        del views
    freeze(OUT/("check_"+model+"_"+family+".json"), dict(job=os.environ["SLURM_JOB_ID"],
           model=model, history=family, sources=pins(), policies=tables, panels=panels))


if __name__ == "__main__":
    os.umask(0o077)
    action = sys.argv[1]
    if action == "test":
        test(*sys.argv[2:])
    else:
        assert action in ("run", "check")
        check = action == "check"
        args = sys.argv[3 if check else 2:]
        runner = engine(args[0], args[2])
        runner.run(args, sys.argv[2] if check else os.environ["SLURM_JOB_ID"], check)
