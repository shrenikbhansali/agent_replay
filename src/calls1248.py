"""Anonymous tool proposals with both orders and an unaided control. No tool execution."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from bxproof import ROOT, load, freeze, sha, tasks
import static1248 as b
import withdraw1240 as w
import free1229 as short
import bank1232 as bank
from ties1219 import a, l, MODELS, e, hx, adapter_digest, FIELD, parse as base_parse

OUT = ROOT/"results/program/1248"
PLAN = ROOT/"notes/1248_pre.md"
DATA, DATA_OK = OUT/"population.json", OUT/"population_checked.json"
BANK, BANK_OK = OUT/"bank.json", OUT/"bank_checked.json"
QUESTIONS, OFFERS = b.WORK/"questions.json", b.WORK/"offers.json"
CAP = 256
EMPTY = "[no complete call]"
VIEWS = ("none", "oq", "qo")
FIELDS = ("ok", "parsed", "name", "fmt", "strict", "error", "cut", "tokens", "present", "copy_o",
          "copy_q", "repeat_q", "repeat_end", "fit")
SYS = {
    "bfcl": ("Answer by calling exactly one of the supplied functions. Use its exact name and named "
             "arguments with Python literal values. Format the response as [tool_name(arg=value)]. "
             "Do not include any other text."),
    "api": "Follow the given API request instructions. Respond with exactly one API request and no other text."
}
END = {"bfcl": "\n\nReturn only the bracketed function call.",
       "api": "\n\nReturn only the API request."}


def pins():
    files = (PLAN, Path(__file__), Path(b.__file__), Path(b.fetchbfcl.__file__), b.API, b.fetchbfcl.PATH,
             Path(w.__file__), Path(bank.__file__), Path(short.__file__), Path(w.arithmetic.__file__))
    return {**w.g.pins(), **{e.localpath(x): sha(x) for x in files}}


def verified(file, stamp):
    record, proof = load(file), load(stamp)
    assert proof["receipt"] == sha(file) and proof["job"] != record.pop("job")
    assert proof["identity"] == hx(record)
    return record


def commit(file, stamp, record):
    job = os.environ["SLURM_JOB_ID"]
    if file.exists():
        previous = load(file)
        assert previous.pop("job") != job and previous == record
        freeze(stamp, dict(job=job, receipt=sha(file), identity=hx(record)))
        assert verified(file, stamp) == record
    else:
        freeze(file, dict(job=job, **record))


def system_data():
    data = verified(DATA, DATA_OK)
    assert data["inputs"] == pins() and data["requests"] == sha(QUESTIONS)
    return data


def inputs():
    data = system_data()
    public = load(QUESTIONS)
    assert data["questions"] == hx(public)
    return public


def pair_data():
    data = verified(BANK, BANK_OK)
    assert data["inputs"] == stage(True) and data["offers"] == sha(OFFERS)
    return data


def stage(solve):
    files = [DATA, DATA_OK, QUESTIONS] + ([] if solve else [BANK, BANK_OK, OFFERS])
    return {**pins(), **{e.localpath(k): sha(k) for k in files}}


def prompt(env, row, pair=None):
    if env == "api":
        header = row["tools"]+"\n\n"
    else:
        header = ("Available functions\n"+json.dumps(row["tools"], ensure_ascii=False,
                                                    separators=(",", ":"))+"\n\nQuestion\n")
    user = header+row["q"]
    if pair is not None:
        assert len(pair) == 2
        user += "".join(FIELD+(x or EMPTY) for x in pair)
    return [dict(role="system", content=SYS[env]), dict(role="user", content=user+END[env])]


def render(tk, env, items, pairs=None):
    base = [prompt(env, r) for r in items]
    seq = dict(none=l.inputs(tk, base))
    if pairs is not None:
        assert len(pairs) == len(items)
        for view, j in (("oq", 1), ("qo", -1)):
            msgs = [prompt(env, r, p[::j]) for r, p in zip(items, pairs, strict=True)]
            for old, new, pair in zip(base, msgs, pairs, strict=True):
                assert old[0] == new[0]
                head = old[1]["content"].removesuffix(END[env])
                x, y = (v or EMPTY for v in pair[::j])
                assert new[1]["content"] == head+FIELD+x+FIELD+y+END[env]
            seq[view] = l.inputs(tk, msgs)
    maxima = {v: max(map(len, x)) for v, x in seq.items()}
    eligible = [i for i in range(len(items)) if all(len(s[i])+CAP <= 4096 for s in seq.values())]
    return {v: [s[i] for i in eligible] for v, s in seq.items()}, dict(
        n=len(items), eligible=len(items), fit=len(eligible), limit=4096, maximum=maxima, kept=eligible,
        hashes={v: hx(s) for v, s in seq.items()})


def prepare():
    e.cpu()
    control = b.controls()
    assert all(c["strict"] == c["accepted"] == c["n"] for c in control.values())
    _, pool, _, sql = w.t.c.resources()
    lessons, _, math = w.g.c.resources()
    old = dict(sql=[pool[r["key"]]["q"] for r in sql["rows"]],
               math=[lessons[x["i"]]["question"] for x in math["rows"]])
    assert {k: len(v) for k, v in old.items()} == dict(sql=1482, math=720)
    training = {k: set(map(bank.normalize, v)) for k, v in old.items()}
    questions, info = {}, {}
    for env, rows in b.source().items():
        queries = [bank.normalize(r["q"]) for r in rows]
        groups = queries if env == "bfcl" else [r["key"][0] for r in rows]
        names = {}
        ids = [names.setdefault(x, len(names)) for x in groups]
        overlap = {k: sum(q in v for q in queries) for k, v in training.items()}
        assert not any(overlap.values())
        questions[env] = [{k: r[k] for k in ("q", "tools")} for r in rows]
        info[env] = dict(n=len(rows), groups=ids, clusters=len(names), unique=len(set(queries)),
                         index=hx([r["key"] for r in rows]), overlap=overlap,
                         categories=[r["cat"] for r in rows])
    shapes = {}
    for model in MODELS:
        a.setup(model)
        tk = l.c.get_tokenizer(model)
        shapes[model] = {}
        for env, rows in questions.items():
            _, spec = render(tk, env, rows)
            shapes[model][env] = spec
            print(model, env, info[env]["clusters"], spec["fit"], spec["maximum"], flush=True)
    if not DATA.exists():
        freeze(QUESTIONS, questions)
    assert load(QUESTIONS) == questions
    commit(DATA, DATA_OK, dict(inputs=pins(), control=control, panels=info, training=hx(old),
                               shapes=shapes, requests=sha(QUESTIONS), questions=hx(questions)))


def parse(args):
    model, k, family, role = args
    assert family in ("propose", "reference", "sql", "math")
    assert (family in ("propose", "reference")) == (role == "base")
    m, seed, role = base_parse((model, k, role))
    return m, seed, family, role


def generator():
    gen = short.generator()
    gen.CAP = CAP
    return gen


def offered(text, ended):
    return text.strip() if ended and text.strip() else None


def mark(env, row, text, ended, count, pair):
    flags = b.evaluate(row, text, ended)
    value = offered(text, ended)
    q = row["q"]
    return list(map(int, (*flags, not ended, count, bool(value),
                          *(bool(value) and value == x for x in pair),
                          value == q.strip(), value == (q+END[env]).strip(), 1)))


def deploy(node, tk, r, state, check, files, model, solve):
    gen = generator()
    questions = inputs()
    if not solve:
        card = pair_data()
        drafts = load(OFFERS)
        assert hx(drafts) == card["identity"]
    if check:
        e.cpu()
        gold = b.source()
    pop, stats, grades = {}, {}, {}
    for env, items in questions.items():
        pairs = None if solve else drafts[env]
        seqs, pop[env] = render(tk, env, items, pairs)
        saved = system_data() if solve else card
        assert pop[env] == saved["shapes"][model][env]
        grades[env] = {}
        for view, seq in seqs.items():
            key = env+"_"+view
            ys, texts, stats[key], file = gen.generate(node, key, tk, seq, r)
            files.append(file)
            if not check:
                assert state["after"] == adapter_digest(r)
                continue
            marks = [[0]*len(FIELDS) for _ in items]
            for i, y, text in zip(pop[env]["kept"], ys, texts, strict=True):
                pair = (None, None) if solve else pairs[i]
                marks[i] = mark(env, gold[env][i], text, l.stopped(tk, y), len(y), pair)
            grades[env][view] = marks
    return pop, stats, {}, grades


def engine(model, family):
    solve = family == "propose"
    parent = w.HISTORIES.get(family)
    worker = w.isolated("math", "tools")
    worker.OUT = OUT
    worker.DOMAINS, worker.ORDERS = tuple(b.N), VIEWS[:1] if solve else VIEWS
    def unpack(args):
        m, seed, f, role = parse(args)
        assert m == model and f == family
        return m, seed, role
    worker.pins, worker.parse = lambda: stage(solve), unpack
    worker.c = SimpleNamespace(resources=lambda: None)
    worker.training = lambda tk, _, seed, role: (([], None) if parent is None else
                                               parent.training(tk, parent.c.resources(), seed, role))
    worker.deploy = lambda *args: deploy(*args, model, solve)
    return worker


def freeze_bank(tags):
    e.cpu()
    spec, records = system_data(), {}
    questions, truth = inputs(), b.source()
    offerings, shapes, runs = {}, {}, {}
    for x in tasks(tags, "calls1248"):
        model, _, family, role = parse(x["args"])
        assert family == "propose" and role == "base" and model not in runs
        info, meta, grade = engine(model, family).verified(x)
        assert info["population"] == spec["shapes"][model]
        records[model] = grade
        runs[model] = meta
    assert set(runs) == set(MODELS)
    gen = generator()
    tokenizers = {}
    for model in MODELS:
        a.setup(model)
        tk = tokenizers[model] = l.c.get_tokenizer(model)
        offerings[model] = {}
        for env, n in b.N.items():
            node = OUT/runs[model]["job"]
            ys = a.read(node/(env+"_none.jsonl.gz"))
            texts = gen.decode(tk, ys)
            fill = [None]*n
            assert hx(texts) == runs[model]["score"][env+"_none"]["responses"]
            marks = [[0]*len(FIELDS) for _ in fill]
            for i, y, text in zip(spec["shapes"][model][env]["kept"], ys, texts, strict=True):
                ended = l.stopped(tk, y)
                fill[i] = offered(text, ended)
                marks[i] = mark(env, truth[env][i], text, ended, len(y), (None, None))
            assert marks == records[model][env]["none"]
            offerings[model][env] = fill
    drafts = {env: [list(x) for x in zip(*(offerings[m][env] for m in MODELS), strict=True)] for env in b.N}
    for model, tk in tokenizers.items():
        shapes[model] = {}
        for env in b.N:
            _, spec2 = render(tk, env, questions[env], drafts[env])
            assert spec2["hashes"]["none"] == spec["shapes"][model][env]["hashes"]["none"]
            shapes[model][env] = spec2
    panels = {}
    for env, n in b.N.items():
        both = set.intersection(*(set(shapes[m][env]["kept"]) for m in MODELS))
        masks = dict(fit=sorted(both), conflict=[], two_parsed=[], neither=[], same=[])
        flags = {m: records[m][env]["none"] for m in MODELS}
        for i, pair in enumerate(drafts[env]):
            xo, xq = [flags[m][i] for m in MODELS]
            assert all(not z[0] or z[1] and z[2] and z[8] for z in (xo, xq))
            if i not in both or not all(pair):
                continue
            if pair[0] == pair[1]:
                masks["same"].append(i)
                assert xo[:6] == xq[:6]
            if xo[0]+xq[0] == 1:
                masks["conflict"].append(i)
                if xo[1] and xq[1]:
                    masks["two_parsed"].append(i)
            elif not xo[0]+xq[0]:
                masks["neither"].append(i)
        totals = {m: dict(zip(FIELDS, map(sum, zip(*marks)), strict=True)) for m, marks in flags.items()}
        panels[env] = dict(masks=masks, totals=totals, flags=flags)
        print(env, {k: len(v) for k, v in masks.items()}, totals, flush=True)
    if not BANK.exists():
        freeze(OFFERS, drafts)
    assert load(OFFERS) == drafts
    commit(BANK, BANK_OK, dict(inputs=stage(True), offers=sha(OFFERS), identity=hx(drafts), panels=panels,
                               shapes=shapes, runs=runs, fields=list(FIELDS)))


if __name__ == "__main__":
    os.umask(0o077)
    what = sys.argv[1]
    if what == "prepare":
        prepare()
    elif what == "bank":
        freeze_bank(sys.argv[2:])
    else:
        assert what in ("run", "check")
        check = what == "check"
        args = sys.argv[3 if check else 2:]
        runner = engine(args[0], args[2])
        runner.run(args, sys.argv[2] if check else os.environ["SLURM_JOB_ID"], check)
