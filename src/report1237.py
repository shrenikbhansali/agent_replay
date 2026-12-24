"""Verify the single-presentation histories and grades against deployment anchors."""
import os
from pathlib import Path
import sys

import numpy as np

from bxproof import ROOT, load, sha, tasks, freeze
import redraw1237 as w
import report1219 as sql
import report1220 as math
import score1237 as stat
from ties1219 import hx, a, e, l, arithmetic, MODELS, ORDERS

ANCHORS = {"sql": 1219, "math": 1220}


def provenance(family):
    parent = ROOT/"results/program"/str(ANCHORS[family])/"first.json"
    original = load(parent)
    if family == "sql":
        panels, offers, drafts, _, ids, registration = sql.panels()
        for env in e.N:
            ids[env] = list(range(e.N[env]))
    else:
        panels, offers, drafts, _, ids = math.populations()
        for env in arithmetic.CORPORA:
            ids[env] = list(range(panels[env]["n"]))
        registration = None
    assert panels == original["panels"] and drafts == original["drafts"]
    base = {x["model"]: x for x in original["runs"].values() if x["args"][-1] == "base"}
    assert set(base) == set(MODELS)
    for row in base.values():
        assert row["weights"]["before"] == row["weights"]["after"]
    return parent, original, offers, ids, registration, base


def unpack_sql(env, panel, replies, gold, ids, offers, tokenizer, metric):
    total = e.N[env]
    texts, cut, length = [None]*total, [0]*total, [0]*total
    # The tokenizer is fixed for the entire stream. Some backends enumerate the
    # whole vocabulary on every length request, costing minutes on a large split.
    size = len(tokenizer)
    for i, seq in replies.items():
        texts[i] = a.parse(tokenizer, seq, size)
        cut[i] = int(seq[-1] != tokenizer.eos_token_id)
        length[i] = len(seq)
    assert size == len(tokenizer)
    assert hx(texts) == metric["complete"] and len(gold) == total
    flags = []
    for j, i in enumerate(ids):
        item = gold[i]
        pair = [int(bool(texts[i]) and offers[m][i] != w.t.c.MISSING and texts[i] == offers[m][i]) for m in MODELS]
        for m, match in zip(MODELS, pair, strict=True):
            if match:
                assert item["success"] == panel["proposals"][m]["correct"][j]
        if not length[i]:
            assert not item["success"]
        flags.append([int(item["success"]), *pair, int(item["valid"]), int(item["strict"]),
                      length[i], cut[i], int(item["status"] == "limit")])
    return flags


def certify(family, tags):
    parent, prior, offers, ids, registration, base = provenance(family)
    worker = w.engine(family)
    vocab, eligible, runs, unique = {}, {}, {}, set()
    for task in tasks(tags, "redraw1237"):
        model, seed, origin, policy = w.parse(task["args"])
        if origin != family:
            continue
        key = (model, seed, policy)
        assert key not in unique
        unique.add(key)
        run, meta, gold = worker.verified(task)
        anchor = base[model]
        assert run["population"] == anchor["population"] and run["device"] == anchor["device"]
        if seed == stat.SEEDS[0]:
            assert run["state"]["before"] == anchor["weights"]["before"]
        if model not in vocab:
            a.setup(model)
            vocab[model] = l.c.get_tokenizer(model)
        tk = vocab[model]
        node = w.OUT/task["job"]
        response = {}
        for env, panel in prior["panels"].items():
            pop = run["population"][env]
            if (env, model) not in eligible:
                if pop["n"] == pop["eligible"]:
                    use = ids[env]
                elif family == "sql":
                    use = worker.enroll(env, tk, registration)[0]
                else:
                    use = worker.enroll(env, tk)[0]
                assert hx(use) == pop["retained"] and len(use) == pop["eligible"]
                assert len(ids[env]) == pop["n"] == panel.get("n", e.N.get(env))
                eligible[env, model] = use
            keep = eligible[env, model]
            columns = []
            for view in ORDERS:
                label = env+"_"+view
                metric = run["metrics"][label]
                k = "inputs" if env in e.N else "prompts"
                assert metric[k] == anchor["score"][label][k]
                tokens = a.read(node/(label+".jsonl.gz"))
                assert len(tokens) == metric["n"] == len(keep) and sum(map(len, tokens)) == metric["out"]
                if env in e.N:
                    seqs = dict(zip(keep, tokens, strict=True))
                    flags = unpack_sql(env, panel, seqs, gold[env][view], ids[env], offers[env], tk, metric)
                else:
                    texts = arithmetic.decode(tk, tokens)
                    assert hx(texts) == metric["responses"]
                    replies = [(s, l.stopped(tk, y), len(y)) for s, y in zip(texts, tokens, strict=True)]
                    flags = worker.math_grades(env, keep, replies)
                    assert flags == gold[env][view]
                columns.append(flags)
            both = np.stack(columns, axis=1)
            assert both.shape == (len(ids[env]), len(ORDERS), len(sql.SQL if env in e.N else w.t.MATH_COLUMNS))
            response[env] = both.tolist()
        runs[task["job"]] = dict(meta, outcomes=response, population=run["population"],
                                 padded=load(node/"bill.json")["padded"])
        print("verified", task["job"], key, flush=True)
    assert runs
    files = [Path(__file__), Path(sql.__file__), Path(math.__file__), Path(stat.__file__),
             ROOT/"src/bxproof.py", ROOT/"src/intervals1168.py", Path(sql.r.__file__), parent]
    return dict(views=ORDERS, sql=sql.SQL, math=w.t.MATH_COLUMNS, runs=runs, history=family,
                parent=e.localpath(parent), panels=prior["panels"],
                sources={**worker.pins(), **{e.localpath(p): sha(p) for p in files}})


def report(family, name, tags):
    doc = certify(family, tags)
    for field in ("views", "sql", "math"):
        doc[field] = list(doc[field])
    result = stat.analyze(doc)
    if name == "all":
        assert result["full"]
    freeze(w.OUT/(family+"_"+name+".json"), dict(**doc, **result, job=os.environ["SLURM_JOB_ID"]))


def controls(family):
    """Replay the existing, untrained reference as three identical students."""
    _, prior, *_ = provenance(family)
    originals = [x for x in prior["runs"].values() if x["args"][-1] == "base"]
    for old in originals:
        for env, z in old["outcomes"].items():
            y = np.asarray(z)
            grid = {p: {119301: y} for p in stat.ARMS}
            result = stat.compare(prior["panels"][env], env, family, grid, y, 1000)
            assert all(v["interval"] == [0., 0.] for v in result["effects"].values())
            for v in result.get("redraw_minus_logged", {}).values():
                assert v["interval"] == [0., 0.]
    print("Verified zero contrasts for identical histories on both models and four tasks.", family)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        stat.test()
        controls(sys.argv[2])
    else:
        report(sys.argv[1], sys.argv[2], sys.argv[3:])
