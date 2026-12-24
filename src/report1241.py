"""Reconstruct all 1241 predictions, matched benchmark inputs and frozen training evidence."""
import os
from pathlib import Path
import sys
import numpy as np

import report1237 as ref
import repair1241 as w
import score1241 as stat
from bxproof import ROOT, load, sha, tasks, freeze
from ties1219 import a, arithmetic, hx, e, l, ORDERS, MATH_COLUMNS


def certify(family, tags):
    parent, prior, offers, ids, registration, original = ref.provenance(family)
    envs = w.b.DOMAINS[family]
    vocab, eligible, runs, unique = {}, {}, {}, set()
    pins = None
    for task in tasks(tags, "repair1241"):
        model, seed, origin, policy = w.parse(task["args"])
        if origin != family:
            continue
        key = (model, seed, policy)
        assert key not in unique
        unique.add(key)
        worker = w.engine(family, model)
        info, meta, gold = worker.verified(task)
        if pins is None:
            pins = info["pins"]
        assert pins == info["pins"]
        base = original[model]
        assert info["device"] == base["device"]
        if model not in vocab:
            a.setup(model)
            vocab[model] = l.c.get_tokenizer(model)
        tk = vocab[model]
        node = w.OUT/task["job"]
        response = {}
        for env in envs:
            panel = prior["panels"][env]
            pop = info["population"][env]
            assert pop == base["population"][env] and pop["n"] == panel.get("n", e.N.get(env)) == len(ids[env])
            if (env, model) not in eligible:
                if pop["eligible"] == pop["n"]:
                    keep = ids[env]
                else:
                    assert family == "sql"
                    keep = worker.enroll(env, tk, registration)[0]
                assert hx(keep) == pop["retained"] and len(keep) == pop["eligible"]
                eligible[env, model] = keep
            keep = eligible[env, model]
            columns = []
            for view in ORDERS:
                label = env+"_"+view
                metric = info["metrics"][label]
                k = "inputs" if family == "sql" else "prompts"
                assert metric[k] == base["score"][label][k]
                tokens = a.read(node/(label+".jsonl.gz"))
                assert len(tokens) == metric["n"] == len(keep) and sum(map(len, tokens)) == metric["out"]
                if family == "sql":
                    seqs = dict(zip(keep, tokens, strict=True))
                    flags = ref.unpack_sql(env, panel, seqs, gold[env][view], ids[env], offers[env], tk, metric)
                else:
                    texts = arithmetic.decode(tk, tokens)
                    assert hx(texts) == metric["responses"]
                    replies = [(s, l.stopped(tk, y), len(y)) for s, y in zip(texts, tokens, strict=True)]
                    flags = worker.math_grades(env, keep, replies)
                    assert flags == gold[env][view]
                columns.append(flags)
            both = np.stack(columns, axis=1)
            assert both.shape == (len(ids[env]), len(ORDERS), len(ref.sql.SQL if env in e.N else MATH_COLUMNS))
            response[env] = both.tolist()
        runs[task["job"]] = dict(meta, outcomes=response, population=info["population"],
                                 padded=load(node/"bill.json")["padded"])
        print("verified", task["job"], key, flush=True)
    assert runs
    files = [Path(__file__), Path(ref.__file__), Path(ref.sql.__file__), Path(ref.math.__file__),
             Path(stat.__file__), ROOT/"src/intervals1168.py", Path(stat.r.__file__), parent,
             Path(ref.w.__file__), Path(ref.sql.r.__file__)]
    return dict(views=list(ORDERS), sql=list(ref.sql.SQL), math=list(MATH_COLUMNS), runs=runs, history=family,
                parent=e.localpath(parent), enrollment=e.localpath(w.h.INDEX),
                panels={k: prior["panels"][k] for k in envs},
                sources={**pins, **{e.localpath(p): sha(p) for p in files}})


def report(family, name, tags):
    doc = certify(family, tags)
    stats = stat.evaluate(doc)
    if name == "all":
        assert len(stats["decisions"]) == 3
    freeze(w.OUT/(family+"_"+name+".json"), dict(**doc, **stats, job=os.environ["SLURM_JOB_ID"]))


def controls(family):
    """Original populations, equal arms. Require zero intervals for every difference."""
    stat.algebra()
    _, prior, _, _, _, original = ref.provenance(family)
    plan = w.h.checked()["families"][family]
    assert plan["selected"] == 512
    for model, base in original.items():
        for env in w.b.DOMAINS[family]:
            x = np.asarray(base["outcomes"][env])[None]
            arms = {k: x for k in (*stat.POLICIES, "base")}
            out = stat.r.evaluate(env, prior["panels"][env], arms,
                                  [(k, "base") for k in stat.POLICIES], 1241, 1000)
            for k in stat.POLICIES:
                for cell in out["estimates"][k+"-base"].values():
                    assert all(v["interval"] == [0., 0.] for v in cell.values())
            print(family, model, env, out["counts"]["neither"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        for name in w.h.FAMILIES:
            controls(name)
    else:
        report(sys.argv[1], sys.argv[2], sys.argv[3:])
