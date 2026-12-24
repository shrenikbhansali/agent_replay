"""Reconcile six tagged displays with preflight, raw generations and independent scores."""
import os
from pathlib import Path
import sys

import numpy as np

from bxproof import ROOT, load, freeze, sha, tasks
import modes1249 as w
import roles1249 as stat
import report1237 as ref
from ties1219 import a, l, e, hx, arithmetic, MODELS, MATH_COLUMNS, ORDERS


def certify(family, tags):
    parent, original, offers, ids, _, base = ref.provenance(family)
    checks = {m: w.OUT/("check_"+m+"_"+family+".json") for m in MODELS}
    programs = (Path(__file__), Path(stat.__file__), Path(ref.__file__), Path(ref.sql.__file__),
                Path(ref.math.__file__), Path(stat.r.__file__), ROOT/"src/intervals1168.py")
    pins = {**w.pins(), **{e.localpath(k): sha(k) for k in (*programs, parent, *checks.values())}}
    tok, runs, seen = {}, {}, set()
    for task in tasks(tags, "modes1249"):
        model, seed, history, code = w.parse(task["args"])
        if history != family:
            continue
        key = model, seed, code
        assert key not in seen
        seen.add(key)
        check = load(checks[model])
        worker = w.engine(model, family)
        info, meta, grades = worker.verified(task)
        assert info["pins"] == check["sources"] == worker.pins()
        assert info["device"] == base[model]["device"]
        if model not in tok:
            a.setup(model)
            tok[model] = l.c.get_tokenizer(model)
        tk = tok[model]
        node = w.OUT/task["job"]
        fields = {}
        for env in worker.DOMAINS:
            panel = original["panels"][env]
            pop = check["panels"][env]
            assert info["population"][env] == pop["spec"]
            assert pop["spec"]["parent"] == base[model]["population"][env]
            keep = pop["spec"]["ids"]
            assert hx(keep) == pop["spec"]["retained"] and len(keep) == pop["spec"]["eligible"]
            tagged = fields[env] = {}
            for ch in w.LABELS:
                columns = []
                for order in ORDERS:
                    view = order+ch
                    name = env+"_"+view
                    measure = info["metrics"][name]
                    field = "inputs" if env in e.N else "prompts"
                    assert pop["spec"]["parent_prompts"][order] == base[model]["score"][env+"_"+order][field]
                    assert measure[field] == pop["prompts"][view]
                    tokens = a.read(node/(name+".jsonl.gz"))
                    assert len(tokens) == len(keep) == measure["n"] and sum(map(len, tokens)) == measure["out"]
                    if env in e.N:
                        seqs = dict(zip(keep, tokens, strict=True))
                        flags = ref.unpack_sql(env, panel, seqs, grades[env][view], ids[env], offers[env], tk, measure)
                    else:
                        texts = arithmetic.decode(tk, tokens)
                        assert hx(texts) == measure["responses"]
                        records = [(text, l.stopped(tk, y), len(y)) for text, y in zip(texts, tokens, strict=True)]
                        flags = worker.math_grades(env, keep, records)
                        assert flags == grades[env][view]
                    columns.append(flags)
                outcome = np.stack(columns, axis=1)
                assert outcome.shape == (len(ids[env]), 2, 8 if env in e.N else 12)
                tagged[ch] = outcome.tolist()
        runs[task["job"]] = dict(meta, population=info["population"], outcomes=fields,
                                 padded=load(node/"bill.json")["padded"])
        print("verified", key, task["job"], flush=True)
    assert runs
    return dict(history=family, views=list(w.VIEWS), sql=list(ref.sql.SQL), math=list(MATH_COLUMNS),
                parent=e.localpath(parent), preflight={k: e.localpath(v) for k, v in checks.items()},
                runs=runs, sources=pins)


def simulation():
    """Use the actual unadapted decisions for all roles to check the zero and supplied gates."""
    stat.test()
    for family in ("sql", "math"):
        prior = load(w.h.FAMILIES[family].OUT/"first.json")
        ref0 = next(x for x in prior["runs"].values() if x["args"][-1] == "base")
        for env in w.b.DOMAINS[family]:
            panel = prior["panels"][env]
            base = np.asarray(ref0["outcomes"][env])
            same = np.broadcast_to(base, (2, 3, 3, *base.shape))
            outcome = stat.evaluate(env, panel, same, base, 1000)
            for case in outcome["populations"].values():
                for k, v in case.get("estimates", {}).items():
                    if k.startswith("change.") or k in ("position", "strict_position", "aligned", "reverse"):
                        assert v["mean"] == 0. and v["interval"] in ([0., 0.], None)
            assert outcome["routes"]["switch_minus_base"]["mean"] == 0
            print(env, {k: v["n"] for k, v in outcome["populations"].items()}, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        simulation()
    else:
        family, name = sys.argv[1:3]
        doc = certify(family, sys.argv[3:])
        stats = stat.analyze(doc)
        if name == "all":
            assert stats["passed"] is not None
        freeze(w.OUT/(family+"_"+name+".json"), dict(**doc, **stats, job=os.environ["SLURM_JOB_ID"]))
