"""Test whether extra token budget, draft headers and answer instructions change compliance."""
from pathlib import Path
import os
import sys

import numpy as np

from bxproof import ROOT, load, sha, freeze, tasks
import report1224 as ref
import context1243 as stat
import form1243 as w
from form1243 import hx, a, e


def prefixes(env, ids, previous, name, cutoff):
    previous_job = previous["job"]
    path = w.base.OUT/previous_job
    assert sha(path/"checked.json") == previous["check"]
    record = load(path/"checked.json")
    label = env+"_"+name+".jsonl.gz"
    assert sha(path/label) == record["digests"][label]
    original = a.read(path/label)
    older = [original[i] for i in ids]
    changed = [j for j, (p, q) in enumerate(zip(older, cutoff, strict=True)) if p != q]
    return dict(n=len(ids), changed=len(changed), agree=sum(j < w.HALF for j in changed),
                disagreement=sum(j >= w.HALF for j in changed), parent=previous_job)


def certify(tags):
    panels, drafts = ref.membership(w.p.engine())
    anchors = ref.training_anchors(tags)
    engine = w.engine()
    path = w.base.OUT/"sql.json"
    reference = load(path)
    assert reference["panels"] == panels and reference["drafts"] == drafts
    linked = {tuple(r["args"]): r for r in reference["runs"].values()}
    vocabs = {}
    stored, by, common = {}, {}, {}
    bank = w.p.engine().bank()
    for env, panel in panels.items():
        ids, pairs, totals = w.selected(env, bank[env])
        selected = {k: [panel[k][i] for i in ids] for k in ("same", "correct", "groups", "present")}
        by[env] = dict(indices=ids, totals=totals, pairs=hx(pairs), **selected)
    for q in tasks(tags, "form1243"):
        info, meta, grades = engine.verified(q)
        model, seed, family, role = key = w.parse(q["args"])
        if role == "base":
            assert info["training"] is None and info["state"]["before"] == info["state"]["after"]
            refs = []
        else:
            old_fit, refs = anchors[key]
            assert info["state"] == old_fit["state"] and info["training"] == old_fit["training"]
            assert info["digests"]["bill.json"] == old_fit["bill"]
        if seed == 119301:
            assert info["state"]["before"] == drafts["details"][model]["weights"]["before"]
        for name, value in ((seed, info["state"]["before"]), ("device", info["device"]),
                            ("displays", info["population"])):
            assert common.setdefault((model, name), value) == value
        if model not in vocabs:
            vocabs[model] = w.l.c.get_tokenizer(model)
        tk = vocabs[model]
        job = q["job"]
        node = w.OUT/job
        match = linked.get(tuple(q["args"]))
        checks = {}
        for env, pop in by.items():
            actual = info["population"][env]
            ids = pop["indices"]
            assert ids == actual["retained"] and actual["pairs"] == pop["pairs"]
            assert actual["totals"] == pop["totals"]
            plain = {}
            for name in w.VIEWS:
                label = env+"_"+name
                scores = info["metrics"][label]
                seqs = a.read(node/(label+".jsonl.gz"))
                short = [v[:w.base.CAP] for v in seqs]
                assert sum(map(len, seqs)) == scores["out"] and len(seqs) == scores["n"] == len(ids)
                assert hx(short) == scores["prefix"] and scores["prompts"] == actual["prompts"][name]
                raw = stat.flags(grades[env][name])
                np.testing.assert_array_equal(raw[:, 9], list(map(len, seqs)))
                np.testing.assert_array_equal(raw[:, 8], [w.l.stopped(tk, y) for y in seqs])
                if name in w.ORDERS and match is not None:
                    assert info["state"] == match["weights"]
                    checks[label] = prefixes(env, ids, match, name, short)
                plain[name] = seqs[:w.HALF]
            for prefix in ("", "direct", "other"):
                assert plain[prefix+"oq"] == plain[prefix+"qo"]
        assert job not in stored
        stored[job] = dict(meta, outcomes=grades, anchor=refs, repeated=checks)
        print("verified", job, key, "mismatches", sum(v["changed"] for v in checks.values()), flush=True)
    assert stored
    files = [Path(__file__), Path(ref.__file__), Path(stat.__file__), path, ROOT/"src/intervals1168.py",
             ROOT/"src/bxproof.py", Path(w.__file__), Path(w.base.__file__)]
    return dict(fields=list(w.FIELDS), panels=by, runs=stored, sources={e.localpath(k): sha(k) for k in files})


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        assert stat.FIELDS == w.FIELDS
        w.rules()
        stat.test()
    else:
        doc = certify(sys.argv[2:])
        stats = stat.analyze(doc)
        freeze(w.OUT/(sys.argv[1]+".json"), dict(**doc, **stats, job=os.environ["SLURM_JOB_ID"]))
