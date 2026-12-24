"""Check all three presentations against assisted and unassisted reference jobs."""
from pathlib import Path
import os
import sys

import numpy as np

import balance1247 as s
import mix1247 as w
import report1237 as ref
import echo1245 as ec
from bxproof import ROOT, sha, load, freeze, tasks
from mix1247 import e, l, a, arithmetic, hx, t


def collect(family, tags):
    source, prior, offers, ids, _, originals = ref.provenance(family)
    bare = w.w.OUT/(family+"_equal.json")
    direct = load(bare)
    assert direct["history"] == family and direct["sources"][e.localpath(source)] == sha(source)
    files = [Path(__file__), Path(s.__file__), Path(ec.__file__), Path(s.r.__file__), Path(ref.__file__),
             Path(ref.sql.__file__), Path(ref.math.__file__), Path(ref.w.__file__), Path(ref.sql.r.__file__),
             ROOT/"src/bxproof.py", ROOT/"src/intervals1168.py", source, bare]
    math = family == "math"
    envs = w.w.DOMAINS[family]
    if math:
        original = ec.OUT/"math_equal.json"
        certificate = original.with_name("math_equal_checked.json")
        files += [original, certificate]
        anchor = load(original)
        assert anchor["sources"][e.localpath(bare)] == sha(bare) and sha(original) == load(certificate)["report"]
        column = anchor["columns"].index("echo")
        echoes = {row["model"]: {k: [v[column] for v in x] for k, x in row["flags"].items()}
                  for row in anchor["runs"].values() if row["role"] == "base"}
        questions = arithmetic.m.resources()[1]
    else:
        # The echo count is defined for arithmetic only.
        echoes = {m: {k: [0]*len(ids[k]) for k in envs} for m in t.MODELS}
    runs, vocab, seen, pinned = {}, {}, set(), None
    for item in tasks(tags, "mix1247"):
        m, seed, history, policy = w.parse(item["args"])
        if history != family:
            continue
        identity = (m, seed, policy)
        assert identity not in seen
        seen.add(identity)
        runner = w.engine(m, history)
        info, meta, grades = runner.verified(item)
        if pinned is None:
            pinned = info["pins"]
        assert pinned == info["pins"] and info["device"] == originals[m]["device"]
        if m not in vocab:
            vocab[m] = l.c.get_tokenizer(m)
        tk = vocab[m]
        node = w.OUT/item["job"]
        flags = {}
        for env in envs:
            base = originals[m]
            part = dict(info["population"][env])
            bare_ids = part.pop("plain")
            assert part == base["population"][env] and part["retained"] == bare_ids["retained"]
            assert part["eligible"] == bare_ids["eligible"] == len(ids[env]) == part["n"]
            panel = prior["panels"][env]
            labels = {}
            for name in w.VIEWS:
                label = env+"_"+name
                metric = info["metrics"][label]
                kind = "prompts" if math else "inputs"
                reference = w.w.solver(family, m) if name == "none" else base
                assert metric[kind] == reference["score"][label][kind]
                seqs = a.read(node/(label+".jsonl.gz"))
                assert len(seqs) == len(ids[env]) == metric["n"] and sum(map(len, seqs)) == metric["out"]
                if math:
                    text = arithmetic.decode(tk, seqs)
                    assert hx(text) == metric["responses"]
                    replies = [(v, l.stopped(tk, y), len(y)) for v, y in zip(text, seqs, strict=True)]
                    values = runner.math_grades(env, ids[env], replies)
                    assert values == grades[env][name]
                    if name == "none":
                        audit = [ec.labels(q, v, stopped) for q, (v, stopped, _) in
                                 zip(questions[env], replies, strict=True)]
                        echo = [v[ec.COLUMNS.index("echo")] for v in audit]
                else:
                    values = ref.unpack_sql(env, panel, dict(enumerate(seqs)), grades[env][name],
                                            ids[env], offers[env], tk, metric)
                labels[name] = np.array(values)
            columns = [9, 4, 5, 8] if math else [0, 4, 3, 6]
            solo = labels["none"][:, columns]
            if math:
                np.testing.assert_array_equal(solo, np.asarray(audit)[:, :4])
            else:
                echo = [0]*len(solo)
            combined = np.stack([labels[v] for v in t.ORDERS], 1)
            assert combined.shape == (len(solo), 2, 12 if math else 8)
            flags[env] = dict(plain=solo.tolist(), aided=combined.tolist(), echo=echo)
        bill = load(node/"bill.json")
        assert all(bill[k] == value for k, value in info["training"]["bill"].items())
        runs[item["job"]] = dict(meta, padded=bill["padded"], outcomes=flags)
        print("verified", identity, info["job"], bill["padded"], flush=True)
    assert runs
    return dict(history=family, views=list(w.VIEWS), runs=runs, base_echo=echoes,
                prior=e.localpath(source), bare=e.localpath(bare), sources={**pinned,
                **{e.localpath(k): sha(k) for k in files}})


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        assert w.CREDIT == s.ARM
        s.test()
    else:
        family, name = sys.argv[1:3]
        data = collect(family, sys.argv[3:])
        stats = s.analyze(data)
        freeze(w.OUT/(family+"_"+name+".json"), dict(**data, **stats, job=os.environ["SLURM_JOB_ID"]))
