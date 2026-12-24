"""Readability and continuation diagnosis of unchanged 1229/1236 outcomes. No private text exported."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import sys

import numpy as np

from bxproof import ROOT, freeze, tasks, sha, load
import report1229 as report
import free1229 as w
import textfree1236 as words
from free1229 import a, l, c, d, hx, e

OUT = ROOT/"results/program/1242"
PLAN = ROOT/"notes/1242_pre.md"
TERMS = set("select with from where and answer option choice the i to we this in a an it let based here so since first both".split())
ALPHA = re.compile(r"[a-zA-Z]+")
SQL = re.compile(r"^\s*(?:select\b|with\b|\x60{3}\s*sql\b)", re.I)
LEAD = re.compile(r'^[\s\[\(\{\*_\~\'"\x60]*([A-J])\b')
LETTER = re.compile(r"\b([A-J])\b")
EXTRA = ("sql", "lead", "anyletter", "repeat", "line", "empty", "think")
WORKERS = {1229: (w, "free1229"), 1236: (words, "textfree1236")}


def features(text, ids, k):
    body = text.strip()
    word = ALPHA.match(body)
    if not body:
        head = "_empty"
    elif word:
        start = word[0]
        if start in w.p.OPTIONS[:k]:
            head = "_letter"
        else:
            head = start.lower() if start.lower() in TERMS else "_other"
    elif body[0].isdigit():
        head = "_digit"
    elif body[0].isalnum():
        head = "_other"
    else:
        head = "_punctuation"
    lead = LEAD.match(body)
    legal = w.p.OPTIONS[:k]
    row = [SQL.match(body) is not None, bool(lead and lead[1] in legal),
           any(x in legal for x in LETTER.findall(body)), max(Counter(ids).values()) >= 6,
           "\n" in text, not body, bool(re.search(r"</?think>", text, re.I))]
    return head, list(map(int, row))


def collect(study, parent):
    module, worker = WORKERS[study]
    engine = module.engine()
    tags = sorted({row["tag"] for row in parent["runs"].values()})
    expected = {task["job"]: task for task in tasks(tags, worker)}
    service = w.generator()
    bank, keys, prompts = engine.bank(), c.keys(), c.questions()
    vocab, grid, audit, summary = {}, defaultdict(dict), {}, {}
    for job, run in parent["runs"].items():
        model, seed, history, role = engine.parse(run["args"])
        if role not in ("first", "last"):
            continue
        info, meta, gold = engine.verified(expected[job])
        for key in ("check", "scores", "score", "weights", "args", "seed", "model"):
            assert meta[key] == run[key]
        assert seed == run["seed"] and job == run["job"]
        if model not in vocab:
            a.setup(model)
            vocab[model] = l.c.get_tokenizer(model)
        tk = vocab[model]
        audit[job] = dict(check=run["check"], scores=run["scores"])
        summary[job] = {}
        for env in d.N:
            proposals = np.asarray([bank[env][m] for m in d.MODELS], int).T
            truth = np.asarray(keys[env], int)
            labels = proposals == truth[:, None]
            panel = parent["panels"][env]
            assert np.array_equal(labels, panel["correct"])
            assert np.all(proposals >= 0) and np.all(panel["present"])
            rows, tapes = [], []
            histogram = {k: Counter() for k in ("all", "valid", "invalid", "cut")}
            for name in d.PLAIN:
                key = env+"_"+name
                seq = a.read(module.OUT/job/(key+".jsonl.gz"))
                tapes.append(seq)
                texts = service.decode(tk, seq)
                assert hx(texts) == run["score"][key]["responses"]
                extras = []
                stream = zip(texts, seq, proposals, prompts[env], truth, gold[env][name], strict=True)
                for text, ids, pair, q, target, marks in stream:
                    done = l.stopped(tk, ids)
                    size = len(q["options"])
                    result, literal = w.read(text, size, done)
                    head, items = features(text, ids, size)
                    equal = [result == target, result == pair[0], result == pair[1], result >= 0,
                             result == target and literal, literal, not done, len(ids)]
                    assert marks == [int(x) for x in equal]
                    histogram["all"][head] += 1
                    histogram["valid" if marks[3] else "invalid"][head] += 1
                    if marks[6]:
                        histogram["cut"][head] += 1
                    extras.append(items)
                rows.append(np.column_stack((gold[env][name], extras)))
            array = np.stack(rows, axis=1)
            assert np.array_equal(array[..., :8], report.expand(run["outcomes"][env]))
            same = proposals[:, 0] == proposals[:, 1]
            identical = np.asarray([i == j for i, j in zip(*tapes, strict=True)])
            y = array.reshape(-1, array.shape[-1])
            stats = {}
            for status, group in (("all", y), ("valid", y[y[:, 3] == 1]), ("invalid", y[y[:, 3] == 0]),
                                  ("cut", y[y[:, 6] == 1]), ("ended", y[y[:, 6] == 0])):
                stats[status] = dict(n=len(group), counts=dict(zip(EXTRA, group[:, 8:].sum(0).tolist(), strict=True)),
                                     tokens=int(group[:, 7].sum()))
                if status in histogram:
                    assert sum(histogram[status].values()) == len(group)
                    stats[status]["starts"] = dict(histogram[status])
            summary[job][env] = dict(features=stats, same=int(same.sum()),
                                     differ=int((same & ~identical).sum()))
            k = env, model, history, role
            assert seed not in grid[k]
            grid[k][seed] = (array, same)
            print("reconstructed", job, env, role, "identical inputs", summary[job][env]["same"],
                  "output differences", summary[job][env]["differ"], flush=True)
    return grid, audit, summary


def intervals(columns, groups, rep=10000):
    """Cluster sums and multinomial draws in small chunks, shared over every contrast."""
    labels, ids = np.unique(groups, return_inverse=True)
    g = len(labels)
    matrix = np.stack(list(columns.values())).astype(float)
    nc, ns, nx = matrix.shape
    assert g > 1 and len(ids) == nx
    rng = np.random.default_rng(1242)
    counts = np.bincount(ids)
    compressed = np.column_stack([np.bincount(ids, weights=row) for row in matrix.reshape(-1, nx)])
    draws = []
    for i in range(0, rep, 384):
        wgt = rng.multinomial(g, np.full(g, 1/g), size=min(384, rep-i))
        means = (wgt@compressed)/(wgt@counts)[:, None]
        draws.append(means.reshape(-1, nc, ns))
    samples = np.concatenate(draws)
    seed = rng.multinomial(ns, np.full(ns, 1/ns), size=rep)
    effects = (samples*seed[:, None, :]).mean(2)
    bounds = np.percentile(100*effects, (2.5, 97.5), axis=0)
    fixed = np.percentile(100*samples.mean(2), (2.5, 97.5), axis=0)
    return {k: dict(mean=float(100*matrix[j].mean()), by_seed=(100*matrix[j].mean(1)).tolist(),
                    interval=bounds[:, j].tolist(), fixed_seeds=fixed[:, j].tolist())
            for j, k in enumerate(columns)}


def differences(x, y, sign):
    same_shape = x.shape == y.shape
    assert same_shape and x.ndim == 4 and x.shape[2:] == (2, 8+len(EXTRA))
    a, b = x[..., 0], y[..., 0]
    va, vb = x[..., 3].astype(bool), y[..., 3].astype(bool)
    signed = lambda z: (z[..., 0]-z[..., 1])*sign[None, :]
    first, last = signed(a), signed(b)
    delta = (first-last)/2
    both, either = va.all(2), vb.all(2)
    aligned, opposite = (first == 1) & (last == -1), (first == -1) & (last == 1)
    effects = dict(D=delta, aligned=aligned & both & either, opposite=opposite & both & either)
    all_items = {k: (x[..., j]-y[..., j]).mean(2) for j, k in (
        (0, "accuracy"), (3, "valid"), (4, "strict"), (6, "cut"), (8, "sql"), (9, "lead"),
        (10, "anyletter"), (11, "repeat"), (12, "line"), (13, "empty"), (14, "think"))}
    for j, name in enumerate(("first", "last")):
        z = (x, y)[j]
        for pos, feature in ((0, "accuracy"), (3, "valid"), (6, "cut"), (8, "sql")):
            all_items[name+"."+feature] = z[..., pos].mean(2)
    bins = ("both", "first", "last", "neither")
    for ix, name in enumerate(bins):
        use = (both == (ix in [0, 1])) & (either == (ix in [0, 2]))
        each = (va == (ix in [0, 1])) & (vb == (ix in [0, 2]))
        effects["share."+name] = use
        effects["effect."+name] = delta*use
        all_items["share."+name] = each.mean(2)
        all_items["effect."+name] = ((a-b)*each).mean(2)
    for block, field in ((effects, "D"), (all_items, "accuracy")):
        assert np.all(sum(block["share."+j].astype(float) for j in bins) == 1)
        assert np.array_equal(sum(block["effect."+j] for j in bins), block[field])
    return effects, all_items


def analyze(grid, panels, rep=10000):
    result = {}
    for env, m, family in sorted({k[:3] for k in grid}):
        panel = panels[env]
        labels = np.asarray(panel["groups"])
        gold = np.asarray(panel["correct"], int)
        sign = gold[:, 0]-gold[:, 1]
        conflicts = sign != 0
        assert conflicts.sum() == panel["conflict"]
        seeds = sorted(grid[env, m, family, "first"])
        same, arms = None, []
        for role in ("first", "last"):
            rows = grid[env, m, family, role]
            assert sorted(rows) == seeds
            arms.append(np.stack([rows[s][0] for s in seeds]))
            for s in seeds:
                if same is None:
                    same = rows[s][1]
                assert np.array_equal(same, rows[s][1])
        assert not np.any(same & conflicts) and len(sign) == len(same) == panel["n"]
        effects, full = differences(*arms, sign)
        def grouped(values, subset, units=labels):
            return intervals({k: v[:, subset] for k, v in values.items()}, units[subset], rep)
        counts = dict(all=len(sign), same=int(same.sum()), conflicts=int(conflicts.sum()))
        out = dict(conflicts=grouped(effects, conflicts), all=intervals(full, labels, rep),
                   same=grouped(full, same), counts=counts, seeds=seeds,
                   pairs={k: int(v[:, conflicts].sum()) for k, v in effects.items()
                          if k in ("aligned", "opposite") or k.startswith("share.")})
        if env == "pro":
            subjects = np.asarray(panel["subject"])
            out["by_subject"] = dict(conflicts=grouped(effects, conflicts, subjects),
                                     same=grouped(full, same, subjects), all=intervals(full, subjects, rep))
        key = env+"/"+m+"/"+family
        print(key, "valid difference on identical suggestions", out["same"]["valid"], flush=True)
        result[key] = out
    return result


def main(study, version):
    os.umask(0o077)
    module, _ = WORKERS[study]
    source = module.OUT/(version+".json")
    parent = load(source)
    grid, audit, metrics = collect(study, parent)
    results = analyze(grid, parent["panels"])
    if study == 1229:
        for key, row in results.items():
            old = parent["results"][key]
            for level, term, orig in (("conflicts", "D", "D"), ("all", "accuracy", "success"),
                                      ("all", "valid", "valid")):
                assert abs(row[level][term]["mean"]-old["conflict" if level == "conflicts" else level][orig]["mean"]) < 1e-7
    files = [source, Path(__file__), PLAN, Path(w.__file__), Path(module.__file__), Path(report.__file__),
             ROOT/"src/bxproof.py"]
    freeze(OUT/(str(study)+"_"+version+".json"), dict(results=results, metrics=metrics, audit=audit,
            sources={e.localpath(p): sha(p) for p in files}, job=os.environ["SLURM_JOB_ID"]))


def test():
    from intervals1168 import Paired
    rng = np.random.default_rng(33)
    a, b = rng.integers(0, 2, (2, 3, 17, 2, 15))
    for y in (a, b):
        y[..., 0] *= y[..., 3]
    effect, all_rows = differences(a, b, np.array([-1, 1]*8+[1]))
    groups = list(range(12))+list(range(5))
    for data in (effect, all_rows):
        out = intervals(data, groups, 1000)
        origin = Paired(groups, 3, 1242, 1000)
        for name, value in data.items():
            compare = origin.effect(value)
            for field, val in out[name].items():
                np.testing.assert_allclose(compare[field], val, rtol=0, atol=1e-8)
    assert features("SELECT something", [1, 2], 3)[1][0] == 1
    assert features("**B**", [2], 4)[1][1] == 1
    assert features("BA", [1], 3)[1][2] == 0
    assert features("I", [3], 5)[0] != "_letter"
    assert features("I", [3], 10)[0] == "_letter"
    print("Checked classification, partitions and clustered intervals.")


if __name__ == "__main__":
    test()
    if sys.argv[1] != "test":
        main(int(sys.argv[1]), sys.argv[2])
