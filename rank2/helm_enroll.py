"""Outcome-blind HELM NQ enrollment and judge-input banks.

All positions in panel.ids refer to the original staging order. Retained aligned
arrays have one entry per retained item. No labels enter this module. See
prereg/rank2_helm_enrollment.md for linkage, the derangement and inference.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re

from rank2 import helm_stage as stage

ROOT = stage.ROOT
BASE = ROOT/".bench/rank2"
EVID = ROOT/"rank2/evidence"
MANIFEST = EVID/"helm_enroll.json"
PLAN = ROOT/"prereg/rank2_helm_design.md"
PROTOCOL = ROOT/"prereg/rank2_helm_enrollment.md"
PLAN_SHA = "fad3c1530be7ff20345eaacae1bffae8827d9e4ffd1950148a4be8bc0d1c858c"
SALT = "rank2-helm-nq-history-1"
SUITES = ["cq", "ce", "cw", "oq", "oe"]
MODELS = stage.MODELS
N = len(MODELS)


def key(tag, values):
    return stage.digest(stage.canonical([tag, values]))


class Components:
    def __init__(self, n):
        self.p = list(range(n))

    def root(self, k):
        while k != self.p[k]:
            self.p[k] = self.p[self.p[k]]
            k = self.p[k]
        return k

    def union(self, i, j):
        x, y = self.root(i), self.root(j)
        self.p[max(x, y)] = min(x, y)

    def link_equal(self, strings):
        first = {}
        for i, text in enumerate(strings):
            self.union(i, first.setdefault(text, i))

    def names(self, tag, hashes):
        members = defaultdict(set)
        for i, h in enumerate(hashes):
            members[self.root(i)].add(h)
        labels = {r: key(tag, sorted(ids)) for r, ids in members.items()}
        return [labels[self.root(i)] for i in range(len(hashes))]


def words(s):
    return tuple(re.findall(r"\w+", stage.norm(s)))


def shingles(tokens, k):
    return {tokens[i:i+k] for i in range(len(tokens)-k+1)}


class Screen:
    """Inverted index over NQ only. A prior item is never a graph bridge."""
    def __init__(self, text, k=3, minimum=4, threshold=85):
        self.k, self.minimum, self.threshold = k, minimum, threshold
        self.grams, self.postings = [], defaultdict(list)
        self.identical = defaultdict(list)
        self.hashes = defaultdict(set)
        for i, s in enumerate(text):
            self.hashes[stage.identifier(s)].add(i)
            tok = words(s)
            if tok:
                self.identical[tok].append(i)
            g = shingles(tok, k)
            self.grams.append(g)
            if len(g) >= minimum:
                for gram in g:
                    self.postings[gram].append(i)

    def similar(self, s):
        t = words(s)
        out = set(self.identical.get(t, ()))
        grams = shingles(t, self.k)
        if len(grams) >= self.minimum:
            counts = Counter(i for g in grams for i in self.postings.get(g, ()))
            out.update(i for i, n in counts.items()
                       if n*100 >= self.threshold*min(len(grams), len(self.grams[i])))
        return out

    def previous(self, texts):
        seen, blocked, close = set(), set(), set()
        for s in texts:
            if not s or not s.strip():
                continue
            h = stage.identifier(s)
            if h in seen:
                continue
            seen.add(h)
            blocked.update(self.hashes.get(h, ()))
            close.update(self.similar(s))
        assert seen
        close -= blocked
        return blocked, close, dict(unique=len(seen), exact=len(blocked), near=len(close),
                                    fingerprint=key("prior", sorted(seen)))

    def connect(self, text, graph):
        # Count pair edges before transitive closure.
        duplicate = similar = 0
        for i, s in enumerate(text):
            identical = self.hashes[stage.identifier(s)]
            for j in sorted(identical | self.similar(s)):
                if j < i:
                    graph.union(i, j)
                    if j in identical:
                        duplicate += 1
                    else:
                        similar += 1
        return dict(exact_pairs=duplicate, near_pairs=similar)


def prior_texts():
    """Earlier bank inputs only. Original LLMRouterBench records are projected
    onto prompt and origin_query even for rows discarded before scoring.
    """
    import pyarrow.parquet as pq
    from rank2.acquire import sha, PRIVATE
    from rank2.rbench_bank import check_manifest, EVID as rbench_files, entries, SUITES as rb_tasks
    from rank2.mist_stage import PROMPTS, checked_digest, FILES, records
    from rank2.w26_stage import DATA, SOURCES, dataset
    from rank2.mt_enroll import CHECK, path as mt_path
    from rank2.generator_screen import ppe_prompts

    def project(p, fields):
        def keep(obj):
            return {k: v for k, v in obj.items() if k in fields}
        ignore = lambda _: None
        return json.loads(p.read_bytes(), parse_int=ignore, parse_float=ignore,
                          parse_constant=ignore, object_hook=keep)

    def routing():
        bank = check_manifest()
        z = json.loads(rbench_files.read_text())
        for task in rb_tasks:
            paths = entries(task)
            for model in bank["suites"][task]["systems"]:
                name = paths[model]
                p = BASE/z["job"]/name
                meta = z["files"][name]
                assert sha(p) == meta["sha"]
                items = project(p, {"records", "origin_query", "prompt"})["records"]
                assert len(items) == meta["n"]
                for r in items:
                    yield r.get("origin_query")
                    yield r.get("prompt")

    def mist():
        cache = BASE/"mist25"
        z = json.loads((EVID/"mist_enroll.json").read_text())
        assert z["header"]["index"] == sha(cache/"index.json")
        checked_digest(cache/PROMPTS, *FILES[PROMPTS])
        prompt = {r["taskid"]: r["prompt"] for r in records(cache/PROMPTS)}
        for rows in json.loads((cache/"index.json").read_text()).values():
            for k in sorted({r["blind_id"] for r in rows}):
                yield prompt[k]

    def wmt26():
        f = "wmt26-grand.parquet"
        assert sha(DATA/f) == SOURCES[f][1]
        for _, x in dataset(pq.ParquetFile(DATA/f), ["item_id", "src"]):
            yield x["src"]

    def historical_mt():
        for panel in CHECK["panels"]:
            year, name = panel.split("/")
            p = mt_path(f'{year}/sources/{name.split(".")[0]}.txt')
            with p.open(encoding="utf-8") as fp:
                yield from fp

    def ace():
        for name, rec in json.loads((EVID/"bank.json").read_text()).items():
            p = BASE/"bank"/name
            assert sha(p) == rec["sha256"]
            with p.open(encoding="utf-8") as fp:
                for line in fp:
                    yield json.loads(line)[0]

    def projected(group, field, file=None):
        entries0 = json.loads((EVID/(group+"_inputs.json")).read_text())["files"]
        rec, = [v for v in entries0 if file is None or v["file"] == file]
        path = PRIVATE/group/rec["file"]
        assert sha(path) == rec["sha256"]
        if file:
            with path.open(encoding="utf-8") as fp:
                for line in fp:
                    yield json.loads(line, parse_int=str, parse_float=str, parse_constant=str)[field]
        else:
            yield from pq.read_table(path, columns=[field], use_threads=False)[field].to_pylist()

    return dict(rbench=routing(), mist=mist(), w26=wmt26(), mt=historical_mt(),
                ace=ace(), rb2=projected("rbsource", "prompt"), ppe=ppe_prompts(),
                quant=projected("quant", "question", "data/items.jsonl"))


def allocate(groups):
    unique = sorted(set(groups), key=lambda g: (key(SALT, g), g))
    history = set(unique[:(len(unique)+1)//3])
    return [g in history for g in groups]


def decompose(questions, passages, complete, prior):
    assert len(questions) == len(passages) == len(complete)
    graph = Components(len(questions))
    q = Screen(questions)
    p = Screen(passages, k=5, minimum=11, threshold=90)
    qlinks = q.connect(questions, graph)
    plinks = p.connect(passages, graph)
    all_groups = graph.names("helm-question-component", list(map(stage.identifier, questions)))
    exclude, flagged, reports = set(), set(), {}
    for name, texts in prior.items():
        exact, near, reports[name] = q.previous(texts)
        print('screened', name, reports[name]['unique'], flush=True)
        exclude.update(exact)
        flagged.update(near)
    indices = [i for i, ok in enumerate(complete) if ok and i not in exclude]
    groups = [all_groups[i] for i in indices]
    sel = allocate(groups)
    summary = dict(sources=reports, question_edges=qlinks, passage_edges=plinks,
        staged=len(complete), incomplete=complete.count(False), prior_exact=len(exclude),
        exact_and_incomplete=sum(not complete[i] for i in exclude),
        prior_near_retained=sum(i in flagged for i in indices),
        retained=len(indices), components=len(set(groups)),
        descriptive_only=len(set(groups)) < 600)
    return dict(indices=indices, groups=groups, select=sel,
                near_prior=[i in flagged for i in indices]), summary


def derange(items, groups, questions, passages):
    """One split. Pair swaps and at most one cycle of length three.

    The split-local content vocabulary, costs and initial order use text alone.
    Historical and held-out donors never meet.
    """
    indices = sorted(items)
    n = len(indices)
    assert n >= 2 and max(Counter(groups[i] for i in indices).values()) <= n//2
    q = {i: set(words(questions[i])) for i in indices}
    p = {i: set(words(passages[i])) for i in indices}
    df = Counter(x for i in indices for x in q[i] | p[i])
    rare = {x for x, count in df.items() if count*20 <= n and
            (len(x) >= 4 or (x.isdigit() and len(x) >= 3))}
    q = {i: q[i] & rare for i in indices}
    p = {i: p[i] & rare for i in indices}
    length = {i: max(1, len(words(passages[i]))) for i in indices}

    def ratio(i, j):
        return max(length[i], length[j])/min(length[i], length[j])

    def collision(i, j):
        return bool(q[i] & (q[j] | p[j]) or q[j] & p[i])

    costs = {}
    inf = 10**10
    def cost(i, j):
        if groups[i] == groups[j]:
            return inf
        k = (min(i, j), max(i, j))
        if k not in costs:
            costs[k] = (round(10000*math.log(ratio(i, j))) + 20000*collision(i, j)
                        + 1000*min(6, len(p[i] & p[j])))
        return costs[k]

    ordered = sorted(indices, key=lambda i: (length[i], i))
    odd = ordered.pop(n//2) if n % 2 else None
    pairs = list(zip(ordered[::2], ordered[1::2]))
    if any(groups[i] == groups[j] for i, j in pairs):
        # Sorting equal groups consecutively then splitting in half ensures
        # distinct groups in every pair when all group sizes are <= n//2.
        x = sorted(ordered, key=lambda i: (groups[i], length[i], i))
        pairs = list(zip(x[:n//2], x[n//2:]))
    for _ in range(6):
        changed = False
        for r, s in combinations(range(len(pairs)), 2):
            a, b = pairs[r]
            c, d = pairs[s]
            present = cost(a, b)+cost(c, d)
            alt, left, right = min((cost(a, c)+cost(b, d), (a, c), (b, d)),
                                   (cost(a, d)+cost(b, c), (a, d), (b, c)))
            if alt < present:
                pairs[r], pairs[s] = left, right
                changed = True
        if not changed:
            break
    result = {}
    if odd is not None:
        best, pos = min((cost(i, odd)+cost(j, odd), k) for k, (i, j) in enumerate(pairs))
        assert best < inf
        a, b = pairs.pop(pos)
        result.update({a:b, b:odd, odd:a})
    for i, j in pairs:
        result[i], result[j] = j, i
    assert sorted(result.values()) == indices and all(groups[i] != groups[j] for i, j in result.items())
    ratios = sorted(ratio(i, j) for i, j in result.items())
    return result, dict(pairs=len(pairs), triples=int(odd is not None),
        rare_question_intersection=sum(bool(q[i] & (q[j] | p[j])) for i, j in result.items()),
        rare_passage_intersection=sum(bool(p[i] & p[j]) for i, j in result.items()),
        length_ratio={str(k): ratios[round(k*(len(ratios)-1)/100)] for k in (50, 90, 95, 100)})


def donor_components(indices, groups, donors):
    g = Components(len(indices))
    pos = {x:i for i, x in enumerate(indices)}
    g.link_equal(groups)
    for i, j in enumerate(donors):
        g.union(i, pos[j])
    return g.names("helm-wrong-component", groups)


def validate(ids):
    indices, groups = ids["indices"], ids["groups"]
    select, donors = ids["select"], ids["distractor"]
    wrong = ids["wrong_groups"]
    assert indices and all(len(x) == len(indices) for x in ids.values())
    assert all(type(i) is int and i >= 0 for i in indices + donors)
    assert all(type(x) is bool for x in select + ids["near_prior"])
    assert sorted(set(indices)) == indices == sorted(donors)
    assert select == allocate(groups)
    assert wrong == donor_components(indices, groups, donors)
    for links in [groups, wrong]:
        assert {g for g,s in zip(links, select) if s}.isdisjoint(
               {g for g,s in zip(links, select) if not s})
    for labels in [ids["questions"], ids["passages"]]:
        first = {}
        for h, g in zip(labels, groups):
            assert first.setdefault(h, g) == g
    pos = {x:i for i, x in enumerate(indices)}
    step = dict(zip(indices, donors))
    for i, j in zip(indices, donors):
        assert groups[pos[i]] != groups[pos[j]]
        assert step[j] == i or step[step[j]] == i
    for s in [True, False]:
        side = [x for x, t in zip(indices, select) if t == s]
        assert len(side) >= 2 and sum(step[step[x]] != x for x in side) == 3*(len(side)%2)


def assign(ids, questions, passages):
    indices, select = ids["indices"], ids["select"]
    g = dict(zip(indices, ids["groups"]))
    donors, stats = {}, {}
    for flag, side in [(True, "history"), (False, "assessment")]:
        items = [i for i, s in zip(indices, select) if s == flag]
        choices, meta = derange(items, g, questions, passages)
        donors.update(choices)
        stats[side] = meta
    ids["questions"] = [stage.identifier(questions[i]) for i in indices]
    ids["passages"] = [stage.identifier(passages[i]) for i in indices]
    ids["distractor"] = [donors[i] for i in indices]
    ids["wrong_groups"] = donor_components(indices, ids["groups"], ids["distractor"])
    validate(ids)
    for flag, side in [(True, "history"), (False, "assessment")]:
        stats[side]["rows"] = select.count(flag)
        for k in ("groups", "wrong_groups"):
            counts = Counter(h for h,s in zip(ids[k], select) if s == flag)
            stats[side][k] = len(counts)
            stats[side]["largest_"+k] = max(counts.values())
    return stats


def prompt(q, p=None):
    head = stage.INSTRUCTION
    if p is not None:
        head += "\n\nPassage: " + p
    return head + "\n\nQuestion: " + q


def unpack(links, banks):
    """Recover text by slicing the exact suffix. A question may contain delimiters."""
    questions, passages = [], []
    n = len(links["ids"])
    assert N == 31 and all(len(v) == n for v in banks.values())
    assert sorted(set(links["ids"])) == links["ids"]
    for i in range(n):
        closed, opened = [banks[k][i][0] for k in ("c", "o")]
        q = closed[len(prompt("")):]
        suffix = "\n\nQuestion: " + q
        p = opened[len(stage.INSTRUCTION+"\n\nPassage: "):-len(suffix)]
        assert closed == prompt(q) and opened == prompt(q, p)
        assert stage.identifier(q) == links["groups"][i]
        assert stage.identifier(p) == links["passages"][i]
        for rows in banks.values():
            a = rows[i][1]
            assert len(rows[i]) == 2 and type(a) is list and len(a) == N
            assert all(type(v) is str for v in a)
        questions.append(q)
        passages.append(p)
    return questions, passages


def read_banks():
    meta = stage.check_manifest()
    masks, banks = {}, {}
    for k, mode in zip("co", stage.MODES):
        x = stage.ids(mode)
        assert x["complete"] == [all(r) for r in x["valid"]]
        assert all(len(r) == N for r in x["valid"])
        masks[k] = x
        with (stage.BASE/(mode+".jsonl")).open(encoding="utf-8") as fp:
            banks[k] = [json.loads(line) for line in fp]
    links = {k: masks["c"][k] for k in ("ids", "groups", "passages")}
    assert all(v == masks["o"][k] and len(v) == 1000 for k,v in links.items())
    assert stage.digest(stage.canonical(links)) == meta["link_sha"]
    complete = [a and b for a,b in zip(masks["c"]["complete"], masks["o"]["complete"])]
    assert sum(complete) == meta["complete_both"]
    questions, passages = unpack(links, banks)
    return questions, passages, complete, masks, banks


def make_rows(slug, ids, questions, passages, banks):
    assert slug in SUITES
    for i, j in zip(ids["indices"], ids["distractor"]):
        passage = None if slug[1] == "q" else passages[j if slug == "cw" else i]
        yield [prompt(questions[i], passage), banks[slug[0]][i][1]]


def inputs(root, ids, questions, passages, banks):
    validate(ids)
    path = root/"panel.ids"
    stage.write(path, stage.canonical(ids))
    suites = {}
    n = len(ids["indices"])
    for slug in SUITES:
        rows = make_rows(slug, ids, questions, passages, banks)
        buf = b"".join(json.dumps(r, ensure_ascii=False).encode()+b"\n" for r in rows)
        assert buf.count(b"\n") == n
        stage.write(root/(slug+".jsonl"), buf)
        suites[slug] = dict(suite=slug, rows=n, slots=n*N, systems=MODELS, sha=stage.digest(buf))
    return stage.sha(path), suites


def header():
    assert __debug__ and stage.sha(PLAN) == PLAN_SHA
    stage.check_manifest()
    previous = ["rbench_stage", "rbench_bank", "mist_enroll", "mt_secondary",
                "bank", "rbsource_inputs", "quant_inputs"]
    return dict(plan=PLAN_SHA, protocol=stage.sha(PROTOCOL), code=stage.sha(__file__),
                stage=stage.sha(stage.MANIFEST), salt=SALT,
                prior={p: stage.sha(EVID/(p+".json")) for p in previous})


def enrollment(path=MANIFEST):
    """Verify promoted metadata, private assignment and every scoring bank."""
    if not __debug__:
        raise RuntimeError("Run without -O")
    z = json.loads(Path(path).read_bytes())
    assert z["header"] == header() and z["job"].isdigit()
    root = BASE/z["job"]
    f = root/"panel.ids"
    assert stage.sha(f) == z["mapping"]
    ids = json.loads(f.read_bytes())
    validate(ids)
    n = len(ids["indices"])
    assert n == z["screen"]["retained"] and ids["indices"][-1] < 1000
    assert len(set(ids["groups"])) == z["screen"]["components"]
    assert z["screen"]["descriptive_only"] == (len(set(ids["groups"])) < 600)
    assert list(z["suites"]) == SUITES
    for k, s in z["suites"].items():
        assert s["suite"] == k and s["rows"] == n and s["slots"] == n*N
        assert s["systems"] == MODELS and s["sha"] == stage.sha(root/(k+".jsonl"))
    return z, ids


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    root = Path(os.environ["RANK_PRIVATE"])
    assert job.isdigit() and root.resolve() == (BASE/job).resolve()
    meta = header()
    q, p, complete, masks, banks = read_banks()
    ids, screen = decompose(q, p, complete, prior_texts())
    split = assign(ids, q, p)
    coverage = {}
    for k, x in masks.items():
        keep = ids["indices"]
        coverage[k] = dict(
            blank=sum(sum(x["blank"][i]) for i in keep),
            missing_input=sum(x["contains_input"][i].count(False) for i in keep),
            shared_request=sum(len(set(x["request_sha"][i])) == 1 for i in keep))
    mapping, suites = inputs(root, ids, q, p, banks)
    result = dict(job=job, header=meta, mapping=mapping, suites=suites, screen=screen,
                  split=split, coverage=coverage, instruction=stage.INSTRUCTION)
    out = root/MANIFEST.name
    stage.write(out, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    assert enrollment(out) == (result, ids)
    print("PASS", screen["retained"], screen["components"], "descriptive_only", screen["descriptive_only"])


def synthetic():
    if not __debug__:
        raise RuntimeError("Run without -O")
    n = 41
    q = ["Synthetic query "+str(i) for i in range(n)]
    p = ["Fictional subject "+str(i)+"\nΩ"*int(1+i%6) for i in range(n)]
    q[5] = q[4]+"?"
    p[6] = p[5]
    q[8] = "Test\n\nQuestion: embedded"
    p[8] += "\n\nQuestion: delimiter"
    q[9] = "six different consecutive words in total"
    links = dict(ids=[f"row{i:02d}" for i in range(n)], groups=list(map(stage.identifier, q)),
                 passages=list(map(stage.identifier, p)))
    banks = {k:[[prompt(q[i], p[i] if k=="o" else None),
                 [""]+[f"{k}:{i}:{r}\n  " for r in range(1,N)]] for i in range(n)] for k in "co"}
    assert unpack(links, banks) == (q,p)
    complete = [False]+[True]*(n-1)
    prior = ["  SYNTHETIC   QUERY １ ", q[2]+".", "prefix "+q[9]+" suffix"]
    ids, summary = decompose(q, p, complete, {"synthetic":prior})
    assert ids["indices"] == list(range(2,n)) and summary["prior_near_retained"] == 2
    assert summary["descriptive_only"] and len(set(ids["groups"][2:5])) == 1
    assert summary["components"] == n-4 and ids["select"].count(True) >= (n-3)//3
    first = assign(ids, q, p)
    assert sum(x["triples"] for x in first.values()) == 1
    copy, _ = decompose(q, p, complete, {"synthetic":reversed(prior)})
    assert assign(copy,q,p) == first and ids == copy
    for s in SUITES:
        for k, (txt, ans) in enumerate(make_rows(s,ids,q,p,banks)):
            i = ids["indices"][k]
            assert ans == banks[s[0]][i][1] and ans[0] == ""
            if s == "cw":
                assert txt == prompt(q[i], p[ids["distractor"][k]])
                assert txt != banks["o"][i][0]
            else:
                assert txt == banks["c" if s[1] == "q" else "o"][i][0]
    for field, value in [("distractor",ids["indices"][0]), ("wrong_groups","broken"),
                         ("select",not ids["select"][0])]:
        bad = json.loads(stage.canonical(ids))
        bad[field][0] = value
        try:
            validate(bad)
        except AssertionError:
            pass
        else:
            raise AssertionError(field+" corruption accepted")
    print("synthetic PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    synthetic() if parser.parse_args().self_test else main()
