"""Mask-only linked articles, saturation screen and matched SQuAD score banks."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

from rank2 import span_stage as s, span_metric as metric, span_shuffle as disrupt
from rank2 import helm_stage as nq, helm_enroll as h, ground_stage as ground
from rank2.acquire import ROOT, sha
from rank2.encode import BASE

MANIFEST = ROOT/"rank2/evidence/span_enroll.json"
SUITES = ["q", "e", "b"]
WIDTH = len(s.SYSTEMS)
SALT = "rank2-span-split-1"


def pins():
    assert __debug__ and WIDTH == 10 and disrupt.SEED == 2026123211 and disrupt.ATTEMPTS == 32
    files = [Path(__file__).resolve(), s.MANIFEST, nq.MANIFEST, ground.MANIFEST,
             *[Path(x.__file__) for x in (s, metric, disrupt, nq, h, ground)],
             ROOT/"prereg/rank2_span_design.md", ROOT/"prereg/rank2_span_enrollment.md"]
    return {str(p.resolve().relative_to(ROOT)): sha(p) for p in files}


def private():
    job = os.environ["SLURM_JOB_ID"]
    d = Path(os.environ["RANK_PRIVATE"])
    assert job.isdigit() and d.resolve() == (BASE/job).resolve()
    assert d.is_dir() and not d.is_symlink() and not d.stat().st_mode & 0o077
    return d


def prior_banks():
    old = h.prior_texts()
    questions, passages, *_ = h.read_banks()
    old["helm"] = questions
    rows = ground.read()
    old["ground"] = [r["question"] for r in rows]
    return old, passages+[p for r in rows for p in r["passages"]]


def partition(groups):
    ordered = sorted(set(groups), key=lambda g: (h.key(SALT, g), g))
    fit = set(ordered[:(len(ordered)+1)//3])
    return [g in fit for g in groups]


def split(rows, prior, previous):
    questions = [r.question for r in rows]
    articles = [r.article for r in rows]
    titles = [nq.identifier(r.title) for r in rows]
    context = [nq.identifier(r.context) for r in rows]
    graph = h.Components(len(rows))
    for ids in (articles, titles, context):
        graph.link_equal(ids)
    links = graph.names("span-article", titles)
    duplicated = set()
    for key in (nq.identifier, h.words):
        used = defaultdict(set)
        for i, text in enumerate(questions):
            used[key(text)].add(i)
        for same in used.values():
            if len({articles[j] for j in same}) > 1:
                duplicated.update(same)
    q = h.Screen(questions)
    excluded, near, checks = set(), set(), {}
    for name, texts in prior.items():
        exact, flag, checks[name] = q.previous(texts)
        excluded.update(exact)
        near.update(flag)
        print("checked", name, checks[name]["unique"], flush=True)
    seen = {nq.identifier(x) for x in previous}
    overlap = {i for i, key in enumerate(context) if key in seen}
    omit = excluded | overlap | duplicated
    keep = sorted(set(range(len(rows)))-omit)
    groups = [links[i] for i in keep]
    full = [all(rows[i].supported) for i in keep]
    ids = dict(indices=keep, groups=groups, full=full, select=partition(groups),
               near=[i in near for i in keep], key=h.key("span-order", [rows[i].id for i in keep]))
    info = dict(raw=len(rows), prior=checks, exact=len(excluded), passage=len(overlap),
                cross_article=len(duplicated), excluded=len(omit), retained=len(keep))
    for name, wanted in [("all", None), ("history", True), ("assess", False)]:
        ix = [j for j, t in enumerate(ids["select"]) if wanted is None or wanted == t]
        counts = Counter(groups[j] for j in ix)
        saturated = Counter(groups[j] for j in ix if full[j])
        info[name] = dict(n=len(ix), groups=len(counts), near=sum(ids["near"][j] for j in ix),
                          largest=max(counts.values(), default=0), full=sum(saturated.values()),
                          full_groups=len(saturated), full_largest=max(saturated.values(), default=0))
    a = info["all"]
    info["exploratory_only"] = a["n"] < 5000 or a["full"] < 1500 or a["full_groups"] < 30
    return ids, info


def banks(rows, ids):
    selected = [rows[i] for i in ids["indices"]]
    assert ids["key"] == h.key("span-order", [r.id for r in selected])
    assert ids["full"] == [all(row.supported) for row in selected]
    lookup = defaultdict(list)
    for r in selected:
        lookup[r.context].extend(r.answers)
    info = Counter()
    mixed = {}
    for context, answers in lookup.items():
        result = disrupt.shuffle(context, answers)
        mixed[context] = result.text
        info.update(result.metrics)
    assert info["lost"] == info["gained"] == info["multiplicity_changed"] == 0
    assert info["occurrences_before"] == info["occurrences_after"]
    assert info["slots"] == len(selected)*WIDTH
    info["passages"] = len(mixed)
    def content(k):
        for row in selected:
            context = {"q": None, "e": row.context, "b": mixed[row.context]}[k]
            yield json.dumps([h.prompt(row.question, context), row.answers], ensure_ascii=False)+"\n"
    return {k: "".join(content(k)).encode("utf-8") for k in SUITES}, dict(info)


def enrollment(path=MANIFEST):
    z = json.loads(path.read_bytes())
    assert z["pins"] == pins() and z["seed"] == disrupt.SEED
    assert z["job"].isdigit() and z["salt"] == SALT and list(z["suites"]) == SUITES
    root = BASE/z["job"]
    assert root.is_dir() and not root.is_symlink()
    mapping = root/"panel.ids"
    assert not mapping.is_symlink() and sha(mapping) == z["mapping"]
    ids = json.loads(mapping.read_bytes())
    n = z["rows"]
    assert n > 0 and len(ids["indices"]) == n and ids["indices"] == sorted(set(ids["indices"]))
    assert all(len(ids[k]) == n for k in ("select", "groups", "full", "near"))
    assert ids["select"] == partition(ids["groups"])
    assert sum(ids["full"]) == z["screen"]["all"]["full"]
    assert all(type(v) is bool for k in ("select", "full", "near") for v in ids[k])
    for k in SUITES:
        f = root/(k+".jsonl")
        assert not f.is_symlink() and z["suites"][k] == dict(sha=sha(f), rows=n,
                            slots=WIDTH*n, systems=list(s.SYSTEMS), suite=k)
    return z, ids


def main(*args):
    assert __debug__ and args in ((), ("verify",))
    root = private()
    src = pins()
    rows, _ = s.verify()
    ids, screen = split(rows, *prior_banks())
    n = len(ids["indices"])
    assert n > 0 and all(v in ids["select"] for v in (True, False))
    content, metrics = banks(rows, ids)
    mapping = nq.canonical(ids)
    suites = {k: dict(sha=nq.digest(data), rows=n, slots=WIDTH*n, systems=list(s.SYSTEMS), suite=k)
              for k, data in content.items()}
    doc = dict(screen=screen, mapping=nq.digest(mapping), suites=suites, rows=n,
               pins=src, shuffle=metrics, seed=disrupt.SEED, salt=SALT)
    assert pins() == src
    if not args:
        for k, data in content.items():
            nq.write(root/(k+".jsonl"), data)
        nq.write(root/"panel.ids", mapping)
        report = root/MANIFEST.name
        nq.write(report, (json.dumps(dict(job=os.environ["SLURM_JOB_ID"], **doc), indent=2)+"\n").encode())
    else:
        report = MANIFEST
    z, other = enrollment(report)
    z.pop("job")
    assert z == doc and other == ids
    print("PASS", screen["all"], screen["history"], screen["assess"], metrics, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
