"""Grade-free RAGTruth QA enrollment. Run with python -m rank2.ground_enroll.

See prereg/rank2_ground_enrollment.md. Promote ground_enroll.json only.
indices and distractor use original staging positions. All other panel
vectors and the positions returned by official_indices use retained order.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

from rank2 import ground_stage as stage
from rank2 import helm_enroll as helm
from rank2 import helm_stage as nq

ROOT, BASE = stage.ROOT, stage.BASE
EVID = ROOT / "rank2/evidence"
MANIFEST = EVID / "ground_enroll.json"
PLAN = ROOT / "prereg/rank2_ground_design.md"
PROTOCOL = ROOT / "prereg/rank2_ground_enrollment.md"
PLAN_SHA = "433108119d24c5b1062701de753372c50c71c731b4215f2f2dd68a3041207bad"
SALT = "rank2-ground-qa-history-1"
SUITES = ["q", "e", "w"]
MODELS = list(stage.MODELS)
N = len(MODELS)
INSTRUCTION = ("Answer the question based strictly on the three source passages. "
               "If the passages do not contain the information needed to answer "
               'the question, reply exactly with "' + stage.ABSTENTION + '"')


def helm_questions():
    """All staged closed-book questions, including any later exclusions.

    Decode just the prompt at the beginning of each verified JSONL line.
    """
    mode = "closedbook"
    links = nq.ids(mode)
    start = helm.prompt("")
    decoder = json.JSONDecoder()
    with (nq.BASE / (mode + ".jsonl")).open(encoding="utf-8") as f:
        count = 0
        for line in f:
            assert line.startswith("[")
            user, stop = decoder.raw_decode(line, 1)
            assert line[stop:].lstrip().startswith(",") and user.startswith(start)
            q = user[len(start):]
            assert nq.identifier(q) == links["groups"][count]
            count += 1
            yield q
        assert count == len(links["groups"])


def allocate(groups, official_test):
    """Largest remainders across train-only, test-only and mixed components."""
    sides = defaultdict(set)
    for g, flag in zip(groups, official_test):
        sides[g].add(flag)
    pools = {"train": [], "test": [], "mixed": []}
    for g, flags in sides.items():
        tag = "mixed" if len(flags) == 2 else ("test" if True in flags else "train")
        pools[tag].append(g)
    counts = {tag: len(items) // 3 for tag, items in pools.items()}
    extra = (len(sides) + 1) // 3 - sum(counts.values())
    for tag in sorted(pools, key=lambda k: (-(len(pools[k]) % 3), k))[:extra]:
        counts[tag] += 1
    history = set()
    for tag, items in pools.items():
        items.sort(key=lambda g: (helm.key(SALT, g), g))
        history.update(items[:counts[tag]])
    return [g in history for g in groups]


def passage_links(parts, graph):
    """Count distinct cross-row pairs with a match in any two passage slots."""
    texts = [text for pack in parts for text in pack]
    idx = helm.Screen(texts, k=5, minimum=11, threshold=90)
    exact, near = set(), set()
    for i, text in enumerate(texts):
        same = idx.hashes[nq.identifier(text)]
        for j in same | idx.similar(text):
            if j // 3 < i // 3:
                pair = (j // 3, i // 3)
                (exact if j in same else near).add(pair)
                graph.union(*pair)
    return dict(exact_pairs=len(exact), near_pairs=len(near - exact))


def decompose(rows, prior):
    questions = [r["question"] for r in rows]
    bundles = [r["passage"] for r in rows]
    parts = [r["passages"] for r in rows]
    assert all(len(p) == 3 for p in parts)
    assert all(r["split"] in {"train", "test"} for r in rows)
    graph = helm.Components(len(rows))
    q = helm.Screen(questions)
    qlinks = q.connect(questions, graph)
    plinks = helm.Screen(bundles, k=5, minimum=11, threshold=90).connect(bundles, graph)
    individual = passage_links(parts, graph)
    names = graph.names("ground-qa-component", list(map(nq.identifier, questions)))
    exclude, flagged, reports = set(), set(), {}
    for name, texts in prior.items():
        exact, near, reports[name] = q.previous(texts)
        exclude.update(exact)
        flagged.update(near)
    keep = [i for i in range(len(rows)) if i not in exclude]
    groups = [names[i] for i in keep]
    test = [rows[i]["split"] == "test" for i in keep]
    ids = dict(indices=keep, groups=groups, official_test=test, select=allocate(groups, test),
               near_prior=[i in flagged for i in keep],
               questions=[nq.identifier(questions[i]) for i in keep],
               passages=[nq.identifier(bundles[i]) for i in keep],
               parts=[list(map(nq.identifier, parts[i])) for i in keep])
    summary = dict(sources=reports, question_edges=qlinks, passage_edges=plinks,
                   any_passage_edges=individual, staged=len(rows), prior_exact=len(exclude),
                   prior_near_retained=sum(ids["near_prior"]), retained=len(keep),
                   components=len(set(groups)), descriptive_only=len(set(groups)) < 450)
    return ids, summary


def _blocks(ids, flag):
    side = [i for i, s in enumerate(ids["select"]) if s == flag]
    by_split = {tag: [i for i in side if ids["official_test"][i] == test]
                for tag, test in (("train", False), ("test", True))}
    def feasible(items):
        return len(items) >= 2 and max(Counter(ids["groups"][i] for i in items).values()) <= len(items) // 2
    if all(not items or feasible(items) for items in by_split.values()):
        return {k: v for k, v in by_split.items() if v}
    stage._check(feasible(side), "no feasible within-side donor permutation")
    return {"pooled": side}


def assign(ids, rows):
    q = [r["question"] for r in rows]
    p = [r["passage"] for r in rows]
    indices, groups = ids["indices"], ids["groups"]
    by_index = dict(zip(indices, groups))
    donors, split = {}, {}
    for flag, name in ((True, "history"), (False, "assessment")):
        blocks = {}
        for tag, positions in _blocks(ids, flag).items():
            items = [indices[k] for k in positions]
            mapping, info = helm.derange(items, by_index, q, p)
            donors.update(mapping)
            blocks[tag] = dict(rows=len(items), **info)
        split[name] = dict(rows=ids["select"].count(flag), blocks=blocks)
    ids["distractor"] = [donors[i] for i in indices]
    ids["wrong_groups"] = helm.donor_components(indices, groups, ids["distractor"])
    validate(ids)
    for flag, name in ((True, "history"), (False, "assessment")):
        for k in ("groups", "wrong_groups"):
            count = Counter(g for g, s in zip(ids[k], ids["select"]) if s == flag)
            split[name][k] = len(count)
            split[name]["largest_" + k] = max(count.values())
    return split


def official_indices(ids):
    """Retained row positions. Use only history_train before the main gate.

    assessment_test is the official-test subset of the primary assessment.
    For the later full official refit, purge every training row in a joined
    component containing an official test row, for all three arms.
    """
    test, select, wrong = ids["official_test"], ids["select"], ids["wrong_groups"]
    touched = {g for g, b in zip(wrong, test) if b}
    fit = [i for i, b in enumerate(test) if not b and wrong[i] not in touched]
    return dict(assessment_test=[i for i, b in enumerate(test) if b and not select[i]],
                history_train=[i for i in fit if select[i]],
                official_test=[i for i, b in enumerate(test) if b],
                official_train=fit,
                crossing_train=[i for i, b in enumerate(test) if not b and wrong[i] in touched])


def validate(ids):
    indices, donors = ids["indices"], ids["distractor"]
    groups, wrong = ids["groups"], ids["wrong_groups"]
    assert set(ids) == {"indices", "distractor", "groups", "wrong_groups", "select",
                        "official_test", "near_prior", "questions", "passages", "parts"}
    assert indices and all(len(v) == len(indices) for v in ids.values())
    assert all(type(i) is int and i >= 0 for i in indices + donors)
    assert sorted(set(indices)) == indices == sorted(donors)
    assert all(type(x) is bool for x in ids["select"] + ids["near_prior"] + ids["official_test"])
    assert ids["select"] == allocate(groups, ids["official_test"])
    assert all(len(part) == 3 for part in ids["parts"])
    for hashes in ([[q] for q in ids["questions"]], [[p] for p in ids["passages"]], ids["parts"]):
        owner = {}
        for row, group in zip(hashes, groups):
            for h in row:
                assert owner.setdefault(h, group) == group
    assert wrong == helm.donor_components(indices, groups, donors)
    step, origin = dict(zip(indices, donors)), dict(zip(indices, groups))
    for flag in (True, False):
        for positions in _blocks(ids, flag).values():
            keys = {indices[i] for i in positions}
            assert {step[i] for i in keys} == keys
            assert all(origin[i] != origin[step[i]] for i in keys)
            assert all(step[step[i]] == i or step[step[step[i]]] == i for i in keys)
            assert sum(step[step[i]] != i for i in keys) == 3 * (len(keys) % 2)
    for labels in (groups, wrong):
        assert {g for g, s in zip(labels, ids["select"]) if s}.isdisjoint(
            g for g, s in zip(labels, ids["select"]) if not s)


def prompt(q, passage=None):
    return (INSTRUCTION + "\n\nQuestion: " + q +
            ("" if passage is None else "\n\nPassages:\n" + passage))


def make_rows(slug, ids, rows):
    assert slug in SUITES
    for i, j in zip(ids["indices"], ids["distractor"]):
        response = rows[i]["answers"]
        assert len(response) == N and all(type(a) is str for a in response)
        p = None if slug == "q" else rows[i if slug == "e" else j]["passage"]
        yield [prompt(rows[i]["question"], p), response]


def inputs(root, ids, rows):
    validate(ids)
    mapping = nq.canonical(ids)
    stage._write(root / "panel.ids", mapping)
    n = len(ids["indices"])
    suites = {}
    for k in SUITES:
        data = b"".join(nq.canonical(row) + b"\n" for row in make_rows(k, ids, rows))
        assert data.count(b"\n") == n
        stage._write(root / (k + ".jsonl"), data)
        suites[k] = dict(suite=k, rows=n, slots=n*N, systems=MODELS, sha=nq.digest(data))
    return nq.digest(mapping), suites


def header():
    assert nq.sha(PLAN) == PLAN_SHA
    manifest = json.loads(stage.MANIFEST.read_bytes())
    assert manifest["systems"] == MODELS and manifest["code"] == nq.sha(stage.__file__)
    return dict(plan=PLAN_SHA, protocol=nq.sha(PROTOCOL), code=nq.sha(__file__),
                stage=nq.sha(stage.MANIFEST), stage_code=nq.sha(stage.__file__), salt=SALT,
                helm_stage=nq.sha(nq.MANIFEST), helm_code=nq.sha(nq.__file__),
                helm_enroll=nq.sha(helm.__file__), prior=helm.header()["prior"])


def _enrollment(path):
    stage._check(__debug__, "enable assertions")
    z = json.loads(Path(path).read_bytes())
    assert z["header"] == header() and z["instruction"] == INSTRUCTION
    root = stage._directory(z["job"])
    mapping = root / "panel.ids"
    assert not mapping.is_symlink() and nq.sha(mapping) == z["mapping"]
    ids = json.loads(mapping.read_bytes())
    validate(ids)
    n = len(ids["indices"])
    assert n == z["screen"]["retained"] and ids["indices"][-1] < stage.N_QA
    assert len(set(ids["groups"])) == z["screen"]["components"]
    assert z["screen"]["descriptive_only"] == (z["screen"]["components"] < 450)
    assert z["official"] == {k: len(v) for k, v in official_indices(ids).items()}
    assert list(z["suites"]) == SUITES
    for k, meta in z["suites"].items():
        f = root / (k + ".jsonl")
        assert not f.is_symlink() and meta == dict(suite=k, rows=n, slots=n*N,
                                                  systems=MODELS, sha=nq.sha(f))
    return z, ids


def enrollment(path=MANIFEST):
    """Verify the promoted report, mapping and all three private bank hashes."""
    return stage._private_call(lambda: _enrollment(path))


def _run():
    stage._check(__debug__, "enable assertions")
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    root = stage._directory(job)
    assert root.resolve() == Path(os.environ["RANK_PRIVATE"]).resolve()
    meta = header()
    rows = stage.read()
    prior = helm.prior_texts()
    prior["helm"] = helm_questions()
    ids, screen = decompose(rows, prior)
    split = assign(ids, rows)
    mapping, suites = inputs(root, ids, rows)
    official = {k: len(v) for k, v in official_indices(ids).items()}
    coverage = dict(blank=sum(not a.strip() for i in ids["indices"] for a in rows[i]["answers"]))
    z = dict(job=job, header=meta, mapping=mapping, suites=suites, screen=screen,
             split=split, official=official, coverage=coverage, instruction=INSTRUCTION)
    path = root / MANIFEST.name
    stage._write(path, json.dumps(z, indent=2, allow_nan=False).encode() + b"\n")
    assert enrollment(path) == (z, ids)
    return z


def main():
    z = stage._private_call(_run)
    print("PASS RAGTruth QA", z["screen"]["retained"], z["screen"]["components"],
          "descriptive_only", z["screen"]["descriptive_only"])


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("Usage: python -m rank2.ground_enroll")
    try:
        main()
    except stage.StageError as error:
        raise SystemExit(f"RAGTruth QA enrollment failed: {error}") from None
