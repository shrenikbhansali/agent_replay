"""Enroll a fresh APPS function subset from public training problems."""

import os
import re
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from tiebench import hx, load_json, save_json, sha256_file
from . import NEW, ORAL, REPORT
from . import python_eval as runner

SOURCE = NEW / "apps/train.jsonl"
DIGEST = "45e82ef22ed8e7c0c04d881a21b923e9dd233157896b0b8d5b3493e887499cae"
REVISION = "21e74ddf8de1a21436da12e3e653065c5213e9d1"
MANIFEST = REPORT / "apps_enrollment.json"
PUBLIC = NEW / "apps/panel.json"
PRIVATE = NEW / "apps/cases.json"


def normalize(v):
    return re.sub(r"[^a-z0-9]+", "", v.lower())


def validate(d):
    try:
        data = json.loads(d["input_output"])
        sol = json.loads(d["solutions"])
    except (ValueError, TypeError):
        return "unreadable"
    if not isinstance(data, dict) or not isinstance(sol, list):
        return "no_labels"
    name = data.get("fn_name")
    if not isinstance(name, str) or not name.isidentifier() or name.startswith("__"):
        return "format"
    starter = d["starter_code"].strip()
    if not re.match(r"^def\s+" + re.escape(name) + r"\s*\([^\n]*\)\s*:", starter):
        return "signature"
    x, y = data.get("inputs"), data.get("outputs")
    if not (isinstance(x, list) and isinstance(y, list) and 6 <= len(x) == len(y) <= 100):
        return "count"
    if not (
        all(isinstance(a, list) for a in x) and all(isinstance(b, list) and len(b) == 1 for b in y)
    ):
        return "cases"
    q = d["question"].strip()
    if not normalize(q) or len(q) > 4000 or not d["url"]:
        return "statement"
    if len(d["input_output"].encode()) > 65536:
        return "long"
    try:
        shown = {}
        for a, b in zip(x, y):
            u = json.dumps(a, sort_keys=True, allow_nan=False)
            v = json.dumps(b, sort_keys=True, allow_nan=False)
            if shown.setdefault(u, v) != v:
                return "contradiction"
    except (ValueError, TypeError):
        return "number"
    refs = list(dict.fromkeys(v for v in sol if isinstance(v, str) and v.strip()))[:4]
    if not refs:
        return "no_ref"
    uid = "apps-" + str(d["id"])
    fields = dict(
        id=uid,
        question_title=name,
        question_content=q,
        starter_code=starter,
        testtype="functional",
        group=hx(d["url"]),
        difficulty=d["difficulty"],
    )
    tests = dict(id=uid, inputs=x, outputs=[v[0] for v in y], name=name)
    return fields, tests, refs


def reference(row):
    pub, private, code = row
    fails = Counter()
    for i, v in enumerate(code):
        result = runner.grade(v, private)
        if result["pass"]:
            return pub, private, dict(index=i, strict=result["strict"], ref=hx(v)), fails
        fails[result["status"]] += 1
    return None, None, None, fails


def enroll():
    assert not MANIFEST.exists()
    runner.smoke()
    assert sha256_file(SOURCE) == DIGEST
    log = Counter()
    sources = {}
    prior = set()
    for s in ("train", "dev"):
        path = ORAL / f"e82_lcb_upgrade/split_{s}.json"
        sources[s] = sha256_file(path)
        data = load_json(path)
        for v in data:
            prior.add(normalize(v["question_content"]))
    with SOURCE.open() as f:
        docs = [json.loads(row) for row in f]
    assert len(docs) == 5000 == len(set(d["id"] for d in docs))
    candidates = []
    seen = set()
    seen_url = set()
    for d in sorted(docs, key=lambda x: hx(["apps-v4-140701", x["id"]])):
        result = validate(d)
        if isinstance(result, str):
            log[result] += 1
            continue
        pub, _, _ = result
        q = normalize(pub["question_content"])
        if q in prior:
            log["overlap"] += 1
            continue
        if q in seen or pub["group"] in seen_url:
            log["duplicate"] += 1
            continue
        seen.add(q)
        seen_url.add(pub["group"])
        candidates.append(result)
    print("structural", len(candidates), dict(log))
    public = []
    private = []
    markers = []
    failures = Counter()
    accepted = 0
    assert len(candidates) >= 100
    workers = min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (p, t, m, f) in enumerate(pool.map(reference, candidates)):
            failures.update(f)
            if p is not None:
                accepted += 1
                if len(public) < 800:
                    public.append(p)
                    private.append(t)
                    markers.append(m)
            if (i + 1) % 100 == 0:
                print(i + 1, accepted)
    assert len(public) >= 100
    log["failed_reference"] = len(candidates) - accepted
    log["extra"] = accepted - len(public)
    assert sum(log.values()) + len(public) == len(docs)
    digest = save_json(PUBLIC, public, overwrite=True, privacy_check=False)
    scores = save_json(PRIVATE, private, overwrite=True, privacy_check=False)
    receipt = dict(
        n=len(public),
        source=DIGEST,
        revision=REVISION,
        comparison=sources,
        dropped=dict(log),
        before_reference=len(candidates),
        accepted=accepted,
        attempts=dict(failures),
        strict=sum(m["strict"] for m in markers),
        reference_indices=dict(Counter(m["index"] for m in markers)),
        reference_digest=hx(markers),
        ids=hx([p["id"] for p in public]),
        public=digest,
        cases=scores,
        categories=dict(Counter(p["difficulty"] for p in public)),
        n_tests=sum(len(p["inputs"]) for p in private),
        checker=sha256_file(runner.__file__),
        script=sha256_file(__file__),
        job=os.environ.get("SLURM_JOB_ID"),
    )
    print(receipt)
    save_json(MANIFEST, receipt)


def public_rows():
    d = load_json(MANIFEST)
    assert sha256_file(PUBLIC) == d["public"] and d["source"] == DIGEST
    a = load_json(PUBLIC)
    assert hx([r["id"] for r in a]) == d["ids"] and len(a) == d["n"]
    return a


def private_cases():
    d = load_json(MANIFEST)
    assert sha256_file(PRIVATE) == d["cases"] and sha256_file(runner.__file__) == d["checker"]
    items = load_json(PRIVATE)
    assert hx([r["id"] for r in items]) == d["ids"]
    return items


if __name__ == "__main__":
    enroll()
