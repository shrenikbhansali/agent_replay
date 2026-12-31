"""Development-only join back to GenSelect for same-question continuations."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
from tiebench import hx, sha256_file
from . import NEW, REPORT, ROOT
from . import probe_panel as old
from .recognition_public_panel import save
from .math_data import numeric, boxed

HOME = NEW / "late-choices"
POOL = HOME / "restricted/pool.json"
OUT = REPORT / "late-choices"
LOCK = ROOT / "prereg/v4_late_bank.md"


def manifest():
    m = json.loads((old.WORK / "manifest.json").read_bytes())
    assert (
        m
        == json.loads((REPORT / "pairing-probe/results.json").read_bytes())["metadata"]
    )
    assert m["parent"] == sha256_file(old.s.WORK / "manifest.json")
    om = json.loads((old.s.WORK / "manifest.json").read_bytes())
    assert om["archive"] == sha256_file(old.s.t.MANIFEST)
    assert om["groups_sha256"] == sha256_file(old.s.GROUPS)
    assert om["registry_source"] == sha256_file(old.s.registry.__file__)
    assert om["source"] == sha256_file(old.s.__file__)
    used = set()
    for path, ref in [(old.LABELS, m), (old.s.CUSTODY / "public-keys.json", om)]:
        assert sha256_file(path) == ref["labels"]
        used.update(r["group"] for r in json.loads(path.read_bytes()).values())
    assert len(used) == 1536 and hx(sorted(used)) == m["excluded_groups"]
    return {u: g for u, g in json.loads(old.s.GROUPS.read_bytes()).items() if g in used}


def parse(i):
    from exp1302b_genselect_audit import (
        parse_genselect_row,
        answers_match,
        extract_last_boxed,
    )
    from exp1318_e16_genselect_perm import _extract_problem_stem

    s = old.s
    groups = manifest()
    counts = Counter()
    records = []
    fields = ["problem", "generated_solution", "expected_answer", "problem_type"]
    for r in s.registry.records(s.t.check(i), fields):
        counts["rows"] += 1
        if (
            r["problem_type"] != "has_answer_extracted"
            or "Problem:" not in r["problem"]
            or "\nSolutions:\n" not in r["problem"]
        ):
            continue
        q = _extract_problem_stem(r["problem"])
        if not q or len(q) > 1500 or "[asy]" in q or "\\includegraphics" in q:
            continue
        group = groups.get(hx(s.registry.norm(q)))
        if not group:
            continue
        counts["dev"] += 1
        gold = r["expected_answer"]
        value = numeric(gold)
        if value is None:
            continue
        data = parse_genselect_row(r["problem"], r["generated_solution"])
        if not data["jud_ok"]:
            continue
        bodies = data["candidates"]
        selected = bodies[data["jud_idx"]]
        clean = {}
        for b in bodies:
            if (
                not b
                or len(b) > 3000
                or b.count("\\boxed{") != 1
                or s.REFS.search(b)
                or s.t.REF.search(b)
            ):
                continue
            v = numeric(boxed(b))
            raw = extract_last_boxed(b)
            if (
                v is None
                or v != numeric(raw)
                or answers_match(raw, gold) != (v == value)
            ):
                continue
            clean[b] = v == value
        if not clean.get(selected):
            continue
        counts["retained"] += 1
        records.append((group, q, value, selected, clean))
    return counts, records


def main():
    os.umask(0o077)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    counts = Counter()
    pool = defaultdict(lambda: dict(bodies={}, choices=set(), lists=set()))
    with ProcessPoolExecutor(6) as ex:
        for c, rows in ex.map(parse, range(14)):
            counts.update(c)
            for g, q, v, a, clean in rows:
                entry = pool[g, q, v]
                entry["choices"].add(a)
                for b, grade in clean.items():
                    assert entry["bodies"].setdefault(b, grade) == grade
                entry["lists"].add((a, *sorted(b for b in clean if b != a)))
    assert counts["rows"] == 565620
    groups = defaultdict(list)
    for (g, q, v), entry in sorted(pool.items()):
        bodies = sorted(entry["bodies"])
        pos = {x: i for i, x in enumerate(bodies)}
        groups[g].append(
            dict(
                q=q,
                x=bodies,
                good=[entry["bodies"][x] for x in bodies],
                picks=sorted(pos[x] for x in entry["choices"]),
                lists=sorted([pos[x] for x in v] for v in entry["lists"]),
            )
        )
    counts["groups"] = len(groups)
    for k in (2, 3, 4):
        counts[f"pass{k}"] = sum(
            any(sum(item["good"]) >= k for item in batch) for batch in groups.values()
        )
    POOL.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        source=sha256_file(Path(__file__)),
        prior=sha256_file(old.WORK / "manifest.json"),
        plan=sha256_file(LOCK),
        pool=save(POOL, groups),
        counts=counts,
    )
    print(receipt)
    save(OUT / "pool.json", receipt)


if __name__ == "__main__":
    main()
