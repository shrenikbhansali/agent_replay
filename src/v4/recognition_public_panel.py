"""Public single-success pilot panel. Grade only inside an isolated development export."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import json
import re
from tiebench import sha256_file, hx

from . import recognition_trace as t
from . import recognition_registry as registry
from .recognition_inputs import PRIVATE
from .math_data import numeric, boxed
from . import NEW

WORK = NEW / "recognition-2/worker/public"
CUSTODY = PRIVATE / "registry"
GROUPS = CUSTODY / "public-dev-groups.json"
REFS = re.compile(
    r"(?i)\b(?:solutions?|candidates?|options?|indices|judg[e]?ment)\s*[:#]?\s*\[?\d"
)


def screen(shard):
    from exp1302b_genselect_audit import (
        parse_genselect_row,
        answers_match,
        extract_last_boxed,
    )
    from exp1318_e16_genselect_perm import _extract_problem_stem

    records = []
    counts = Counter()
    groups = json.loads(GROUPS.read_bytes())
    fields = ["problem", "generated_solution", "expected_answer", "problem_type"]
    for row in registry.records(t.check(shard), fields):
        counts["all"] += 1
        gold = row["expected_answer"]
        if row["problem_type"] != "has_answer_extracted" or numeric(gold) is None:
            continue
        parsed = parse_genselect_row(row["problem"], row["generated_solution"])
        if not parsed["jud_ok"] or parsed["k_parsed"] != 2:
            continue
        pick = parsed["jud_idx"]
        x = parsed["candidates"]
        boxes = [extract_last_boxed(a) for a in x]
        vals = [numeric(v) for v in boxes]
        if (
            None in vals
            or vals.count(numeric(gold)) != 1
            or vals[pick] != numeric(gold)
        ):
            continue
        if [j for j, v in enumerate(boxes) if answers_match(v, gold)] != [pick]:
            continue
        counts["exact_pair"] += 1
        q = _extract_problem_stem(row["problem"])
        if (
            "Problem:" not in row["problem"]
            or "\nSolutions:\n" not in row["problem"]
            or not q
        ):
            continue
        g = groups.get(hx(registry.norm(q)))
        if not g:
            continue
        counts["public_only"] += 1
        if (
            len(q) > 1500
            or "[asy]" in q
            or "\\includegraphics" in q
            or max(map(len, x)) > 3000
        ):
            continue
        counts["length_form"] += 1
        if any(
            not a or a.count("\\boxed{") != 1 or REFS.search(a) or t.REF.search(a)
            for a in x
        ):
            continue
        if [numeric(boxed(a)) for a in x] != vals:
            continue
        counts["one_box"] += 1
        records.append((g, q, x, vals, pick))
    return counts, records


def save(path, x):
    encoded = json.dumps(x, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == encoded
    else:
        with path.open("x") as f:
            f.write(encoded)
    return sha256_file(path)


def main():
    os.umask(0o077)
    assert GROUPS.exists()
    WORK.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    pool = {}
    with ProcessPoolExecutor(6) as executor:
        for c, rows in executor.map(screen, range(14)):
            counts.update(c)
            for g, q, x, v, pick in rows:
                h = hx(["public-check", "pair", g, q, x])
                if g not in pool or h < pool[g][0]:
                    pool[g] = (h, q, x, v, pick)
    assert counts["all"] == 565620 and counts["exact_pair"] == 24519
    selection = sorted(pool, key=lambda g: hx(["public-check", "group", g]))[:512]
    panel = []
    keys = {}
    for g in selection:
        h, q, x, v, pick = pool[g]
        u = hx(["public-check", "id", g])
        panel.append(dict(id=u, q=q, solutions=x, values=v))
        keys[u] = dict(group=g, pick=pick, row=h)
    assert len(keys) == len(panel) >= 3
    assert len({registry.norm(r["q"]) for r in panel}) == len(panel)
    manifest = dict(
        counts=counts,
        eligible_groups=len(pool),
        selected=len(keys),
        groups_sha256=sha256_file(GROUPS),
        source=sha256_file(Path(__file__)),
        registry_source=sha256_file(registry.__file__),
        archive=sha256_file(t.MANIFEST),
        panel=save(WORK / "panel.json", panel),
        labels=save(CUSTODY / "public-keys.json", keys),
    )
    save(WORK / "manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()
