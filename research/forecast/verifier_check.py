"""Secondary measurement audit. Preserve the B1 exact-match grades and all denominators."""

from collections import Counter
from common import D, R, get, read, normalize, grade
from pilot_analysis import supported
import json


def assess(pairs):
    c = Counter()
    for r, y, rank, passed in pairs:
        c["decisions"] += 1
        assert grade(r, y) == bool(passed)
        c["passed"] += int(passed)
        c["empty_gold_after_normalization"] += int(
            any(not normalize(x) for x in r["gold"])
        )
        c["raw_exact_after_strip"] += int(y.strip() in {x.strip() for x in r["gold"]})
        if passed:
            c["empty_pass"] += int(not normalize(y))
            c["match_after_normalization_only"] += int(
                y.strip() not in {x.strip() for x in r["gold"]}
            )
            c["pass_outside_source_paragraph"] += int(
                r["rank_ids"][rank] != r["source"]
            )
            c["pass_no_answer_occurrence"] += int(not supported(r, rank))
    return c


def rank_table(rows):
    result = []
    for rank in [0, 1]:
        c = Counter()
        for r in rows:
            truth = r["source"] == r["rank_ids"][rank]
            s = supported(r, rank)
            c[f"source_{int(truth)}_text_{s}"] += 1
        result.append(c)
    return result


logs = read(D / "collect_B_8175119.gz")["logs"]
out = {
    "teacher": assess(
        (d["data"], d["output"]["y"], d["order"][0], d["keep"]) for d in logs
    )
}
t = get("B", "reserve")[:1536]
out["source_vs_overlap"] = rank_table(t)
evals = []
for f in sorted(D.glob("B1_*_*.gz")):
    if f.name.endswith(".training.gz"):
        continue
    z = read(f)
    for k, name in enumerate(["native", "alternate"]):
        for r, d in zip(t, z["result"][name], strict=True):
            assert r["id"] == d["id"]
            evals.append((r, d["output"]["y"], k, d["passed"]))
assert len(evals) == 25 * 2 * len(t)
out["student_decisions"] = assess(evals)
print(out)
(R / "B1_verifier_check.json").write_text(
    json.dumps(out, indent=2, sort_keys=True) + "\n"
)
