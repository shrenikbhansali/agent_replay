"""Audit all released GenSelect shards and enroll blind list repairs.

Equal extracted answers are a narrow definition of ties. They say nothing
about derivation quality and are not evidence of agreement by human judges.
"""

from collections import defaultdict, Counter
import numpy as np
from tiebench import hx, load_json, sha256_file, save_json
from . import REPORT, NEW, ORAL, ROOT
from .math_data import normalize, load as math_bank
from .public_shards import MANIFEST, OLD, check

PANEL = NEW / "gs_repair" / "enrolled.json"
SUMMARY = REPORT / "gs" / "census.json"
ORIGINAL = ROOT / "results/oral/e12b_genselect_audit/summary.json"


def excluded():
    bans = set()
    for part in ("train", "test_ties", "test_uniq"):
        path = ORAL / "e16_genselect_perm" / (part + ".json")
        bans.update(normalize(r["stem"]) for r in load_json(path))
    bans.update(normalize(r["question"]) for r in math_bank())
    return {hx(t) for t in bans}


def identity(text):
    return hx(" ".join(text.split()))


def exposure(all_rows):
    if not all_rows:
        return {"lists": 0}
    records = np.array([a[1:] for a in all_rows], float)
    group, ix = np.unique([v[0] for v in all_rows], return_inverse=True)
    # A finite descriptive census. No inference to other judgment pipelines.
    out = dict(lists=len(all_rows), stems=len(group))
    for name, data in [
        ("row", records),
        ("stem", np.column_stack([np.bincount(ix, weights=v) / np.bincount(ix) for v in records.T])),
    ]:
        out[name] = dict(
            zip(
                ["earliest", "expected", "excess", "rank", "shorter", "earliest_strict"],
                (data.mean(0) * 100).tolist(),
            )
        )
    return out


def same_pairs(records):
    """A given pair appears under both relative orders. No randomization assumed."""
    eligible = 0
    both = 0
    wins = []
    groups = defaultdict(list)
    for key, count in records.items():
        n = np.array(count, int).reshape(2, 2)
        if n.sum() < 2:
            continue
        eligible += 1
        if n.sum(1).min() == 0:
            continue
        both += 1
        # Rows identify which textual alternative occurred first, columns the winner.
        delta = n[0, 0] / n[0].sum() - n[1, 0] / n[1].sum()
        groups[key[0]].append(delta)
        wins.append(delta)
    return dict(
        repeated=eligible,
        in_both_orders=both,
        stems=len(groups),
        pair_difference_pp=100 * float(np.mean(wins)) if wins else None,
        stem_difference_pp=100 * float(np.mean([np.mean(v) for v in groups.values()]))
        if groups
        else None,
        positive=sum(int(d > 0) for d in wins),
        negative=sum(int(d < 0) for d in wins),
    )


def repetition(counters, stem, ids, passing, pick):
    if len(set(ids)) != len(ids):
        return
    for opponent in passing:
        if pick == opponent:
            continue
        i, j = sorted([pick, opponent])
        left, right = sorted([ids[i], ids[j]])
        orientation = int(ids[i] != left)
        chose = int(ids[pick] != left)
        ix = 2 * orientation + chose
        for level, suffix in [("problem_pair", ()), ("same_list", tuple(sorted(ids)))]:
            counters[level][stem, left, right, suffix][ix] += 1


def upgrade(record, passing):
    """Remove one wrong and one right candidate. The chosen texts are position-blind."""
    ids = [identity(s) for s in record["candidates"]]
    choose = lambda c: min(c, key=lambda j: hx(["gs-repair-v1", record["source"], ids[j]]))
    z = choose(passing)
    x = choose(set(range(len(ids))) - set(passing))
    rest = [i for i in range(len(ids)) if i not in (x, z)]
    assert len(set(ids)) == len(ids) and len(passing) == 2 and len(set(rest) & set(passing)) == 1
    return dict(record, valid=passing, old=x, new=z, rest=rest)


def summarize():
    import pyarrow.parquet as pq
    from exp1302b_genselect_audit import parse_genselect_row, answers_match, extract_last_boxed
    from exp1318_e16_genselect_perm import _extract_problem_stem

    banned = excluded()
    counts = {i: Counter() for i in range(14)}
    strata = defaultdict(list)
    repeat = {k: defaultdict(lambda: [0, 0, 0, 0]) for k in ("same_list", "problem_pair")}
    pool = defaultdict(dict)
    problems = set()
    winners = defaultdict(list)
    manifest = sha256_file(MANIFEST)
    for i in (*OLD, *[j for j in range(14) if j not in OLD]):
        r = counts[i]
        raw = pq.ParquetFile(check(i))
        for batch in raw.iter_batches(
            256, columns=["problem", "generated_solution", "expected_answer", "problem_type"]
        ):
            for row in batch.to_pylist():
                r["total_records"] += 1
                p = parse_genselect_row(row["problem"], row["generated_solution"])
                if not p["k_ok"]:
                    r["failed_candidate_parse"] += 1
                    continue
                r["recoverable_candidates"] += 1
                if not p["jud_ok"]:
                    r["failed_judgment_parse"] += 1
                    continue
                r["recoverable_choice"] += 1
                stem = _extract_problem_stem(row["problem"])
                uid = hx(normalize(stem))
                problems.add(uid)
                answer = row["expected_answer"]
                if row["problem_type"] != "has_answer_extracted" or not answer or answer == "n/a":
                    r["ungradable_no_ref_answer"] += 1
                    continue
                r["answer_gradable_rows"] += 1
                c = p["candidates"]
                k = len(c)
                b = [extract_last_boxed(t) for t in c]
                passed = [j for j, t in enumerate(b) if answers_match(t, answer)]
                sel = p["jud_idx"]
                if not passed:
                    r["no_passing_candidate"] += 1
                    continue
                if len(passed) == 1:
                    r["unique_passing_winner"] += 1
                    r["unique_winner_selected_correct"] += int(sel in passed)
                    winners[k].append(passed[0])
                    continue
                r["multiple_passing_rows"] += 1
                if sel not in passed:
                    r["multi_pass_selected_wrong"] += 1
                    continue
                r["multi_pass_selected_correct"] += 1
                ids = [identity(t) for t in c]
                if len({ids[j] for j in passed}) < 2:
                    r["identical_text_ties"] += 1
                    continue
                r["distinct_passing_ties"] += 1
                m = len(passed)
                first = int(sel == min(passed))
                relative = 1 - 2 * passed.index(sel) / (m - 1)
                short = np.mean([np.sign(len(c[j]) - len(c[sel])) for j in passed if j != sel])
                strict = [j for j in passed if b[j] and b[j].strip() == str(answer).strip()]
                z = (uid, first, 1 / m, first - 1 / m, relative, short, int(first and len(strict) == m))
                for group in ("all", "old" if i in OLD else "new", f"shard_{i}", f"k_{k}", f"m_{m}"):
                    strata[group].append(z)
                if len(strict) == m:
                    strata["literal"].append(z)
                if len(set(ids)) == k:
                    strata["no_duplicates"].append(z)
                repetition(repeat, uid, ids, passed, sel)
                if i in OLD or not (4 <= k <= 6 and m == 2 and all(b) and len(set(ids)) == k):
                    continue
                if uid in banned or len(normalize(stem)) < 8 or len(stem) + sum(map(len, c)) > 9500:
                    continue
                source = [i, r["total_records"] - 1]
                priority = hx(["v4-slate", uid, source])
                if uid in pool[k] and pool[k][uid][0] < priority:
                    continue
                rec = dict(
                    id=uid,
                    source=source,
                    stem=stem,
                    candidates=c,
                    selected=sel,
                    literal=passed == strict,
                    expected=str(answer),
                )
                pool[k][uid] = (priority, upgrade(rec, passed))
        print("shard", i, dict(r), flush=True)
        if i == OLD[-1]:
            archived = load_json(ORIGINAL)["funnel"]
            actual = sum((counts[j] for j in OLD), Counter())
            assert actual == Counter(archived), (actual, archived)
    assert manifest == sha256_file(MANIFEST)
    unique = {}
    for k, idx in winners.items():
        unique[str(k)] = dict(
            n=len(idx), position=np.bincount(idx, minlength=k).tolist(), expected=1 / k
        )
    selected = {key: y for key, (x, y) in pool[5].items()}
    if len(selected) < 400:
        for k in (4, 6):
            for key, (x, y) in pool[k].items():
                selected.setdefault(key, y)
    blind = sorted(selected.values(), key=lambda z: hx(["repair-slates-v1", z["id"]]))[:800]
    assert len(set(r["id"] for r in blind)) == len(blind) > 0 and not {r["id"] for r in blind} & banned
    record = dict(
        release=manifest,
        original=sha256_file(ORIGINAL),
        normalized_stems=len(problems),
        shards=counts,
        counts=sum(counts.values(), Counter()),
        single_winners=unique,
        exposure={k: exposure(v) for k, v in strata.items()},
        crossover={k: same_pairs(v) for k, v in repeat.items()},
        protocol=sha256_file(ROOT / "prereg/v4_monotone.md"),
        enrollment=dict(
            eligible={k: len(v) for k, v in pool.items()},
            n=len(blind),
            counts=Counter(len(z["candidates"]) for z in blind),
            literal=sum(r["literal"] for r in blind),
            withheld=hx(sorted(banned)),
            ordered=hx([r["id"] for r in blind]),
            examples=save_json(PANEL, blind, overwrite=True, privacy_check=False),
        ),
    )
    save_json(SUMMARY, record, overwrite=True)
    print("exposure", record["exposure"]["all"], record["crossover"], record["enrollment"])


def read():
    proof = load_json(SUMMARY)
    assert proof["release"] == sha256_file(MANIFEST) and proof["original"] == sha256_file(ORIGINAL)
    assert proof["protocol"] == sha256_file(ROOT / "prereg/v4_monotone.md")
    meta = proof["enrollment"]
    assert sha256_file(PANEL) == meta["examples"]
    rows = load_json(PANEL)
    ids = [r["id"] for r in rows]
    assert meta["ordered"] == hx(ids) and len(set(ids)) == len(ids) == meta["n"]
    assert not set(ids) & excluded()
    return rows


if __name__ == "__main__":
    summarize()
