"""Count the opportunity to pick between tied solutions in two public releases."""
from collections import Counter, defaultdict
import hashlib
import math
import os
from pathlib import Path

import pyarrow.parquet as pq

import releases1231 as source


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def top(completions):
    if not isinstance(completions, list) or len(completions) < 2:
        return
    if any(not isinstance(x, dict) or type(x.get("overall_score")) not in (float, int)
           or not math.isfinite(x["overall_score"]) or not isinstance(x.get("response"), str)
           for x in completions):
        return
    pairs = [(float(x["overall_score"]), digest(x["response"])) for x in completions]
    score, first = max(pairs, key=lambda x: x[0])
    best = [v for s, v in pairs if s == score]
    assert best[0] == first and best[-1] == max(reversed(pairs), key=lambda x: x[0])[1]
    return score, best


def target(row):
    messages = row["messages"]
    if messages != row["chosen"]:
        return "disagree", None
    if (not isinstance(messages, list) or len(messages) != 2 or messages[0]["role"] != "user"
            or messages[0]["content"] != row["prompt"] or messages[1]["role"] != "assistant"
            or not isinstance(messages[1]["content"], str)):
        return "missing", None
    return "ok", digest(messages[1]["content"])


def increment(count, ref, y, state, saved_score):
    score, best = ref
    count["aligned"] += 1
    count["multiple_top"] += len(best) > 1
    count["distinct_top"] += len(set(best)) > 1
    count["ten_distinct"] += score == 10 and len(set(best)) > 1
    count["score_matches"] += score == saved_score
    count["first_matches"] += y == best[0]
    count["has_top_target"] += y in best
    count["messages_disagree"] += state == "disagree"
    count["missing"] += state == "missing"
    if best[0] != best[-1]:
        count["first_last_distinct"] += 1
        label = ("first" if y == best[0] else "last" if y == best[-1] else
                 "missing" if y is None else "other")
        count["picked_"+label] += 1


def ultra():
    library = defaultdict(list)
    totals = Counter()
    for name in source.ORIGINAL:
        for obj in source.read(name):
            totals["source_rows"] += 1
            if not isinstance(obj.get("instruction"), str):
                totals["invalid_instruction"] += 1
                continue
            kind = obj["source"]
            assert isinstance(kind, str) and len(kind) < 40 and kind.replace("_", "").isalnum()
            library[obj["instruction"]].append((kind, top(obj["completions"])))
    totals["distinct_inputs"] = len(library)
    totals["unique_inputs"] = sum(len(v) == 1 for v in library.values())
    groups = {}
    for path in source.SFT:
        split = path.split("_")[0]
        counts = Counter()
        groups[split] = {"flow": counts, "all": Counter(),
                         "by_origin": defaultdict(Counter), "by_score": defaultdict(Counter)}
        y = groups[split]
        views = ["prompt", "prompt_id", "score_chosen", "chosen", "messages"]
        indices = set()
        for chunk in pq.ParquetFile(source.file(path)).iter_batches(512, columns=views):
            for obj in chunk.to_pylist():
                counts["records"] += 1
                k = obj["prompt"]
                assert digest(k).hex() == obj["prompt_id"]
                indices.add(k)
                library_items = library.get(k, ())
                if len(library_items) != 1:
                    counts["ambiguous" if library_items else "unmatched"] += 1
                    continue
                kind, ref = library_items[0]
                if ref is None:
                    counts["malformed"] += 1
                    continue
                counts["included"] += 1
                status, response = target(obj)
                for v in (y["all"], y["by_origin"][kind], y["by_score"][str(ref[0])]):
                    increment(v, ref, response, status, obj["score_chosen"])
        counts["prompts"] = len(indices)
        assert counts["records"] == sum(counts[k] for k in ("ambiguous", "unmatched", "malformed", "included"))
        assert counts["included"] == y["all"]["aligned"]
        assert all(sum(c["aligned"] for c in y[group].values()) == counts["included"]
                   for group in ("by_origin", "by_score"))
        print(split, dict(counts), dict(y["all"]), flush=True)
    return dict(original=totals, released=groups)


def step(c, record):
    c["steps"] += 1
    alts = record["completions"]
    c["human"] += record["human_completion"] is not None
    if not isinstance(alts, list):
        c["no_candidates"] += 1
        return False
    c["multi"] += len(alts) >= 2
    c["flagged"] += any(a.get("flagged") for a in alts)
    c["no_candidates"] += not alts
    if not alts or not all(type(a.get("rating")) is int and a["rating"] in (-1, 0, 1)
                           and isinstance(a.get("text"), str) for a in alts):
        return False
    c["complete"] += 1
    c["complete_multi"] += len(alts) > 1
    good = [i for i, x in enumerate(alts) if x["rating"] == 1]
    c["multiple_top"] += len(good) >= 2
    if len(set(alts[i]["text"] for i in good)) < 2:
        return False
    c["distinct_top"] += 1
    c["first_last_distinct"] += alts[good[0]]["text"] != alts[good[-1]]["text"]
    j = record["chosen_completion"]
    assert j is None or type(j) is int and 0 <= j < len(alts)
    if j is None:
        c["chosen_missing"] += 1
    elif j not in good:
        c["chosen_lower"] += 1
    elif j == good[0]:
        c["chosen_first"] += 1
    elif j == good[-1]:
        c["chosen_last"] += 1
    else:
        c["chosen_interior"] += 1
    return True


def prm():
    results = {}
    for path in source.STEPS:
        cells = {"all": Counter(), "restricted": Counter()}
        problems = {label: (set(), set()) for label in cells}
        for obj in source.read(path):
            controlled = obj["is_initial_screening_question"] or obj["is_quality_control_question"]
            uid = digest(obj["question"]["problem"])
            for label, c in cells.items():
                if controlled and label != "all":
                    continue
                c["records"] += 1
                c["screen"] += bool(obj["is_initial_screening_question"])
                c["quality"] += bool(obj["is_quality_control_question"])
                if not obj["label"].get("steps"):
                    c["no_steps"] += 1
                    continue
                for row in obj["label"]["steps"]:
                    if label != "all" and (row["human_completion"] is not None or
                          any(x.get("flagged") for x in row["completions"] or [])):
                        continue
                    problems[label][0].add(uid)
                    if step(c, row):
                        problems[label][1].add(uid)
        for label, c in cells.items():
            c["problems"] = len(problems[label][0])
            c["problems_tied"] = len(problems[label][1])
            assert c["distinct_top"] == sum(n for k, n in c.items() if k.startswith("chosen_"))
        print(path, dict(cells["all"]), flush=True)
        results[path[:-6]] = cells
    return results


def run():
    pins = source.pinset()
    results = dict(ultra=ultra(), prm=prm())
    source.freeze("release", dict(data=results, sources=pins, job=os.environ["SLURM_JOB_ID"],
                  code={p.name: source.sha(p) for p in (Path(__file__), Path(source.__file__))}))


if __name__ == "__main__":
    os.umask(0o077)
    run()
