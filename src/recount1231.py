"""Independent direct comparisons using raw strings. The only shared functions are I/O."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

import releases1231 as io


def compare(observed, expected, tag):
    assert (Counter(observed) == Counter(expected)
            and all(type(n) is int and n >= 0 for n in expected.values())), tag


def hf(expected):
    originals, n = {}, 0
    for path in sorted(io.ORIGINAL):
        for obj in io.read(path):
            n += 1
            key = obj["instruction"]
            if key in originals:
                originals[key] = None
            else:
                originals[key] = obj["source"], obj["completions"]
    compare({"source_rows": n, "distinct_inputs": len(originals),
             "unique_inputs": sum(val is not None for val in originals.values())}, expected["original"], "source")
    for path in io.SFT:
        split = path.partition("_")[0]
        flows, overall = Counter(), Counter()
        block = expected["released"][split]
        buckets = {"by_origin": defaultdict(Counter), "by_score": defaultdict(Counter)}
        prompts = set()
        columns = ("prompt", "messages", "chosen", "score_chosen")
        table = pq.read_table(io.file(path), columns=list(columns))
        for ix in range(table.num_rows):
            k, m, choice, value = (table[col][ix].as_py() for col in columns)
            prompts.add(k)
            flows["records"] += 1
            assert k in originals
            if originals[k] is None:
                flows["ambiguous"] += 1
                continue
            flows["included"] += 1
            origin, alts = originals[k]
            assert len(alts) >= 2
            assert len(choice) == 2 and m == choice
            assert choice[0] == dict(content=k, role="user") and choice[1]["role"] == "assistant"
            actual = choice[1]["content"]
            # Keep the on-disk order within ties via Python's stable sort.
            ordered = sorted(alts, key=lambda row: -row["overall_score"])
            highest_score = ordered[0]["overall_score"]
            winners = [a["response"] for a in ordered if a["overall_score"] >= highest_score]
            assert value == highest_score and actual == winners[0]
            counts = dict(aligned=1, score_matches=1, first_matches=1, has_top_target=1)
            if len(winners) > 1:
                counts["multiple_top"] = 1
            if any(winner != actual for winner in winners):
                counts["distinct_top"] = 1
                if value == 10:
                    counts["ten_distinct"] = 1
            if winners[-1] != actual:
                counts.update(first_last_distinct=1, picked_first=1)
            overall.update(counts)
            buckets["by_origin"][origin].update(counts)
            buckets["by_score"][str(float(value))].update(counts)
        flows["prompts"] = len(prompts)
        compare(flows, block["flow"], split)
        compare(overall, block["all"], split)
        for subgroup, strata in buckets.items():
            assert set(strata) == set(block[subgroup])
            for key, cell in strata.items():
                compare(cell, block[subgroup][key], (split, subgroup, key))
        print("Matched every released target in", split, flows["included"], flush=True)


def prm(expected):
    for path in io.STEPS:
        expected_file = expected[Path(path).stem]
        samples = {key: Counter() for key in ("all", "restricted")}
        covered = defaultdict(set)
        tied = defaultdict(set)
        for obj in io.read(path):
            screen = int(bool(obj["is_initial_screening_question"]))
            qc = int(bool(obj["is_quality_control_question"]))
            problem = obj["question"]["problem"]
            eligible = ("all",) if screen or qc else ("all", "restricted")
            steps = obj["label"]["steps"]
            for key in eligible:
                samples[key].update(dict(records=1, quality=qc, screen=screen, no_steps=int(not steps)))
            for row in steps:
                options = row["completions"] or []
                rated = [x["rating"] for x in options]
                flagged = sum(bool(x["flagged"]) for x in options) > 0
                human = row["human_completion"] is not None
                full = (bool(options) and all(isinstance(x, int) and -1 <= x <= 1 for x in rated)
                        and all(isinstance(x["text"], str) for x in options))
                mult = len(rated) > 1
                positive = [x["text"] for x in options if full and x["rating"] == 1]
                distinct = bool(positive) and any(t != positive[0] for t in positive)
                metrics = dict(steps=1, human=int(human), flagged=int(flagged), no_candidates=int(not options),
                               complete=int(full), multi=int(mult), complete_multi=int(full and mult),
                               multiple_top=int(len(positive) > 1), distinct_top=int(distinct))
                if distinct:
                    at = row["chosen_completion"]
                    if at is None:
                        take = "missing"
                    elif rated[at] != 1:
                        take = "lower"
                    elif 1 not in rated[:at]:
                        take = "first"
                    elif 1 not in rated[at+1:]:
                        take = "last"
                    else:
                        take = "interior"
                    metrics["chosen_"+take] = 1
                    metrics["first_last_distinct"] = int(positive[0] != positive[-1])
                for key in (("all",) if human or flagged else eligible):
                    covered[key].add(problem)
                    if distinct:
                        tied[key].add(problem)
                    samples[key].update(metrics)
        for label, item in samples.items():
            item.update(dict(problems=len(covered[label]), problems_tied=len(tied[label])))
            compare(item, expected_file[label], (path, label))
        print("Reproduced both step populations for", path, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    receipt = io.OUT/"release.json"
    original = json.loads(receipt.read_text())
    assert io.pinset() == original["sources"]
    for src, hashed in original["code"].items():
        assert io.sha(Path(__file__).with_name(src)) == hashed
    assert os.environ["SLURM_JOB_ID"] != original["job"]
    hf(original["data"]["ultra"])
    prm(original["data"]["prm"])
    io.freeze("checked", dict(job=os.environ["SLURM_JOB_ID"], release=io.sha(receipt),
                              verifier=io.sha(Path(__file__))))
