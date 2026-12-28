"""Audit one labeled file, with no second file needed for ranking.

Supply two summed log probabilities for each policy, ALWAYS in visible file
winner, loser order. The second export belongs in a separate evaluation file.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import review

METHODS = ("opposes", "demotes", "difference", "signed", "minimum")


def rank(rows, method="opposes"):
    if method not in METHODS:
        raise ValueError("Unknown method")
    result = []
    for uid, row in review.unique(rows):
        if not {"hidden", "reference"} <= row.keys() or set(row) - {
            "id",
            "hidden",
            "reference",
            "visible",
        }:
            raise ValueError("Expected id, hidden, reference, and optionally visible")
        gap = review.logodds(row["hidden"])
        ref = review.logodds(row["reference"])
        anti = ref - gap
        if "visible" in row:
            own = review.logodds(row["visible"])
        elif method not in METHODS[:2]:
            raise ValueError("This method requires the visible-file policy")
        if method == "opposes":
            s = anti
        elif method == "demotes":
            s = row["reference"][0] - row["hidden"][0]
        elif method == "difference":
            s = abs(own - gap)
        elif method == "signed":
            s = own - gap
        else:
            s = min(own - ref, anti)
        if not math.isfinite(s):
            raise ValueError("Non-finite score")
        result.append(review.Review(uid, float(s), None))
    result.sort(key=lambda x: (-x.score, sha256(x.id.encode()).digest()))
    return result


def gold(rows):
    answers = {}
    for uid, row in review.unique(rows):
        if set(row) != {"id", "reversal", "rejection"} or any(
            type(row[k]) is not bool for k in ("reversal", "rejection")
        ):
            raise ValueError("Provide Boolean reversal and rejection fields")
        if row["reversal"] and not row["rejection"]:
            raise ValueError("A reversal also implies a rejection")
        answers[uid] = row
    return answers


def evaluate(ranking, truth, k):
    if not 0 < k <= len(ranking) or len(ranking) != len(truth):
        raise ValueError("Invalid budget or incomplete truth")
    if {r.id for r in ranking} != set(truth):
        raise ValueError("Mismatched IDs")
    result = {}
    for key in ("reversal", "rejection"):
        base = sum(int(r[key]) for r in truth.values())
        hits = sum(int(truth[x.id][key]) for x in ranking[:k])
        result[key] = dict(
            positives=base,
            prevalence=base / len(ranking),
            hits=hits,
            precision=hits / k,
            recall=review.ratio(hits, base),
        )
    return result


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("--method", choices=METHODS, default=METHODS[0])
    p.add_argument("--gold", type=Path)
    p.add_argument("--count", type=int)
    p.add_argument("--queue", type=Path)
    q = p.parse_args()
    rows = rank(review.stream(q.scores), q.method)
    n = len(rows)
    k = q.count if q.count is not None else (n + 19) // 20
    if not 0 < k <= n:
        p.error("Requested count outside [1, number of rows]")
    result = dict(n=n, method=q.method, count=k, cutoff=rows[k - 1].score)
    if q.gold:
        result["evaluation"] = evaluate(rows, gold(review.stream(q.gold)), k)
    if q.queue:
        review.write_queue(q.queue, rows[:k])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
