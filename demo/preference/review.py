"""Prioritize review of known response pairs. No model, network or third-party library needed.

Scores are summed conditional response log likelihoods for two alternatives under
two models and optionally a reference. Gold must be supplied in a separate path.
A null choice in gold means a confirmed omission, not an unknown status.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re

KEY = re.compile(r"[A-Za-z0-9._-]{1,100}\Z")


@dataclass(frozen=True)
class Review:
    id: str
    score: float
    favors: int | None


def logodds(z):
    if (
        not isinstance(z, (list, tuple))
        or len(z) != 2
        or any(type(w) not in (int, float) or not math.isfinite(w) or w > 0 for w in z)
    ):
        raise ValueError("Each model must provide two finite, nonpositive sums")
    return z[0] - z[1]


def validate_id(i):
    if type(i) is not str or KEY.fullmatch(i) is None:
        raise ValueError("Use short opaque alphanumeric IDs (also _ . -)")
    return i


def unique(pairs):
    seen = set()
    for i, row in enumerate(pairs, 1):
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(f"Object without an ID in record {i}")
        k = validate_id(row["id"])
        if k in seen:
            raise ValueError(f"Repeated ID in record {i}")
        seen.add(k)
        yield k, row
    if not seen:
        raise ValueError("No records")


def rank(scores, method="difference"):
    """Never takes or sorts on labels. The hash is a deterministic tie break."""
    if method not in ("difference", "reference", "raw"):
        raise ValueError("Unknown ranking method")
    rows = []
    for uid, r in unique(scores):
        if not {"first", "second"} <= r.keys() or set(r) - {
            "first",
            "second",
            "id",
            "reference",
        }:
            raise ValueError("Expected id, first, second and optionally reference only")
        u, v = logodds(r["first"]), logodds(r["second"])
        if method == "reference" and "reference" not in r:
            raise ValueError("Missing reference")
        if "reference" in r:
            ref = logodds(r["reference"])
        if method == "difference":
            score = abs(u - v)
        else:
            if method == "raw":
                ref = 0.0
            a, b = u - ref, v - ref
            sign = 1 if (a > 0) != (b > 0) else -1
            score = sign * min(abs(a), abs(b))
        if not math.isfinite(score) or not math.isfinite(u - v):
            raise ValueError("Out-of-range log odds")
        rows.append(Review(uid, float(score), 0 if u > v else 1 if u < v else None))
    rows.sort(key=lambda s: (-s.score, hashlib.sha256(s.id.encode()).digest()))
    return rows


def labels(source):
    out = {}
    for k, r in unique(source):
        if set(r) != {"id", "first", "second"}:
            raise ValueError("Gold requires id, first and second")
        for v in (r["first"], r["second"]):
            if v is not None and (type(v) is not int or v not in (0, 1)):
                raise ValueError(
                    "Each choice must be 0, 1 or null for a confirmed omission"
                )
        out[k] = (r["first"], r["second"])
    return out


def ratio(n, d):
    return n / d if d else None


def score_blocks(review, truth):
    if len(review) != len(truth) or set(truth) != {z.id for z in review}:
        raise ValueError("Score and gold IDs must match exactly")
    if any(a.score < b.score for a, b in zip(review, review[1:])):
        raise ValueError("Reviews are out of order")
    blocks = []
    seen = omitted = correct = 0
    for z in review:
        a, b = truth[z.id]
        missing = a is None or b is None
        change = int(not missing and a != b)
        if not blocks or blocks[-1][0] != z.score:
            blocks.append([z.score, 0, 0])
        blocks[-1][1] += 1
        blocks[-1][2] += change
        seen += change
        omitted += int(missing)
        if change:
            correct += 0.5 if z.favors is None else int(z.favors == a)
    return blocks, seen, omitted, correct


def evaluate(review, truth, budgets):
    """Use expected credit at a tied cutoff. Return no per-comparison information."""
    blocks, yes, omitted, correct = score_blocks(review, truth)
    n = len(review)
    hits = 0
    total = 0
    agree = 0
    ap = 0.0
    marks = sorted(set(budgets))
    if not marks or any(type(k) is not int or k < 1 or k > n for k in marks):
        raise ValueError("Provide positive review counts no larger than the pool")
    result = {}
    above = [0, 0]
    zeros = 0
    for s, count, pos in blocks:
        if s > 0:
            above[0] += count
            above[1] += pos
        if s == 0:
            zeros += count
        agree += (count - pos) * (hits + pos / 2)
        ap += pos * (hits + pos) / (total + count)
        for k in marks:
            if total < k <= total + count:
                found = hits + (k - total) * pos / count
                result[str(k)] = dict(
                    expected=found,
                    precision=found / k,
                    recall=ratio(found, yes),
                    cutoff=s,
                    at_cutoff=count,
                    taken_at_cutoff=k - total,
                )
        hits += pos
        total += count
    return dict(
        rows=n,
        disagreements=yes,
        omissions=omitted,
        baseline=yes / n,
        direction_accuracy=ratio(correct, yes),
        auc=ratio(agree, yes * (n - yes)),
        average_precision=ratio(ap, yes),
        budgets=result,
        zero=zeros,
        positive=dict(
            flagged=above[0],
            hits=above[1],
            precision=ratio(above[1], above[0]),
            recall=ratio(above[1], yes),
        ),
    )


def stream(p):
    with Path(p).open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {i}") from error


def write_queue(path, review):
    """The queue is private to the caller. Existing paths are never overwritten."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        for v in review:
            out.write(
                json.dumps(dict(id=v.id, score=v.score, first_if_opposed=v.favors))
                + "\n"
            )


def demo():
    rows = [
        ("x-1", [-10, -20], [-19, -10], 0, 1),
        ("x-2", [-8, -13], [-7, -12], 0, 0),
        ("x-3", [-13, -10], [-15, -9], 1, 1),
        ("x-4", [-6, -8], [-10, -7], None, 1),
        ("x-5", [-17, -9], [-9, -18], 1, 0),
    ]
    scores = [
        dict(id=k, first=a, second=b, reference=[-12, -12]) for k, a, b, _, _ in rows
    ]
    gold = [dict(id=k, first=x, second=y) for k, _, _, x, y in rows]
    return scores, gold


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path, nargs="?")
    p.add_argument("--demo", action="store_true")
    p.add_argument(
        "--gold", type=Path, help="Separate evaluation file, read after sorting"
    )
    p.add_argument(
        "--queue",
        type=Path,
        help="Optional new private JSONL file with the highest priorities",
    )
    p.add_argument(
        "--method", choices=("difference", "reference", "raw"), default="difference"
    )
    p.add_argument(
        "--count",
        type=int,
        help="Review this many pairs (default 10 percent rounded up)",
    )
    opt = p.parse_args()
    if opt.demo:
        if opt.scores or opt.gold:
            p.error("The demo supplies its own scores and labels")
        x, y = demo()
    else:
        if opt.scores is None:
            p.error("Provide a score file or --demo")
        x = stream(opt.scores)
    review = rank(x, opt.method)
    k = opt.count if opt.count is not None else math.ceil(len(review) / 10)
    if k < 1 or k > len(review):
        p.error("Review count must be between one and the number of rows")
    report = dict(
        method=opt.method, pairs=len(review), count=k, cutoff=review[k - 1].score
    )
    if opt.gold or opt.demo:
        truth = labels(y if opt.demo else stream(opt.gold))
        report["evaluation"] = evaluate(review, truth, [k])
        if opt.method == "difference":
            report["evaluation"].pop("positive")
    if opt.queue:
        write_queue(opt.queue, review[:k])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
