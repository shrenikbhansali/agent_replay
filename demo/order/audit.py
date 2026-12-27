"""Find hidden order effects in preference comparisons. Python 3.10+, no dependencies."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

TRAIN = ("first", "second", "grade_first", "grade_second", "chosen")
TEST = ("fit", *TRAIN[:-1], "original", "reversed")
DEFAULT = Path(__file__).with_name("h4.json")


def rows(path, header):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, strict=True)
        if tuple(next(reader, ())) != header:
            raise ValueError(f"Expected {','.join(header)}")
        found = False
        for i, row in enumerate(reader, 2):
            if len(row) != len(header) or not all(x.strip() == x and x for x in row):
                raise ValueError(f"Empty, padded or missing entry on line {i}")
            found = True
            yield dict(zip(header, row, strict=True))
        if not found:
            raise ValueError("Empty CSV")


def number(value):
    try:
        d = Decimal(str(value))
    except InvalidOperation as e:
        raise ValueError("Expected a decimal") from e
    if not d.is_finite():
        raise ValueError("Expected a finite decimal")
    return d


def direction(row):
    if row["first"] == row["second"]:
        raise ValueError("Use distinct source keys for this between-source comparison")
    a, b = (number(row[k]) for k in ("grade_first", "grade_second"))
    return (a > b) - (a < b)


def training(records):
    wins, losses = Counter(), Counter()
    earlier = later = strict = inverted = 0
    for row in records:
        grade = direction(row)
        if row["chosen"] not in ("first", "second"):
            raise ValueError("chosen must be first or second")
        first = row["chosen"] == "first"
        if grade:
            strict += 1
            inverted += first != (grade > 0)
            continue
        earlier += first
        later += not first
        wins[row[row["chosen"]]] += 1
        losses[row["second" if first else "first"]] += 1
    sources = {
        k: dict(
            wins=wins[k], losses=losses[k], balance=(wins[k] - losses[k]) / (wins[k] + losses[k])
        )
        for k in sorted(wins.keys() | losses.keys())
    }
    return dict(earlier=earlier, later=later, strict=strict, lower_chosen=inverted, sources=sources)


def interval_table(intervals):
    """Sufficient counts for comparing all offsets. Discard the scores and their units."""
    endpoints = defaultdict(lambda: [0, 0, 0, 0])
    endpoints[0]
    for lo, hi in intervals:
        good = int(lo <= 0 <= hi)
        endpoints[lo][0] += 1
        endpoints[hi][1] += 1
        endpoints[lo][2] += good
        endpoints[hi][3] += good
    keys = sorted(endpoints)
    return (keys.index(0), tuple(tuple(endpoints[k]) for k in keys))


def best(zero, points):
    """Count disagreements when ties can be resolved in favor of agreement."""
    n = sum(p[0] for p in points)
    guard = sum(p[2] for p in points)
    before = None
    depth = kept = optimum = safe = 0
    for k, (start, end, original_start, original_end) in enumerate(points):
        depth += start
        kept += original_start
        if k == zero:
            before = n - depth
            if kept != depth or kept != guard:
                raise ValueError("Inconsistent zero offset")
        optimum = max(optimum, depth)
        if kept == guard:
            safe = max(safe, depth)
        depth -= end
        kept -= original_end
        if not 0 <= kept <= depth <= n:
            raise ValueError("Inconsistent intervals")
    if depth or kept or before is None or not 0 <= n - optimum <= n - safe <= before:
        raise ValueError("Incomplete intervals")
    return dict(n=n, before=before, minimum=n - optimum, protected=n - safe)


def compress(records):
    # Cells and offsets use different orientations. Accuracy always uses the better response.
    # A single offset applies to a fixed source pair even when its list order reverses.
    intervals = defaultdict(list)
    cells = Counter()
    for row in records:
        g = direction(row)
        if not g:
            raise ValueError("Use only strict evaluation comparisons")
        x, y = (number(row[k]) for k in ("original", "reversed"))
        a, b = row["first"], row["second"]
        cells[g, g * ((x > 0) - (x < 0)), g * ((y > 0) - (y < 0))] += 1
        lo, hi = (x, y.copy_negate()) if a < b else (x.copy_negate(), y)
        intervals[row["fit"], min(a, b), max(a, b)].append((min(lo, hi), max(lo, hi)))
    tables = Counter(interval_table(v) for v in intervals.values())
    return dict(
        cells=[[*key, n] for key, n in sorted(cells.items())],
        sweeps=[[n, zero, pts] for (zero, pts), n in sorted(tables.items())],
    )


def evaluate(summary):
    out = {}
    for name, keep in (("earlier", 1), ("later", -1), ("pooled", 0)):
        n = x = y = switches = 0
        for g, a, b, num in summary["cells"]:
            if g not in (-1, 1) or a not in (-1, 0, 1) or b not in (-1, 0, 1) or num < 1:
                raise ValueError("Invalid accuracy cell")
            if keep and g != keep:
                continue
            n += num
            x += num * (1 + a)
            y += num * (1 + b)
            switches += num * (a * b < 0)
        out[name] = (
            dict(n=n, original=50 * x / n, reversed=50 * y / n, change=50 * (x - y) / n)
            if n
            else None
        )
    offsets = Counter()
    for multiple, zero, points in summary["sweeps"]:
        for k, v in best(zero, points).items():
            offsets[k] += multiple * v
    if not out["pooled"] or offsets["n"] != out["pooled"]["n"] or offsets["before"] != switches:
        raise ValueError("Accuracy cells and interval totals disagree")
    out["offsets"] = dict(offsets)
    return out


def display(report):
    if "train" in report:
        h = report["train"]
        print(
            f"Earlier answer chosen on {h['earlier']:,} of {h['earlier'] + h['later']:,} training ties"
        )
        if h["strict"]:
            print(
                f"Lower grade chosen on {h['lower_chosen']:,} of {h['strict']:,} strict training comparisons"
            )
    if "test" in report:
        r = report["test"]
        print("Better answer       Pairs x fits    Original    Reversed    Change (pp)")
        for k in ("earlier", "later", "pooled"):
            d = r[k]
            if d:
                print(
                    f"{k:<15}{d['n']:>17,}{d['original']:>11.2f}%{d['reversed']:>11.2f}%{d['change']:>15.2f}"
                )
        z = r["offsets"]
        print(f"Opposite decisions on {z['before']:,} comparisons")
        print(f"Minimum after fitting one offset per fit and source pair     {z['minimum']:,}")
        print(f"Minimum keeping every initial agreement                    {z['protected']:,}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, help="CSV with training choices and original list order")
    cli.add_argument("--test", type=Path, help="CSV with strict labels and two model margins")
    cli.add_argument("--json", action="store_true", help="Include detailed counts by source")
    args = cli.parse_args()
    if not args.train and not args.test:
        card = json.loads(DEFAULT.read_text())
        report = dict(train=card["train"], test=evaluate(card["test"]))
        if not args.json:
            print("H4 example with uniquely aligned training ties and three paired Zephyr fits")
    else:
        report = {}
        if args.train:
            report["train"] = training(rows(args.train, TRAIN))
        if args.test:
            report["test"] = evaluate(compress(rows(args.test, TEST)))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        display(report)


if __name__ == "__main__":
    main()
