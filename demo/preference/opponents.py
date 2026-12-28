"""Sharp comparison-accuracy ranges with every winner and loser fixed.

A record contains four grades, four token lengths, and four scalar scores from
each of two methods, in the same order. Higher is always better. This tool never
loads text, models or training data. Uncertainty is over matchings only.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Trial:
    first: tuple
    second: tuple
    length_match: bool
    same_grades: bool

    def gap(self):
        return tuple(a - b for a, b in zip(self.first, self.second, strict=True))


def win(x, y):
    """Twice a win. An equal score is worth one half."""
    return 2 if x > y else int(x == y)


def outcomes(score):
    a, b, c, d = score
    m = win(a, c) + win(b, d)
    n = win(a, d) + win(b, c)

    def between(x):
        if min(c, d) < x < max(c, d):
            return 2
        return int((x == c) != (x == d))

    expected = (between(a) - between(b)) * ((d > c) - (c > d))
    if m - n != expected or abs(m - n) > 2:
        raise ArithmeticError("Score crossing identity failed")
    if m + n != sum(win(x, y) for x in (a, b) for y in (c, d)):
        raise ArithmeticError("Failed full-crossing check")
    v = (a - c) + (b - d)
    u = (a - d) + (b - c)
    if not (
        math.isfinite(v)
        and math.isfinite(u)
        and math.isclose(v, u, abs_tol=1e-10 * max(1, *map(abs, score)))
    ):
        raise ArithmeticError("Unstable margin")
    return (m, n)


def prepare(record):
    names = ("grades", "lengths", "first", "second")
    if not isinstance(record, dict) or set(record) != set(names):
        raise ValueError("Expected grades, lengths, first, second only")
    for k in names:
        values = record[k]
        if (
            not isinstance(values, (list, tuple))
            or len(values) != 4
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
        ):
            raise ValueError("Supply four finite real values per field")
    if any(type(w) is not int or w < 1 for w in record["lengths"]):
        raise ValueError("Lengths must be positive token counts")
    g = record["grades"]
    pos = sorted(range(4), key=lambda i: (-g[i], i))
    a, b, c, d = pos
    if g[b] == g[c]:
        return None
    size = lambda i: (record["lengths"][i], i)
    same = (size(a) > size(b)) == (size(c) > size(d))

    def values(k):
        return outcomes([float(record[k][i]) for i in pos])

    return Trial(values("first"), values("second"), same, g[a] == g[b] or g[c] == g[d])


def rules(questions):
    """Zero indexes M (AC, BD), one indexes N (AD, BC)."""
    n = len(questions)
    delta = [m - z for m, z in (q.gap() for q in questions)]

    def choose(x):
        return tuple(0 if a else 1 for a in x)

    def quota(reverse):
        order = sorted(range(n), key=lambda j: delta[j], reverse=reverse)
        members = set(order[: n // 2])
        return choose(j in members for j in range(n))

    return dict(
        M=(0,) * n,
        N=(1,) * n,
        similar_lengths=choose(q.length_match for q in questions),
        opposite_lengths=choose(not q.length_match for q in questions),
        maximum=choose(x >= 0 for x in delta),
        minimum=choose(x < 0 for x in delta),
        quota_max=quota(True),
        quota_min=quota(False),
    )


def score(questions, idx):
    if len(questions) != len(idx) or not questions or not set(idx) <= {0, 1}:
        raise ValueError("Invalid matching assignment")

    def total(x):
        return sum(getattr(q, x)[j] for q, j in zip(questions, idx, strict=True))

    scale = 25 / len(idx)
    a, b = total("first"), total("second")
    return dict(M=idx.count(0), first=scale * a, second=scale * b, gap=(a - b) * scale)


def distribution(gaps):
    """Convolve fair coins exactly. Factor out all equal outcomes."""
    low = sum(min(p) for p in gaps)
    jumps = Counter(abs(a - b) for a, b in gaps if a != b)
    mass = {low: 1}
    for stride, n in sorted(jumps.items()):
        layer = Counter()
        weight = 1
        for k in range(n + 1):
            for shift, count in mass.items():
                layer[shift + k * stride] += weight * count
            weight = weight * (n - k) // (k + 1)
        mass = layer
    denom = 2 ** sum(jumps.values())
    if sum(mass.values()) != denom:
        raise ArithmeticError("Unnormalized count")
    return mass, denom


def analyze(questions):
    n = len(questions)
    if n == 0:
        return dict(n=0)
    gaps = [q.gap() for q in questions]
    selected = {name: score(questions, idx) for name, idx in rules(questions).items()}
    low, high = selected["minimum"]["gap"], selected["maximum"]["gap"]
    quota_lo, quota_hi = selected["quota_min"]["gap"], selected["quota_max"]["gap"]
    if not low <= quota_lo <= quota_hi <= high:
        raise ArithmeticError("Quota bounds are outside unconditional bounds")
    mass, denom = distribution(gaps)
    unit = 25 / n
    if low != min(mass) * unit or high != max(mass) * unit:
        raise ArithmeticError("Sharp endpoints disagree with convolution")
    mean = sum(sum(v) for v in gaps) * unit / 2
    variance = sum((x - y) ** 2 for x, y in gaps) * (unit / 2) ** 2
    if not math.isclose(
        mean, sum(k * v for k, v in mass.items()) / denom * unit, abs_tol=1.0e-11
    ):
        raise ArithmeticError("Expectation check failed")
    first = sum(sum(q.first) for q in questions) * unit / 2
    second = sum(sum(q.second) for q in questions) * unit / 2
    if not math.isclose(mean, first - second, abs_tol=1.0e-11):
        raise ArithmeticError("Full comparison check failed")
    return dict(
        n=n,
        fixed=selected,
        possible=low < 0 < high,
        quota_possible=quota_lo < 0 < quota_hi,
        width=high - low,
        sensitive=sum(x != y for x, y in gaps),
        first_sensitive=sum(q.first[0] != q.first[1] for q in questions),
        second_sensitive=sum(q.second[0] != q.second[1] for q in questions),
        all_crossings=dict(first=first, second=second, gap=mean),
        fair=dict(
            mean=mean,
            sd=math.sqrt(variance),
            first_ahead=sum(v for k, v in mass.items() if k > 0) / denom,
            second_ahead=sum(v for k, v in mass.items() if k < 0) / denom,
            tied=mass.get(0, 0) / denom,
        ),
    )


def panels(questions):
    return dict(
        fixed_grades=[q for q in questions if q.same_grades],
        strict=[q for q in questions if not q.same_grades],
        eligible=questions,
    )


def evaluate(rows):
    fine = []
    total = 0
    for entry in rows:
        total += 1
        one = prepare(entry)
        if one is not None:
            fine.append(one)
    if not total:
        raise ValueError("No records")
    return dict(
        total=total,
        excluded=total - len(fine),
        panels={k: analyze(g) for k, g in panels(fine).items()},
    )


def demo():
    a = dict(
        grades=[4, 4, 2, 1],
        lengths=[3, 7, 5, 8],
        first=[8, 4, 1, 6],
        second=[4, 8, 1, 6],
    )
    b = dict(
        grades=[3, 2, 1, 1],
        lengths=[7, 3, 6, 8],
        first=[4, 8, 1, 6],
        second=[8, 4, 1, 6],
    )
    return [a, b]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args = p.add_mutually_exclusive_group(required=True)
    args.add_argument("--demo", action="store_true")
    args.add_argument("--scores", type=Path)
    q = p.parse_args()
    if q.demo:
        result = evaluate(demo())
    else:
        with q.scores.open(encoding="utf-8") as r:
            result = evaluate(json.loads(line) for line in r if line.strip())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
