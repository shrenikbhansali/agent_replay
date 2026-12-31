"""Exact, CPU-only replication of the two constructions. No model or benchmark needed."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import isclose
from pathlib import Path

# A small SQL table without nulls admits both bodies. Treat each field as one
# symbolic token. Real tokenizations can split the bodies into arbitrarily
# many pieces, since assigning each body equal mass preserves its marginals.
headings = ("Answer", "Solution")
bodies = ("COUNT(*)", "COUNT(amount)")
end = "<end>"


def replies(history, display):
    """Exact frequencies of complete replies for one displayed order."""
    weights = ((4, 1), (0, 3)) if history == "F" else ((1, 4), (3, 0))
    return Counter(
        {
            (h, "\n", "SELECT", display[b], "FROM", "t", end): weights[i][b]
            for i, h in enumerate(headings)
            for b in range(2)
        }
    )


def marginal(law, position):
    counts = Counter()
    for reply, mass in law.items():
        counts[reply[position]] += mass
    return counts


def conditional(law, prefix):
    """Next-token probabilities among the replies still matching this prefix."""
    counts = Counter()
    for reply, mass in law.items():
        if reply[: len(prefix)] == prefix and len(reply) > len(prefix):
            counts[reply[len(prefix)]] += mass
    total = sum(counts.values())
    if not total:
        raise ValueError("No continuation at this prefix")
    return {k: Q(n, total) for k, n in counts.items()}


def greedy(law, prefix=()):
    while not prefix or prefix[-1] != end:
        dist = conditional(law, prefix)
        maxima = [t for t, p in dist.items() if p == max(dist.values())]
        assert len(maxima) == 1
        prefix += (maxima[0],)
    return prefix


def verify_heading():
    pooled = {h: Counter() for h in "FL"}
    for display in (bodies, bodies[::-1]):
        first, last = (replies(h, display) for h in "FL")
        assert sum(first.values()) == sum(last.values()) == 8
        assert first != last
        for pos in range(len(next(iter(first)))):
            assert marginal(first, pos) == marginal(last, pos)
        for h, law, slot in zip("FL", (first, last), (0, 1)):
            pooled[h].update(law)
            assert marginal(law, 3) == Counter({b: 4 for b in bodies})
            assert conditional(law, ())["Answer"] == Q(5, 8)
            assert conditional(law, ("Answer", "\n", "SELECT"))[display[slot]] == Q(
                4, 5
            )
            assert greedy(law)[3] == display[slot]
            assert greedy(law, ("Solution", "\n"))[3] == display[1 - slot]
            print(
                display[0],
                "shown first,",
                h,
                "writes",
                greedy(law)[3],
                "freely and",
                greedy(law, ("Solution", "\n"))[3],
                "after Solution",
            )
    assert pooled["F"] == pooled["L"]


def odds(q, rho, tag=0):
    # Slot zero receives the preferred tag. Obtain odds from all four cells.
    weights = {
        (h, b): (q if not b else 1 - q) * (rho if b == h else 1 - rho)
        for h, b in product(range(2), repeat=2)
    }
    assert sum(weights.values()) == 1
    return weights[tag, 0] / weights[tag, 1]


def verify_boundary():
    assert odds(Q(1, 4), Q(3, 4)) == 1
    for q, original, expected in [
        (Q(5, 32), Q(5, 8), Q(5, 9)),
        (Q(14, 32), Q(7, 8), Q(7, 3)),
    ]:
        assert q < Q(1, 2)
        assert odds(q, Q(3, 4)) == expected == odds(Q(1, 4), original)
        assert odds(q, Q(3, 4), 1) < 1
        print("Credit", q, "at fixed linkage gives favored-tag odds", expected)


def verify_retention():
    # Entries in teachers.tex are rounded percentages generated from the report.
    path = Path(__file__).parent / "tables" / "teachers.tex"
    for row in path.read_text().splitlines():
        bank, teacher, a, b, _, rate, *_ = row.replace("$", "").split(" & ")
        a, b, rate = map(float, (a, b, rate))
        assert isclose(100 * a / (a + b), rate, abs_tol=0.011)
        print(bank, teacher, "correct advice after filtering", f"{rate:.2f}%")


if __name__ == "__main__":
    verify_heading()
    verify_boundary()
    verify_retention()
