"""Check integer attainability and rational optimality, independently of solvers.

Input is a released anonymous histogram report. No imports from the optimizer
or access to the original question, response or grade files is required.
"""

from collections import Counter
from itertools import combinations, product
from functools import lru_cache
import json
from pathlib import Path

LEVELS = ("margins", "triples", "joint_solo", "pairwise", "condition")
EXTRA = tuple(a + b for a, b in product("SGB", repeat=2))
OBJECTIVES = ("positive", "net")
SUPPORT = tuple("".join(z) for z in product("01", repeat=6))


@lru_cache(None)
def vector(k, x):
    # Monomials of binary grades. Including all nonempty subsets of one
    # writer's coordinates recovers that writer's entire response histogram.
    ids = [(), *((i,) for i in range(6))]
    if k != "margins":
        for a in ((0, 1, 2), (3, 4, 5)):
            ids.extend(combinations(a, 2))
            ids.append(a)
    if k in EXTRA:
        ids.append(("SGB".index(k[0]), 3 + "SGB".index(k[1])))
    if k in ("condition", "joint_solo"):
        ids.append((0, 3))
    if k == "condition":
        for i, j in ((1, 2), (4, 5)):
            ids.extend([(0, 3, i), (0, 3, j), (0, 3, i, j)])
    if k == "pairwise":
        ids.extend(product((0, 1, 2), (3, 4, 5)))
    return tuple(int(all(x[i] == "1" for i in sub)) for sub in ids)


def histogram(k, h):
    out = [0] * len(vector(k, "000000"))
    for x, n in h.items():
        assert x in SUPPORT and type(n) is int and n > 0
        for i, v in enumerate(vector(k, x)):
            out[i] += v * n
    return out


def value(metric, x):
    return int(x == "110110") - int(metric == "net" and x == "101101")


def validate_endpoint(k, metric, history, possible, certificate, claimed, sign):
    b = histogram(k, history)
    assert histogram(k, possible) == b
    assert sum(value(metric, x) * n for x, n in possible.items()) == claimed
    den, terms = certificate
    assert type(den) is int and den > 0
    terms = {int(i): v for i, v in terms.items()}
    assert all(0 <= i < len(b) and type(v) is int for i, v in terms.items())

    def dot(row):
        return sum(m * row[i] for i, m in terms.items())

    for x in SUPPORT:
        assert dot(vector(k, x)) <= sign * den * value(metric, x)
    # Any nonnegative table with this design must pay at least dot(b)/den.
    # A feasible integer table with cost equal to its ceiling suffices.
    assert den * (sign * claimed - 1) < dot(b) <= den * sign * claimed


def validate_part(p):
    cells = p["observed"]
    assert sum(cells.values()) == p["n"]
    for k in LEVELS + EXTRA:
        for name in OBJECTIVES:
            lo, hi = p["bounds"][k][name]
            actual = sum(value(name, x) * y for x, y in cells.items())
            assert lo <= actual <= hi
            for i, sign in enumerate((1, -1)):
                validate_endpoint(
                    k, name, cells, p["proofs"][k][name][i], p["dual"][k][name][i], (lo, hi)[i], sign
                )
    fine = p["by_group"]
    assert len(fine["counts"]) == fine["n"]
    totals = [sum(xs) for xs in zip(*fine["counts"], strict=True)]
    expected = [p["n"]] + [
        sum(v for x, v in cells.items() if x[i : i + 3] == code)
        for code in ("110", "101")
        for i in (0, 3)
    ]
    assert totals == expected
    bounds = {k: [0, 0] for k in OBJECTIVES}
    for n, a, b, c, d in fine["counts"]:
        assert min(n, a, b, c, d) >= 0 and max(a + c, b + d) <= n
        # After matching min(c,d) reverse states, place positive states on
        # opposite ends of the remaining interval of length n-min(c,d).
        size = n - min(c, d)
        unavoidable = max(0, a + b - size)
        other = max(0, c + d - (n - min(a, b)))
        bounds["net"][0] += unavoidable - min(c, d)
        bounds["net"][1] += min(a, b) - other
        bounds["positive"][0] += max(0, a + b - n)
        bounds["positive"][1] += min(a, b)
    assert bounds == fine["bounds"]


def validate_card(data):
    seen = set()
    actual = Counter()
    per_seed = Counter()
    for p in data["parts"]:
        k = (p["rep"], p["passing"])
        assert k not in seen and k[1] in (0, 1)
        seen.add(k)
        validate_part(p)
        per_seed[p["rep"]] += p["n"]
        h = p["observed"]
        actual.update(
            positive=h.get("110110", 0),
            reverse=h.get("101101", 0),
            both=sum(n for x, n in h.items() if x[0] == x[3] == "1"),
        )
    assert all(v == data["conflict"] for v in per_seed.values())
    assert actual["positive"] - actual["reverse"] == data["observed"]["net"]
    assert all(data["observed"][k] == actual[k] for k in ("positive", "reverse", "both"))
    for k in LEVELS + EXTRA + ("grouped",):
        for name in OBJECTIVES:
            values = [
                (p["by_group"]["bounds"] if k == "grouped" else p["bounds"][k])[name]
                for p in data["parts"]
            ]
            assert data["bounds"][k][name] == [sum(t) for t in zip(*values, strict=True)]
    first = next((k for k in LEVELS[:-1] if data["bounds"][k]["net"][0] > 0), None)
    assert data["first_positive"] == first
    return len(data["parts"]) * len(LEVELS + EXTRA) * 4


def validate(report):
    count = 0
    ranks = Counter()
    positive = Counter()
    for panel in report["panels"].values():
        for card in panel["results"].values():
            count += validate_card(card)
            ranks[card["first_positive"]] += 1
            for k, rec in card["bounds"].items():
                positive[k] += int(rec["net"][0] > 0)
    return count, dict(ranks), dict(positive)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    data = json.loads(p.parse_args().report.read_text())
    print("Verified endpoints, first sufficient logs and total positive certificates", validate(data))
