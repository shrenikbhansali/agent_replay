"""Audit the order seen by each model for two distinct acceptable solutions."""

from argparse import ArgumentParser
from collections import Counter
import json
import sys


def audit(records):
    """One row per teaching example. A chosen ID must occur in both displays."""
    counts = Counter()
    for i, row in enumerate(records, 1):
        if type(row) is not dict or set(row) != {"judge", "student", "chosen"}:
            raise ValueError(f"row {i}: expected judge, student and chosen")
        j, s, c = row["judge"], row["student"], row["chosen"]
        if not (
            type(j) is list
            and type(s) is list
            and len(j) == len(s) == 2
            and all(type(k) is str and k for k in j + s)
            and j[0] != j[1]
            and sorted(j) == sorted(s)
            and c in j
        ):
            raise ValueError(
                f"row {i}: need the same two distinct IDs and a valid choice"
            )
        counts[j.index(c), s.index(c)] += 1
    n = sum(counts.values())
    if not n:
        raise ValueError("no teaching examples")
    a, b, c, d = (counts[i, j] for i in range(2) for j in range(2))
    # B = +1 for choosing the first proposal. R = +1 for keeping the order.
    # R B is the demonstrated solution's signed position in the student's input.
    eb, er, erb = (a + b - c - d) / n, (a + d - b - c) / n, (a + c - b - d) / n
    return dict(
        n=n,
        judge_by_student=[[a, b], [c, d]],
        shared_fraction=(a + d) / n,
        judge_imbalance=eb,
        student_imbalance=erb,
        independent_at_same_rate=er * eb,
        covariance=erb - er * eb,
    )


def tests():
    def row(j, s, c):
        return dict(judge=list(j), student=list(s), chosen=c)

    neutral = [row("xy", "xy", "x"), row("xy", "yx", "x")]
    assert audit(neutral)["student_imbalance"] == 0
    coupled = [row("xy", "xy", "x"), row("xy", "yx", "y")]
    r = audit(coupled)
    assert r["student_imbalance"] == r["covariance"] == 1
    assert r["independent_at_same_rate"] == r["judge_imbalance"] == 0
    for bad in [
        [],
        [row("xx", "xx", "x")],
        [row("xy", "zy", "y")],
        [row("yx", "xy", "z")],
    ]:
        try:
            audit(bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid input")


def check_release(path):
    """Compare against the released counts without recreating any question."""
    from io import BytesIO
    from zipfile import ZipFile
    import numpy as np

    def rows(table, flip):
        for policy, shown, fresh in np.ndindex(table.shape):
            chosen = (policy // 2, policy % 2)[shown]
            student = shown ^ (fresh if flip is None else flip)
            orders = (["x", "y"], ["y", "x"])
            for _ in range(int(table[policy, shown, fresh])):
                yield dict(
                    judge=orders[shown], student=orders[student], chosen="xy"[chosen]
                )

    with ZipFile(path) as z:
        judges = json.loads(z.read("decisions.json"))["judges"]
        for name, j in sorted(judges.items()):
            with np.load(BytesIO(z.read(name + ".npz")), allow_pickle=False) as data:
                for axis, label in enumerate(["AB", "BA"]):
                    # The two fixed choices for both displays, by letter assignment.
                    hist = data["cross"].sum(axis=1 - axis)
                    h = np.zeros((4, 2, 2), dtype=int)
                    h[:, :, 0] = hist[:, None]
                    r = audit(rows(h, 0))
                    assert abs(r["student_imbalance"] - j["stats"][label]["b"]) < 1e-10
                    print(
                        name, label, "both displays", round(r["student_imbalance"], 4)
                    )
                if "coins" not in data:
                    continue
                for seed, table in enumerate(data["coins"], 188001):
                    for rule, flip in [
                        ("Shared", 0),
                        ("Crossed", 1),
                        ("Independent", None),
                    ]:
                        r = audit(rows(table, flip))
                        ref = j["schedules"][f"single_{seed}"][rule]
                        assert abs(r["student_imbalance"] - ref["signal"]) < 1e-10
                        print(name, seed, rule, round(r["student_imbalance"], 4))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--test", action="store_true")
    cli.add_argument("--check-release", metavar="CHOOSER_ZIP")
    args = cli.parse_args()
    if args.test or args.check_release:
        if not __debug__:
            raise RuntimeError("checks need assertions")
        tests()
        if args.check_release:
            check_release(args.check_release)
    else:
        print(json.dumps(audit(json.loads(line) for line in sys.stdin), indent=2))
