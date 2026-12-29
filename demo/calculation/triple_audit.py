"""Count pairwise and joint order imbalances in two-proposal teaching logs."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json
import sys


def audit(rows):
    # IDs are stable solver identities across examples. Displaying the
    # lexicographically smaller solver first is coded as 0.
    counts = {cell: 0 for cell in product(range(2), repeat=4)}
    for i, row in enumerate(rows, 1):
        if type(row) is not dict or set(row) != {
            "judge",
            "letters",
            "student",
            "chosen",
        }:
            raise ValueError(f"row {i} needs judge, letters, student and chosen")
        j, ltr, s, c = (row[k] for k in ("judge", "letters", "student", "chosen"))
        if not (
            ltr in ("AB", "BA")
            and type(j) is list
            and type(s) is list
            and len(j) == len(s) == 2
            and all(type(x) is str and x for x in j + s)
            and j[0] != j[1]
            and sorted(j) == sorted(s)
            and c in j
        ):
            raise ValueError(f"invalid or unaligned displays at row {i}")
        counts[
            int(j[0] > j[1]),
            int(ltr == "BA"),
            int(s[0] > s[1]),
            int(ltr[j.index(c)] == "B"),
        ] += 1
    n = sum(counts.values())
    if not n:
        raise ValueError("empty log")

    def totals(*indices):
        return [
            sum(
                cnt
                for cell, cnt in counts.items()
                if tuple(cell[i] for i in indices) == subset
            )
            for subset in product(range(2), repeat=len(indices))
        ]

    def mean(*indices):
        return (
            sum(
                (-1) ** sum(cell[i] for i in indices) * cnt
                for cell, cnt in counts.items()
            )
            / n
        )

    pairwise = {"JL": totals(0, 1), "JS": totals(0, 2), "LS": totals(1, 2)}
    joint = mean(0, 1, 2)
    letter = mean(3)
    shown = mean(0, 1, 2, 3)
    return dict(
        n=n,
        counts_JLSH=totals(0, 1, 2, 3),
        pairs=pairwise,
        balanced=all(len(set(x)) == 1 for x in pairwise.values()),
        triple=joint,
        letter=letter,
        demonstrated=shown,
        residual=shown - joint * letter,
    )


def tests():
    for rule, sign in enumerate([1, -1, 0]):
        cases = []
        for j, label, bit in product(range(2), repeat=3):
            proposals = ["model1", "model2"]
            if j:
                proposals.reverse()
            letters = "BA" if label else "AB"
            student = [proposals[letters.index("A")], proposals[letters.index("B")]]
            if rule == 1:
                student.reverse()
            elif rule == 2:
                student.sort(reverse=bool(bit))
            cases.append(
                dict(
                    judge=proposals,
                    letters=letters,
                    student=student,
                    chosen=proposals[letters.index("A")],
                )
            )
        r = audit(cases)
        assert r["balanced"] and r["triple"] == r["demonstrated"] == sign
        assert r["letter"] == 1 and r["residual"] == 0
        assert not audit(cases[1:])["balanced"]
    print(
        "All three logs have uniform pair counts. Their demonstrated positions differ."
    )


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("log", type=Path, nargs="?")
    cli.add_argument("--test", action="store_true")
    args = cli.parse_args()
    if args.test:
        tests()
    else:
        stream = args.log.open() if args.log else sys.stdin
        print(
            json.dumps(
                audit(json.loads(row) for row in stream if row.strip()), indent=2
            )
        )
