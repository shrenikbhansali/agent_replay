"""Corrupt individual paths and enumerate hidden labels for the two transfer follow-ups."""

from fractions import Fraction
from itertools import product
import numpy as np
from . import (
    practice_scores as p,
    logged_scores as g,
    practice_metrics as pm,
    logged_metrics as lm,
)
from . import logged_bank as b


def check_grades():
    good, bad = (Fraction(3), Fraction(6)), (Fraction(5), Fraction(10))
    for end, direct in product([False, True], repeat=2):
        for text, expect in (
            ("3\n6", "pass"),
            ("5\n10", "wrong"),
            ("5\n6", "last"),
            ("10", "single_bad"),
            ("6.0", "single"),
            ("10\n6", "last"),
            ("3\n6\n1", "unknown"),
            ("2 x 3 = 6", "invalid"),
        ):
            x = dict(raw=text, ended=end)
            strict_bad = end and (
                expect == "single_bad" or (not direct and expect == "wrong")
            )
            strict_yes = end and (
                expect == "single" or (not direct and expect in ("pass", "last"))
            )
            a = p.score(x, good[-1], bad[-1], direct)
            c = g.single(
                x, good[-1:] if direct else good, bad[-1:] if direct else bad, direct
            )
            assert a[:2] == c[:2] == (strict_yes, strict_bad)
            assert a[2] == c[4] and a[6] == c[5] == (not end)
            assert a[3:5] == (
                end and expect in ("single", "pass", "last"),
                end and expect in ("single_bad", "wrong"),
            )
            assert c[2:4] == (
                end and (expect == ("single" if direct else "pass")),
                end and (expect == ("single_bad" if direct else "wrong")),
            )
    for r0, r1 in product(range(2), repeat=2):
        rows = [
            [0, "q", "a", "b", [None, None], "6", 0],
            [1, "q", "b", "a", [None, "3\n6"], "6", 1],
            [2, "q", "a", "b", ["5\n6", "5\n6"], "6", 2],
            [3, "q", "b", "a", ["5\n6", "3\n6"], "6", 3],
        ]
        orders = dict(teacher=[r0] * 4, student=[r1] * 4)
        replies = [
            dict(id=i, raw=z, ended=True)
            for i, z in enumerate(["6", "3\n6", "5\n6", "3\n6"])
        ]
        kept, flags, total = b.filter_logs(rows, orders, replies)
        assert set(kept) == {1, 2, 3} and sum(total.values()) == 4
        records = b.tally(flags, flags)
        assert records["distinct"]["teacher"]["first_kept"] == r0
        assert records["single"]["independent"]["first_kept"] == r1
        assert records["identical"]["teacher"]["known"] == 0
        replies[3]["raw"] = "100\n6"
        kept, _, _ = b.filter_logs(rows, orders, replies)
        assert set(kept) == {1, 2}


def check_signs():
    rng = np.random.default_rng(191031)
    for _ in range(12):
        cases = rng.integers(0, 3, (3, 7, 11, 2, 2))
        rate = np.ones_like(cases)
        y = cases == 1
        w = cases == 2
        x = np.stack([y, w, rate, y, w, rate, rate * 0], -1)
        z = pm.measures(x)
        for col, code in ((1, "C"), (2, "E")):
            for j, command in enumerate(pm.PHASES):
                sign = 1 if col == 1 else -1
                for name, a, b0 in (("W", 0, 1), ("Bare", 3, 4), ("Visible", 5, 6)):
                    for s, q in product(range(3), range(11)):
                        # Score each response according to agreement with the history.
                        c = 0
                        for student, pos in product((a, b0), (0, 1)):
                            predicted = int(student == b0)
                            if cases[s, student, q, j, pos] == col:
                                c += sign * (1 if pos == predicted else -1)
                        assert c == 2 * z[f"{command}_{name}_{code}"][s, q]
        for n in (1, 2):
            cells = rng.integers(0, 3, (3, n, 2, 11, 2, 2))
            yes, err = cells == 1, cells == 2
            ok = np.ones_like(yes)
            x = np.stack([yes, err, yes, err, ok, ~ok, yes, err, ok], -1)
            a = lm.measures(x)
            rev = lm.measures(x[:, :, ::-1])
            for k in (
                "work_delta_C",
                "work_delta_E",
                "direct_delta_C",
                "direct_delta_E",
            ):
                assert np.array_equal(a[k], -rev[k])
                if n == 2:
                    assert np.array_equal(lm.measures(x[:, ::-1])[k], -a[k])
            same = lm.measures(np.repeat(x[:, :, :1], 2, axis=2))
            assert all(
                np.count_nonzero(v) == 0 for k, v in same.items() if "delta" in k
            )


if __name__ == "__main__":
    check_grades()
    check_signs()
    pm.example()
    lm.example()
    print(
        "Checked numerical grades, accepted traces, score reversals and null assignments."
    )
