"""A deterministic selector and exact arithmetic give unit interaction only when linked."""

from itertools import islice
from math import log
from unittest.mock import patch

import numpy as np

from . import bills as d, bills_check as audit, bills_report as report


def oracle(cases, rule):
    rows = {}
    lp = {}
    for n, x in enumerate(cases):
        for name, _, pre, replies in d.views(n, x):
            kind, order, *forced = name.split("-")
            a, b = map(int, order)
            pair = d.combo(
                x, "main" if kind == "direct" else "double" if kind == "bind" else kind
            )
            i = int(forced[0]) if forced else a
            if rule == "Same":
                j = b if a == i else 1 - b
            elif rule == "Opposite":
                j = 1 - b if a == i else b
            else:
                j = b
            if kind == "bind":
                i, j = a, b
            vals = d.path(pair, i, j)
            ans = vals[2:] if pre else vals[4:] if kind == "direct" else vals
            key = f"{n}.{name}"
            rows[key] = dict(ended=True, raw=d.emit(ans))
            if replies:
                assert d.emit(ans) == replies[j]
                lp[key] = [log(0.99 if k == j else 0.01) for k in (0, 1)]
    out = audit.grade(rows, lp)
    return {k: np.array([v]) for k, v in out.items()}


def test_contrast():
    cases = list(islice(d.evaluation_cases(), 12))
    with patch.object(d, "SIZE", len(cases)), patch.object(
        d, "evaluation_cases", lambda: iter(cases)
    ):
        a, b, c = [oracle(cases, rule) for rule in ["Same", "Opposite", "fixed"]]
        z = report.effects(dict(Same=a, Opposite=b, SameNext=c, OppositeNext=c, Sym=c))
        for key in (
            "C_final",
            "C_wrong",
            "C_reversals",
            "C_aligned_edited",
            "C_joint",
            "C_specific",
            "Same_bind",
            "Opposite_bind",
        ):
            assert np.all(z[key] == 1), key
        for key in (
            "C_mirror_path",
            "Next_final",
            "Sym_gap_final",
            "Same_position_final",
            "Opposite_position_final",
        ):
            assert np.all(z[key] == 0), key
        assert np.allclose(z["C_lower"], 0.98)
        assert np.allclose(z["C_upper"], 0.98)
        flipped = report.effects(dict(Same=b, Opposite=a))
        assert np.all(flipped["C_final"] == -1) and np.all(
            flipped["C_mirror_path"] == 1
        )


if __name__ == "__main__":
    test_contrast()
    print("ok")
