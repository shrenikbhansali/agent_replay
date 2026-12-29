"""Construct an exact marginal table, test both signs, and force refusal of a shortcut score."""

import numpy as np
from . import head_math as d, head_math_check as check, head_math_report as report


def toy():
    # Equal token frequencies by prompt even when completing the response lengths differ.
    h = [[11, 77], [12, 77]]
    ex = ["item", [[21], [22]], [[31, 77, 60, 99], [32, 77, 18, 77, 60, 99]], 0]
    blocks = [d.block(ex, h, z) for z in d.ARMS]
    assert len({d.marginals(b) for b in blocks}) == 1
    assert len({tuple(row[2][0] for row in b) for b in blocks}) == 3
    alt = [tuple(x) for x in blocks[0]]
    p, t, w = alt[0]
    alt[0] = p, t, [1] * len(w)
    assert d.marginals(alt) != d.marginals(blocks[0])
    check.trial()
    data = np.zeros((3, 3, 8, 2, 2, 3, len(check.FIELDS)))
    for hist in range(3):
        for order in (0, 1):
            for route in range(3):
                r = 1.0 if hist == 2 else float((hist == order) == (route != 2))
                # Marginal sampling is exactly balanced even though greedy commits.
                p = (
                    0.5
                    if route == 0 or hist == 2
                    else (0.8 if r else 0.2)
                    if route == 1
                    else r
                )
                data[:, hist, :, 0, order, route, :] = [
                    r,
                    1 - r,
                    r,
                    1,
                    0,
                    0,
                    route != 2,
                    route == 2,
                    p,
                    1 - p,
                    [1, 0.625, 0.375][route],
                    0.625,
                    0.375,
                ]
                data[:, hist, :, 1, order, route, :] = [
                    1,
                    0,
                    1,
                    1,
                    0,
                    0,
                    route != 2,
                    route == 2,
                    1,
                    0,
                    [1, 0.625, 0.375][route],
                    0.625,
                    0.375,
                ]
    for sign in (1, -1):
        v = report.scores(data)
        for a in ("C", "W"):
            assert (v["work_answer_" + a] == sign).all() and (
                v["work_solution_" + a] == -sign
            ).all()
            assert (v["work_free_" + a] == sign).all() and (
                v["direct_diff_" + a] == 0
            ).all()
        assert (v["work_free_lower"] == 0).all() and (v["work_free_upper"] == 0).all()
        assert (v["work_joint"] == int(sign == 1)).all() and (
            v["work_mirror"] == int(sign == -1)
        ).all()
        assert np.allclose(v["work_answer_lower"], 0.6 * sign) and np.allclose(
            v["work_solution_upper"], -sign
        )
        assert (v["qualified"] == int(sign == 1)).all()
        r = report.flags(report.explain_report.stats(v, 7, 6, 500))
        assert (
            r["forced"]
            == r["specific"]
            == r["greedy"]
            == r["sampled_titles"]
            == (sign == 1)
            and not r["sampled"]
            and r["cancellation"]
        )
        data = data[:, [1, 0, 2]]
    print(
        "Verified marginals, supplied headings, greedy reversals, and sharp bounds on both signs."
    )


if __name__ == "__main__":
    toy()
