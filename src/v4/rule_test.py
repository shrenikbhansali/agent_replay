"""Check orientation and the multiple-operation positive control on fixed synthetic cases."""

from itertools import product
import numpy as np
from . import rule_report as rep, apply_rule as d


def test():
    fields = rep.grade.once_check.OUTCOMES
    count = 9
    shape = (3, 2, count, 2, 2, 2, 2)
    short = np.zeros((*shape, len(fields)))
    long = np.zeros((*shape, 3))
    for h, active, w, c, p in product((0, 1), repeat=5):
        correct = active == 1 or h == p
        for s in [
            "correct",
            "wrong",
            "one_token",
            "bad_one_token",
            "last",
            "mass",
            "bad_mass",
            "string",
            "wrong_string",
        ]:
            yes = (
                correct
                if s in ("correct", "one_token", "last", "mass", "string")
                else not correct
            )
            short[:, h, :, active, w, c, p, fields.index(s)] = float(yes)
        long[:, h, :, active, w, c, p, 1 - active] = 1
    mask = np.ones((count, 2), bool)
    mask[:2, 0] = False
    mask[-3:, 1] = False
    controls = rep.points(long, d.LONG[0], None, 195)
    assert controls["pass"] and controls["values"]["many_mean_delta"]["mean"] == 100
    toy = rep.points(short, d.SINGLE[0], mask, 199)
    assert (
        toy["pass"]
        and toy["pass_before"]
        and toy["n"] == 9
        and toy["initial"]["n"] == 7
        and toy["nonoverlap"]["n"] == 6
    )
    for column, value in {
        "correct_interaction": 100,
        "wrong_interaction": 100,
        "work_predicted": 100,
        "direct_predicted": 0,
        "wrong_cell11": 100,
        "last_interaction": 100,
        "correct_direct_effect": 0,
    }.items():
        assert toy["values"][column]["fits"] == [value] * 3, column
    print("Checked direction, masks, all 16 prompts and paired tests.")


if __name__ == "__main__":
    test()
