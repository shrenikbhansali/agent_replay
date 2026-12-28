"""Regression tests on the aligned numerical design with perfect and partial writers."""

from fractions import Fraction
import numpy as np
from . import group_data as d, group_check as c, group_report as report


def grade(trace):
    return dict(ended=True, raw="\n".join(map(str, trace)), n_out=7)


def mirror():
    cases = list(d.synthetic())
    assert len(cases) == 512 * 6 * 2
    assert len(d.draw()[0]) == 1024
    formulas = []
    for q in ("svamp", "asdiv", "gsm"):
        _, proof = d.formulas(q)
        formulas.append(proof["keep"])
    assert formulas == [93, 201, 125]
    for tag in d.PANELS:
        for item in (8, 103):
            pair = [r for r in cases if r[:2] == (tag, item)]
            assert pair[0][2] == 0 and pair[1][2] == 1
            if tag.startswith("assoc"):
                assert pair[0][4] == pair[1][5] and pair[1][4] == pair[0][5]
            else:
                assert pair[0][4:6] == pair[1][4:6] and pair[0][4][-1] != pair[0][5][-1]
                assert pair[0][6] == 1 - pair[1][6]
    for s in ("4+9*3", "3*9+4", "4+(9*3)", "(4+9)*3"):
        _, traces, pos = d.parse(s)
        assert traces[pos][-1] in (31, 39)
        assert traces[1 - pos][-1] == 70 - traces[pos][-1]
    for s in ("8+2+4", "2*(8*4)"):
        _, v, _ = d.parse(s)
        assert v[0][-1] == v[1][-1] and v[0][0] != v[1][0]
    for s in ("1/8-3", "8 - -3 - 2"):
        _, v, _ = d.parse(s)
        assert all(isinstance(z, Fraction) for t in v for z in t)


def policies():
    for tag in ("implicit", "parent_sum", "assoc_add", "assoc_mul"):
        cases = [r for r in d.synthetic() if r[0] == tag and r[1] < 8]
        table = {}
        labels = np.array([z[6] for z in cases[::2]])
        for name in ("forkF", "forkL", "nextF", "nextL"):
            rows = []
            for key, i, j, text, right, wrong, pos in cases:
                if name.startswith("next"):
                    provided = right
                else:
                    provided = right if int(name == "forkL") == pos else wrong
                rows.append(
                    [c.grade(grade(t), right, wrong) for t in (provided, [right[-1]])]
                )
            table[name] = np.asarray(rows, float).reshape(1, 8, 2, 2, -1)
        summary = report.compute(tag, table, labels, 17)
        u = summary["contrasts"]["values"]
        if tag.startswith("assoc"):
            assert u["F_work_subtotal"]["mean"] == 100
        else:
            assert all(summary["tests"].values())
            assert all(
                u[k]["mean"] == 100
                for k in (
                    "F_work_correct",
                    "F_work_specific",
                    "F_work_aligned",
                    "F_also_direct_aligned",
                    "F_work_aligned_trace",
                    "work_over_next",
                )
            )
            assert u["F_work_mirror"]["mean"] == 0
    z = report.balanced(
        {"x": np.array([[1.0, 1.0, 1.0, -1.0]])}, np.array([0, 0, 0, 1]), 4
    )["values"]["x"]
    assert z["mean"] == 100 and z["unbalanced"] == 50 and z["joint"] == [100.0, 100.0]


if __name__ == "__main__":
    mirror()
    policies()
    print(
        "Disjoint training, tree rotations, exact output grades, matched and stratified comparisons verified"
    )
