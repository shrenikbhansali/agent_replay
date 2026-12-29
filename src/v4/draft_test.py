"""A known order interaction is erased by two kinds of correct continuation."""

from . import draft_check as audit, draft_report as report
import numpy as np


def check():
    audit.smoke()
    n = 10
    a = np.zeros((3, 3, n, 2, 4, len(audit.NAMES)), np.int32)
    b = np.ones((n, 5), bool)
    b[-2:, 3] = False
    b[::2, 0] = False
    b[:, 1] = ~b[:, 0]
    for j in range(n):
        for k in range(3):
            for i in range(2):

                def setval(name, mode, flag):
                    a[:, k, j, i, mode, audit.NAMES.index(name)] = int(flag)

                first = b[j, 0] != bool(i)
                draft = first if k == 0 else not first
                for key, v in [
                    ("block", True),
                    ("draft", draft),
                    ("draft_error", not draft),
                    ("yes", True),
                    ("bad", False),
                ]:
                    setval(key, 0, v)
                for mode in (1, 2, 3):
                    setval("yes", mode, mode != 2)
                    setval("bad", mode, mode == 2)
    z = report.panel(a, b, 11, np.zeros((n, 3, 3)))
    for k, v in dict(
        C_draft=100,
        C_draft_error=100,
        C_yes=0,
        C_bad=0,
        draft_aligned=100,
        box_aligned=0,
        drop_yes=100,
        drop_bad=100,
        swap=100,
        supply=100,
        supply_error=100,
        fix_specific=50,
        only_invalid=0,
        only_valid=100,
        mean_draft=50,
    ).items():
        assert z["hidden"]["values"][k]["fits"] == [v] * 3, k
    assert z["tests"] == dict(
        draft=True,
        box=False,
        smaller=True,
        forced=True,
        within_five=True,
        **{"continue": True},
    )
    print(
        "Checked two headers, incomplete answers, reversed displays, absolute grades, all effects, and forced transitions."
    )


if __name__ == "__main__":
    check()
