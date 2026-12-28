"""Perfect calculator, inflexible position, and instruction control tests."""

from itertools import product
from math import log
import numpy as np
from . import once_report as rep, once_check as ck, once as d


def run():
    e = dict(
        q="With 14 pens and 7 more, how many pens?",
        a=14,
        b=7,
        yes="+",
        no="-",
        right=21,
        wrong=7,
    )
    assert d.select("demo", 0, e["q"], "21", "14+7")[0] == "keep"
    assert d.select("demo", 1, e["q"], "7", "14-7")[0] == "no_valid"
    assert d.select("demo", 2, "What are 12 and 3?", "15", "3+12")[0] == "keep"
    paths = [[1, 0], [2, 0]]
    full = {}
    for a, mode, z in product(d.ARMS, d.MODES, (0, 1)):
        chosen = int(a == "forkL" and mode != "direct")
        u = chosen == z
        p = 0.94 if u else 0.03
        m = 0.03 if u else 0.94
        lp = [[log(p), 0.0], [log(m), 0.0]]
        row = dict(raw="21" if u else "7", ended=True)
        x = ck.point(row, e, paths, lp)
        full.setdefault(a, []).append(x)
    x = {
        k: {
            "demo": np.tile(
                np.asarray(v, float).reshape(1, 1, len(d.MODES), 2, -1),
                (3, 12, 1, 1, 1),
            )
        }
        for k, v in full.items()
    }
    a = rep.values(x, "demo")
    for key in ("F_correct", "F_wrong", "F_aligned", "delta_correct", "diff_correct"):
        assert np.allclose(a["work"][key], 1.0)
        if key != "diff_correct":
            assert np.allclose(a["direct"][key], 0.0)
    for key in ("F_one_token", "F_bad_one_token", "F_mass"):
        assert np.allclose(a["work"][key], 0.91)
    assert np.allclose(a["work"]["F_lower"], 0.88)
    keys = {
        "demo_" + k: np.full(12, k != "words") for k in ("initial", "unique", "words")
    }
    assert all(rep.panels(x, "demo", keys, 121)["criteria"].values())
    b = ck.point(
        dict(raw="21\n7", ended=True),
        e,
        [[1, 2, 0], [1, 3, 0]],
        [[log(0.8), log(0.1), 0], [log(0.8), log(0.88), 0]],
    )
    assert b[3] and b[-1] == 1 and b[-3] == 0
    print(
        "verified a fixed selector, conditional answer change, shared first token and malformed output"
    )


if __name__ == "__main__":
    run()
