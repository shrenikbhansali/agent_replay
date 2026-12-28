import unittest
import numpy as np
import json
from v4 import rubric_design as d, rubric_stats as st
from tiebench import assert_privacy_clean


def sample():
    rows = {}
    for k in range(7):
        top = (0, 0) if k == 1 else (0, 1)
        m = (4, 3, 2, 1)
        o = (4, 3, 1, 2) if k == 1 else (3, 4, 1, 2)
        names = ("a", "a", "b", "c")
        if k in (0, 1):
            x = d.List((m, o), names, None, top, ())
        elif k == 2:
            x = d.List((m, o), names, ((1, 0), (1, 0)), top, (2, 3))
        else:
            x = d.List(
                (m, o),
                names,
                ((0, 1 if k in (4, 6) else 3), (1, 0 if k in (5, 6) else 3)),
                top,
                (),
            )
        for j in range(3):
            rows[str(3 * k + j)] = x
    labels, grade, author, role = d.design(rows, sorted(rows, key=int))
    n = len(rows)
    target = np.ones((n, 4), int)
    q = np.arange(n)
    q[10] = q[0]
    group = dict(
        query_group=q,
        origin=np.arange(n) % 3,
        chars=target * 12,
        generator=author,
        grade=grade,
        role=role,
        exclude=np.zeros((n, 3), bool),
    )
    group["exclude"][2, 0] = True
    group["exclude"][1, 1] = True
    scores = {m: np.zeros((n, 4, 2), float) for m in ["mean", "overall", "base"]}
    for k, m in enumerate(d.SOURCES):
        scores[m][:, :, 0] = grade[:, k]
    return group, scores, target


class Grades(unittest.TestCase):
    def test_eligibility(self):
        q = [("a", 1, 2, "a"), ("b", 2, 1, "b"), ("c", 4, 1, "c"), ("d", 2, 4, "d")]
        z = d.eligible(q, None)
        self.assertEqual(z.tag, "absent")
        self.assertEqual(z.panels()["absent"], (3, 2))
        self.assertIsNone(d.eligible(q, {"mean": ("a", "c")}))
        z = d.eligible(q, dict(mean=("d", "c"), overall=("c", "d")))
        self.assertEqual(z.panels(), dict(both=(3, 2), unused=(0, 1)))
        self.assertIsNone(d.eligible(q[:-1] + q[1:2], None))
        self.assertIsNone(d.eligible(q[:-1] + [("d", None, 3, "d")], None))
        q[-1] = ("d", 4, 4, "d")
        self.assertIsNone(d.eligible(q, None))
        self.assertEqual(
            d.eligible(q, dict(mean=("d", "c"), overall=("c", "d"))).panels(),
            dict(unused=(0, 1)),
        )

    def test_near(self):
        self.assertEqual(d.group(" FI\u00a0Hello  "), d.group("ﬁ helLO"))
        short = dict(a="one three", b="FOUR", c="?", d="11")
        self.assertEqual(d.aliases(short, ["Three one", "four", "!", "12"]), {"a", "b"})
        x = "a b c d e f g h i"
        self.assertEqual(d.aliases({1: x, 2: "a b c d e f g"}, [x[:-2]]), {1})
        self.assertFalse(d.aliases({1: x}, ["a b c d e f g"]))

    def test_fit(self):
        x = np.array([[1.0, 2.0, 0.0], [4.0, 1.0, 0.0], [-4.0, -1.0, 0.0]])
        w = np.array([True, False, False])
        z = st.ridge(x, w)
        self.assertAlmostEqual(z[1], -z[2])
        self.assertGreater(z[1], 0)
        self.assertEqual(st.ridge(x * 0, w)[2], 0.0)

    def test_panel(self):
        b, s, l = sample()
        result = st.analyze(b, s, l)
        self.assertEqual(result["metadata_training"], 11)
        assert_privacy_clean(result)
        json.dumps(result, allow_nan=False)
        v = result["panels"]
        self.assertEqual(v["absent_primary"]["n"], 2)
        self.assertEqual(v["absent_strict"]["n"], 1)
        self.assertEqual(
            v["unused"]["pair"]["views"]["complete"]["contrast"]["mean"], 1.0
        )
        for k in ("common", "absent", "both", "neither", "mean_only", "overall_only"):
            y = v[k]["list"]["comparison"]
            self.assertEqual(y["both_winners"]["mean"], 1)
            self.assertEqual(y["disagree"]["mean"], int(k != "common"))
        for k in s:
            s[k][:] = 0
        other = st.analyze(b, s, l)["panels"]["absent"]
        self.assertEqual(other["list"]["comparison"]["both_winners"]["mean"], 1 / 16)
        self.assertEqual(other["pair"]["views"]["complete"]["contrast"]["mean"], 0.5)

    def test_reversed(self):
        b, s, l = sample()
        s["mean"], s["overall"] = s["overall"], s["mean"]
        v = st.analyze(b, s, l)
        a = v["panels"]["absent"]["pair"]
        self.assertFalse(a["direction"])
        self.assertFalse(a["superior"])
        self.assertEqual(a["views"]["complete"]["contrast"]["mean"], 0.0)
        self.assertEqual(a["views"]["complete"]["opposed"]["mean"], 1.0)
        self.assertEqual(a["views"]["complete"]["both"]["mean"], 0.0)

    def test_screen(self):
        b, _, _ = sample()
        b["role"][0, 0] = [1, 0]
        with self.assertRaises(AssertionError):
            d.screen(b["role"], b["grade"])
