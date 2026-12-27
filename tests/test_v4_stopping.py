import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from v4 import stopping_data as data, stopping as s, stopping_metrics as m, report_stopping as r


class Readout(unittest.TestCase):
    def test_numeric(self):
        for text, answer, a, b in (
            ("$90 - $2 = $88, so $88", 88, 1, 0),
            ("one\n#### $1,050.", 1050, 1, 1),
            ("x -2.5\n#### -2.50", -2.5, 1, 1),
            ("Result: #### 82", 82, 1, 0),
            ("#### +12\n times!", 12, 1, 0),
            ("#### 01,123,456", 1123456, 1, 1),
            ("#### 11.\n3", 11, 0, 0),
            ("#### 1,25", 125, 0, 0),
            ("", 0, 0, 0),
        ):
            vals = m.grade_gsm(text, str(answer))[1]
            self.assertEqual((vals["acc"], vals["strict"]), (100 * a, 100 * b))

    def test_strict_lengths_and_totals(self):
        obj = data.constraints(
            dict(
                instruction_id_list=[
                    "length_constraints:number_words",
                    "x",
                    "length_constraints:number_sentences",
                ],
                kwargs=[{"relation": "less than"}, {}, {"relation": "at least"}],
            )
        )
        self.assertEqual(obj, dict(upper=[0], lower=[2], ni=3))
        a = dict(obj, key=1, seen=False)
        b = dict(key=2, seen=True, upper=[], lower=[], ni=1)
        test = lambda i, v: (False, [True, True, False]) if i == 1 else (True, [True])
        out = [m.grade_ifeval("ok", x, test)[1] for x in (a, b)]
        vals = {k: np.array([z[k] for z in out], float) for k in out[0]}
        agg = r.summary([a, b], vals)
        self.assertEqual(agg["full"]["acc"], 50)
        self.assertEqual(agg["full"]["instruction_rate"], 75)
        self.assertEqual(agg["eligible"]["acc"], 0)
        self.assertEqual(agg["full"]["upper"]["instruction_pass"], 100.0)
        self.assertEqual(agg["full"]["lower"]["instruction_pass"], 0.0)

    def test_norm(self):
        self.assertEqual(data.norm("   ABC  \n deF"), "abc def")

    def test_diagonal(self):
        def row(h, m):
            return {
                "panels": {
                    p: {"eligible": dict(length=x, acc=y)}
                    for p, x, y in (("mn", 100, 80), ("mm", m, 80), ("hn", 150, 70), ("hh", 150, h))
                }
            }

        self.assertTrue(m.numerical([row(71, 105)])["valid"])
        self.assertFalse(m.numerical([row(72, 105)])["valid"])
        self.assertFalse(m.numerical([row(71, 106)])["valid"])
        self.assertTrue(m.numerical([row(72, 106), row(70, 104)])["valid"])


class Algebra(unittest.TestCase):
    def test_factorial(self):
        rng = np.random.default_rng(19)
        mm, mh, hm, hh = rng.normal(size=(4, 43))
        s0 = m.factorial(mm, mh, hm, hh)
        s1 = m.factorial(mm, hm, mh, hh)
        np.testing.assert_allclose(s0["stop"] + s0["word"], hh - mm)
        np.testing.assert_allclose(s0["stop"], s1["word"])
        np.testing.assert_allclose(s0["dominance"], mh - hm)
        np.testing.assert_allclose(s0["interaction"], s1["interaction"])

    def test_tiny_panel(self):
        # Writer M gives an incorrect last digit. H reaches the answer if and only if H stops it.
        rows = [dict(key=i, q="x", seen=i == 1, number="22") for i in range(3)]
        paths = np.tile([1, 4, 3, 5], (3, 1))
        panels = dict()
        for label, a, b in [("min", 1, 2), ("higher", 1, 3)]:
            cuts = dict(
                higher=np.full(3, b),
                min=np.full(3, a),
                natural=np.full(3, b if label == "higher" else a),
            )
            panels[label] = dict(gsm=(paths, cuts))
        decoder = lambda ids: "#### 22" if len(ids) == 3 else "#### 16"
        with patch.object(r, "decode_function", return_value=decoder), patch.object(
            data, "records", return_value=({"gsm": rows}, None)
        ):
            panel, contrasts = r.one("gsm", "o37", None, "full", panels)
        got = contrasts["higher_minus_min"]
        self.assertEqual(panel["panels"]["hv"]["full"]["acc"], 0)
        self.assertEqual(panel["panels"]["hh"]["full"]["acc"], 100)
        np.testing.assert_array_equal(got["acc_stop"][0], np.full(3, 50))
        np.testing.assert_array_equal(got["acc_higher_veto"][0], np.full(3, -100))
        np.testing.assert_array_equal(got["acc"][1], [True, False, True])
        ci = r.boot.bootstrap([got] * 3, True, 64)
        self.assertTrue(m.evidence(ci, True)["stop"])
        self.assertFalse(m.evidence(ci, False)["stop"])
        self.assertFalse(m.evidence(r.boot.bootstrap([got], True, 64), True)["longer"])

    def test_directions(self):
        self.assertEqual(s.paired("min"), ("min", "higher"))
        self.assertEqual(s.paired("higher"), ("higher", "min"))
        self.assertEqual(s.paired("help"), ("help",))
        x, y = r.agreement(
            (["a", "b"], [None, 0]), (["a", "c"], [None, 0]), [dict(seen=False)] * 2, "gsm"
        )
        self.assertEqual(x["same_output"], 1)
        self.assertEqual(x["equal_text"], 50)
        self.assertEqual(y["equal_output"][0][0], 0)


class Ledger(unittest.TestCase):
    def test_first_end(self):
        a = np.array([[1, 1, 5, 9], [2, 1, 5, 9], [0, 0, 1, 9]])
        np.testing.assert_array_equal(s.positions(a, [5, 2]), [2, 0, 4])

    def test_file(self):
        p = np.ones((3, 5), dtype=np.int32)
        stop = [2]
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "part.npz"
            c = np.array([5, 4, 0], np.int32)
            s.write(
                path, "sig", dict(job=os.getpid()), time.monotonic(), path=p, cuts=c, match=np.ones(3)
            )
            a, y, z, x = s.load(path, "sig", 3, 5, stop, True)
            np.testing.assert_array_equal(c, y)
            np.testing.assert_array_equal(p, z)
            for args in (
                ("sig", 3, 4, stop, True),
                ("old", 3, 5, stop, True),
                ("sig", 3, 5, [1], True),
                ("sig", 3, 5, stop, False),
            ):
                with self.assertRaises(AssertionError):
                    s.load(path, *args)


if __name__ == "__main__":
    unittest.main()
