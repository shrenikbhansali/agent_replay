"""Keep the first-line pilot independent of the original transfer criteria."""

import unittest
from v4 import signed_line as v, signed_substitution as sub


class TestLine(unittest.TestCase):
    def test_stop(self):
        x = "3 + 2"
        self.assertEqual(
            v.extract(dict(raw=x + "\n\nProblem", ended=False))[1].final, 5
        )
        self.assertFalse(v.v.g.legal(v.extract(dict(raw=x, ended=False))[1]))
        self.assertFalse(
            v.v.g.legal(v.extract(dict(raw="Explanation\n" + x, ended=True))[1])
        )
        self.assertFalse(
            v.v.g.legal(v.extract(dict(raw=x + " and so on", ended=True))[1])
        )
        self.assertEqual(v.extract(dict(raw=x, ended=True))[1].final, 5)

    def test_distinct(self):
        data = v.load_json(v.CARD)
        self.assertFalse(v.load_json(v.v.OUT / "bank.json")["minimum_met"])
        self.assertEqual(sum(x["first_line"] for x in data["counts"].values()), 526)
        self.assertEqual(sum(x["new"] for x in data["counts"].values()), 500)
        self.assertEqual(v.hx(v.load_json(v.v.OUT / "bank.json")), data["prior"])

    def test_adviser(self):
        a, b = v.d.display("uid")
        ix = a ^ b
        row = (
            "asdiv",
            "uid",
            "",
            7,
            ("3 + 4", v.v.g.expr.parse("3 + 4")),
            ("3 * 4", v.v.g.expr.parse("3 * 4")),
        )
        count = sub.measure([row], {"o37": {"uid": 1 - ix}, "o332": {"uid": ix}})
        self.assertEqual(
            (count["direct7"], count["direct32"], count["gains"]), (0, 1, 1)
        )


if __name__ == "__main__":
    unittest.main()
