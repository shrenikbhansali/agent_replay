import unittest
from v4 import signed_tables as t, signed_table_report as r


class TestTables(unittest.TestCase):
    def row(self, tab, question, gold):
        return t.case(
            "id", dict(table=tab, question=question, table_title="", answer=str(gold))
        )

    def test_frequency(self):
        tab = "Score | Frequency\n1 | 4\n2 | 3\n3 | 2"
        for op, expected in [
            ("fewer than", (4, 7, 4, 9)),
            ("less than", (4, 7, 4, 9)),
            ("more than", (2, 5, 2, 7)),
            ("at least", (5, 2, 7, 2)),
        ]:
            row = self.row(tab, f"How many scored {op} 2?", expected[0])
            self.assertEqual(tuple(row[u] for u in ("y", "z", "y2", "z2")), expected)
        self.assertEqual(self.row(tab, "How many scored at least 2?", 22), "reference")
        self.assertEqual(
            self.row(tab, "How many scored at least 1 but fewer than 3?", 7),
            "threshold",
        )

    def test_stem(self):
        tab = "Stem | Leaf\n2 | 1, 2, 2, 5\n3 | 1, 5"
        row = self.row(tab, "How many scored at least 22?", 5)
        self.assertEqual((row["y"], row["z"], row["y2"], row["z2"]), (5, 3, 7, 3))
        self.assertEqual(t.decode(*t.parse(row["alt"].split("\nHow")[0])).count(22), 4)
        row = self.row(tab, "How many scored fewer than 23?", 3)
        self.assertEqual((row["y"], row["z"], row["y2"], row["z2"]), (3, 3, 3, 5))

    def test_pair(self):
        row = self.row(
            "Score | Frequency\n1 | 4\n2 | 3\n3 | 2", "How many scored fewer than 2?", 4
        )
        prompts = dict(t.prompts([row]))
        self.assertIn("should not count", prompts["id-good"])
        self.assertIn("should count", prompts["id-bad"])
        outputs = {k: dict(raw="4", ended=True) for k in prompts}
        outputs["id-bad"]["raw"] = "7"
        outputs["id-bad2"]["raw"] = "9"
        outputs["id-rule"]["raw"] = "4\n4"
        score = r.score(outputs, row)
        self.assertEqual(
            (score["paired"], score["primary"], score["accuracy_gap"]), (1, 1, -1)
        )
        self.assertFalse(score["rule_valid"])
        outputs["id-bad2"]["ended"] = False
        self.assertEqual(r.score(outputs, row)["paired"], 0)


if __name__ == "__main__":
    unittest.main()
