"""Synthetic checks only. Run with PYTHONPATH=src python3 tests/smoke_v4_recognition.py."""

from collections import Counter
from fractions import Fraction
import unittest

from v4.recognition_schedule import Accepted, Bank, Display, controlled, ordinary


def singles(category, n, first):
    def row(i, selected):
        return Accepted(
            f"{category}-{i}",
            category,
            ("gr8", "phi14") if selected == 0 else ("phi14", "gr8"),
            (selected == 0, selected == 1),
            selected,
        )

    return [row(i, int(i >= first)) for i in range(n)]


class TestRecognition(unittest.TestCase):
    def setUp(self):
        self.dev = Bank("dev", "math", 1)
        self.rows = singles("alg", 13, 9) + singles("num", 7, 0)
        self.rows += [Accepted("tie", "alg", ("gr8", "phi14"), (True, True), 1)]
        self.rates = {("alg", "gr8"): Fraction(9, 10)}

    def test_no_reselection(self):
        with self.assertRaises(ValueError):
            Accepted("bad", "alg", ("gr8", "phi14"), (True, False), 1)
        with self.assertRaises(ValueError):
            controlled(self.dev, self.rows * 2)
        with self.assertRaises(ValueError):
            controlled(Bank("confirm", "math", 1), self.rows)

    def test_controlled(self):
        arms, complete = controlled(self.dev, self.rows)
        self.assertEqual((arms, complete), controlled(self.dev, reversed(self.rows)))
        self.assertEqual(len(complete), 16)
        self.assertNotIn("tie", complete)
        cells = Counter()
        for row in self.rows:
            d = {arm: rows[row.problem] for arm, rows in arms.items()}
            if row.problem not in complete:
                self.assertEqual(set(d.values()), {Display(0)})
                continue
            selected = row.selected
            cells[row.category, d["N"].slot(selected), d["N"].number(selected)] += 1
            for arm, slot in [("F", 0), ("Lst", 1)]:
                self.assertEqual(d[arm].slot(selected), slot)
                self.assertEqual(d[arm].number_first, d["N"].number_first)
            for arm, number in [("I1", 1), ("I2", 2)]:
                self.assertEqual(d[arm].number(selected), number)
                self.assertEqual(d[arm].first, d["N"].first)
        self.assertEqual(
            cells,
            {
                (c, i, j): n
                for c, n in [("alg", 3), ("num", 1)]
                for i in (0, 1)
                for j in (1, 2)
            },
        )
        for arm in ("F", "Lst", "I1", "I2"):
            self.assertEqual(sum(arms[arm][i] != arms["N"][i] for i in complete), 8)

    def test_bridge(self):
        for phase, b in [("dev", 3), ("dev", 4), ("confirm", 1)]:
            bank = Bank(phase, "math", b)
            arms, missing = ordinary(bank, self.rows)
            self.assertFalse(missing)
            self.assertEqual((arms, missing), ordinary(bank, reversed(self.rows)))
            self.assertEqual(set(arms["L"].values()), {Display(0)})
            for view in arms.values():
                self.assertEqual(view["tie"], Display(0))
                self.assertTrue(all(d.number_first == 1 for d in view.values()))
            for category, n, count in [("alg", 13, 9), ("num", 7, 0)]:
                rows = [
                    r for r in self.rows if r.category == category and not all(r.passes)
                ]
                winners = {
                    a: {r.problem for r in rows if d[r.problem].first == r.selected}
                    for a, d in arms.items()
                }
                self.assertEqual(len(winners["J1"]), count)
                self.assertEqual(
                    len(winners["S"]),
                    sum(bank.draw(r.problem, "redraw-count") % 2 for r in rows),
                )
                self.assertLessEqual(abs(2 * len(winners["J0"]) - n), 1)
                for a in ("S", "J0", "J1"):
                    for other in ("S", "J0", "J1"):
                        self.assertTrue(
                            winners[a] <= winners[other] or winners[other] <= winners[a]
                        )

    def test_passing_proposer_partitions(self):
        pair = ("gr8", "phi14")
        rows = [
            Accepted(str(i), "alg", pair, (i < 3, i >= 3), int(i >= 3))
            for i in range(6)
        ]
        self.assertFalse(controlled(self.dev, rows)[1])
        self.assertEqual(
            set(ordinary(Bank("dev", "code", 3), rows)[0]["J1"].values()), {Display(0)}
        )

    def test_public_and_dose(self):
        confirm = Bank("confirm", "math", 1)
        native, _ = ordinary(confirm, self.rows)
        public, missing = ordinary(confirm, self.rows, rates=self.rates)
        dose, unsupported = ordinary(self.dev, self.rows, dose=True, rates=self.rates)
        self.assertEqual(missing, unsupported)
        self.assertEqual(len(missing), 7)
        self.assertEqual({a: public[a] for a in native}, native)
        for arms, measured, balanced in [
            (public, "PublicRate", "J0"),
            (dose, "Dmeas", "D50"),
        ]:
            for i in missing:
                self.assertEqual(arms[measured][i], arms[balanced][i])
            self.assertEqual(arms[measured]["tie"], Display(0))
            first = {
                a: {
                    r.problem
                    for r in self.rows[:13]
                    if d[r.problem].first == r.selected
                }
                for a, d in arms.items()
            }
            self.assertIn(len(first[measured]), (11, 12))
            self.assertLess(first[balanced], first[measured])
            if "D75" in arms:
                self.assertIn(len(first["D75"]), (9, 10))
                self.assertLess(first[balanced], first["D75"])
                self.assertLess(first["D75"], first[measured])
        with self.assertRaises(ValueError):
            ordinary(Bank("confirm", "code", 1), self.rows, rates=self.rates)
        with self.assertRaises(ValueError):
            ordinary(confirm, self.rows, rates={("missing", "x"): Fraction(1)})
        with self.assertRaises(ValueError):
            ordinary(confirm, self.rows, rates={("alg", "gr8"): Fraction(-1)})
        self.assertNotEqual(self.dev.draw("x", "rank"), confirm.draw("x", "rank"))


if __name__ == "__main__":
    unittest.main()
