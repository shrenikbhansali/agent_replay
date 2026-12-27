import tempfile
from pathlib import Path
import unittest

from demo.credit import build


class CreditDemo(unittest.TestCase):
    def run_csv(self, rows):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "secret.csv"
            path.write_text(",".join(build.HEADERS) + "\n" + rows + "\n")
            return build.user_data(path)["panels"][0]

    def test_example(self):
        account = build.user_data(build.HERE / "example.csv")
        row = account["panels"][0]
        self.assertEqual((row["questions"], row["observations"], row["seeds"]), (5, 12, 2))
        self.assertEqual(sum(row["actual"]), 10)
        self.assertEqual(row["actual"][54], 2)
        self.assertEqual(row["actual"][45], 1)
        for rec in row["logs"].values():
            self.assertLessEqual(rec["net"][0], 1)
            self.assertGreaterEqual(rec["net"][1], 1)
            self.assertLessEqual(rec["ends"][0][54], 2)
            self.assertGreaterEqual(rec["ends"][1][54], 2)
            for counts in rec["ends"]:
                self.assertEqual(sum(counts), 10)

    def test_columns_and_strata(self):
        for x in (0, 1):
            y = 1 - x
            first = f"<private id>,private fit,{x},{y},1,{x},{y},1,{y},{x}"
            row = self.run_csv(first)
            self.assertEqual(row["actual"][54], 1)
            self.assertNotIn("private", build.render(dict(sha=None, panels=[row])))
            for rec in row["logs"].values():
                self.assertEqual(rec["net"], [1, 1])
                self.assertEqual(rec["ends"], [row["actual"]] * 2)
            reverse = self.run_csv(f"id,rep,{x},{y},1,{y},{x},1,{x},{y}")
            self.assertEqual(reverse["actual"][45], 1)
            self.assertEqual(reverse["logs"]["margins"]["net"], [-1, -1])

    def test_validation(self):
        a = "a,1,1,0,1,0,0,1,1,1"
        for rows in (
            a + "\n" + a,
            a + "\nb,2,1,0,1,0,0,1,1,1",
            a + "\na,2,0,1,1,0,0,1,1,1",
            "a,1,1,1,1,0,0,1,1,1",
            "a,1,1,0,1,0,0,1,1,2",
            a + ",trailing",
            a[:-2],
        ):
            with self.assertRaises(ValueError):
                self.run_csv(rows)

    def test_offline_publication(self):
        account = build.publication()
        self.assertEqual(len(account["panels"]), 10)
        panel = account["panels"][0]
        self.assertEqual(panel["actual"][54], 169)
        self.assertEqual([e[54] for e in panel["logs"]["joint_solo"]["ends"]], [0, 228])
        self.assertEqual(build.render(account), (build.HERE / "index.html").read_text())
