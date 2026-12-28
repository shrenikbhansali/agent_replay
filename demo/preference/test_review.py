from pathlib import Path
import tempfile
import unittest
import review as r


class TestReview(unittest.TestCase):
    def test_answer_reversal(self):
        rows, gold = r.demo()
        for kind in ("difference", "reference", "raw"):
            order = r.rank(reversed(rows), kind)
            y = r.labels(gold)
            rev = [
                dict(
                    k,
                    first=k["first"][::-1],
                    second=k["second"][::-1],
                    reference=k["reference"][::-1],
                )
                for k in rows
            ]
            transformed = r.rank(rev, kind)
            y2 = {
                k: tuple(None if t is None else 1 - t for t in x) for k, x in y.items()
            }
            self.assertEqual(
                r.evaluate(order, y, [1, 2, 5]), r.evaluate(transformed, y2, [1, 2, 5])
            )
            self.assertEqual([v.id for v in order], [v.id for v in transformed])
            self.assertEqual(r.evaluate(order, y, [2])["budgets"]["2"]["expected"], 2)

    def test_fractional(self):
        rows = [r.Review(str(j), 1.0, 0) for j in range(6)]
        z = {str(k): (0, int(k >= 3)) for k in range(6)}
        q = r.evaluate(rows, z, [1, 3, 6])
        self.assertEqual(q["budgets"]["3"]["expected"], 1.5)
        self.assertEqual(q["auc"], 0.5)
        self.assertEqual(q["average_precision"], 0.5)
        self.assertEqual(q["direction_accuracy"], 1)

    def test_magnitude_sign(self):
        rows = [dict(id="k", first=[-1, -7], second=[-5, -6], reference=[-3, -6])]
        self.assertEqual(r.rank(rows, "difference")[0].score, 5)
        self.assertEqual(r.rank(rows, "raw")[0].score, -1)
        self.assertEqual(r.rank(rows, "reference")[0].score, 2)

    def test_validate(self):
        v = r.demo()[0][0]
        for xs in [
            [],
            [v, v],
            [dict(v, unexpected=10)],
            [dict(v, id="a b")],
            [dict(v, second=[0, 0.1])],
            [dict(v, reference=[0, False])],
            [dict(v, first=[float("nan"), -1])],
        ]:
            with self.assertRaises(ValueError):
                r.rank(xs)
        with self.assertRaises(ValueError):
            r.labels([dict(id="x", first=0, second=True)])
        with self.assertRaises(ValueError):
            r.evaluate(r.rank([v]), {"x": (0, 1)}, [1])

    def test_write(self):
        v = r.rank(r.demo()[0])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "q.jsonl"
            r.write_queue(p, v[:2])
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)
            self.assertEqual(len(list(r.stream(p))), 2)
            with self.assertRaises(FileExistsError):
                r.write_queue(p, v)


if __name__ == "__main__":
    unittest.main()
