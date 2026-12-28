import unittest
import visible


class TestOrder(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(id="a", reference=[-9, -15], hidden=[-20, -7]),
            dict(id="b", reference=[-10, -17], hidden=[-23, -20]),
            dict(id="c", reference=[-2, -2], hidden=[-10, -12]),
        ]
        self.keys = [
            dict(id="a", reversal=True, rejection=True),
            dict(id="b", reversal=False, rejection=True),
            dict(id="c", reversal=False, rejection=False),
        ]

    def test_rank(self):
        ordered = visible.rank(self.rows)
        self.assertEqual(ordered, visible.rank(reversed(self.rows)))
        self.assertEqual([r.score for r in ordered], [19, 10, -2])
        self.assertEqual(
            [r.id for r in visible.rank(self.rows, "demotes")], ["b", "a", "c"]
        )
        result = visible.evaluate(ordered, visible.gold(self.keys), 2)
        self.assertEqual(result["reversal"]["precision"], 0.5)
        self.assertEqual(result["rejection"]["precision"], 1.0)
        self.assertEqual(result["reversal"]["recall"], 1.0)

    def test_reject(self):
        with self.assertRaises(ValueError):
            visible.rank(self.keys)
        with self.assertRaises(ValueError):
            visible.rank(self.rows, "minimum")
        with self.assertRaises(ValueError):
            visible.gold([dict(self.keys[0], rejection=False)])
        with self.assertRaises(ValueError):
            visible.rank([dict(self.rows[1], reversal=True)])
        with self.assertRaises(ValueError):
            visible.rank([dict(self.rows[0], hidden=[float("nan"), -1])])

    def test_three_policies(self):
        inp = [dict(x, visible=[-2, -11]) for x in self.rows]
        rows = visible.rank(inp, "minimum")
        self.assertEqual([t.score for t in rows], [3.0, 2.0, -2.0])
        inp[1]["reference"] = [-2, -2]
        self.assertEqual(visible.rank(inp, "difference")[0].score, 22.0)


if __name__ == "__main__":
    unittest.main()
