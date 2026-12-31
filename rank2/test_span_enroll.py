import json
import unittest
from rank2 import span_enroll as e


class Enroll(unittest.TestCase):
    def test_masks(self):
        def row(i, art, q, context):
            return e.s.Row(str(i), str(art), art, 1, q, context+" with cat", ("cat",)*10, (True,)*10)
        rows = [row(0, 0, "ABC!", "hello"), row(1, 1, "abc", "hello again"),
                row(2, 2, "Prior", "No"), row(3, 3, "x", "other"),
                row(4, 4, "cat", "xyz"), row(5, 5, "animal", "xyz"),
                row(6, 6, "who", "DOG"), row(7, 6, "what", "DOG"),
                row(8, 2, "where", "light")]
        ids, z = e.split(rows, {"history": ["prior"]}, ["other with cat"])
        self.assertEqual(ids["indices"], list(range(4, 9)))
        self.assertEqual(z["all"]["groups"], 3)
        self.assertEqual(z["history"]["groups"], 1)
        self.assertEqual(z["cross_article"], 2)
        self.assertEqual(z["exact"], 1)
        self.assertEqual(z["passage"], 1)
        self.assertEqual(ids["groups"][0], ids["groups"][1])
        self.assertTrue(z["exploratory_only"])
        v, stat = e.banks(rows, ids)
        self.assertEqual(stat["passages"], 3)
        self.assertEqual(stat["slots"], 50)
        for k, raw in v.items():
            cells = [json.loads(x) for x in raw.splitlines()]
            self.assertEqual(len(cells), 5)
            self.assertTrue(all(len(u[1]) == 10 for u in cells))
            self.assertEqual(cells[0][0].split("Question: ")[0], cells[1][0].split("Question: ")[0])


if __name__ == "__main__":
    unittest.main()
