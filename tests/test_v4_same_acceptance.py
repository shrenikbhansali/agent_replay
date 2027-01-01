from itertools import product
import unittest
from v4 import same_acceptance as m


class TestMatched(unittest.TestCase):
    def test_coupling(self):
        for left, right in product(product((0, 1), repeat=2), repeat=2):
            draws = [m.couple(left, right, i) for i in (0, 1)]
            kept = [v for v in draws if v is not None]
            self.assertEqual(len(kept), sum(left) if sum(left) == sum(right) else 0)
            if kept:
                for k, mask in enumerate((left, right)):
                    self.assertEqual(
                        [v[k] for v in kept], [i for i, n in enumerate(mask) if n]
                    )
                if left == right:
                    self.assertTrue(all(x == y for x, y in kept))

    def test_tag_counts(self):
        ref = m.load_json(m.FREEZE)
        for r in m.d.READERS:
            book = ref[r]["book"]
            self.assertEqual(set(map(int, book)), set(m.SEEDS))
            for block in book.values():
                for key in ("displays", "targets", "steps"):
                    self.assertEqual(len({v[key] for v in block.values()}), 1)
                pos, neg, neutral = [block[k]["counts"] for k in m.ARMS]
                self.assertEqual(pos["helpful"] - neg["helpful"], pos["different"])
                self.assertEqual(2 * neutral["helpful"], pos["used"])


if __name__ == "__main__":
    unittest.main()
