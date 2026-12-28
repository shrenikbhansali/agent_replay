import unittest
from collections import Counter
import numpy as np
from v4 import split_reversal as sr


class TestRelease(unittest.TestCase):
    def test_common_support(self):
        v = ("a", "b", 7, 4)
        test = {"oct24": {n: v for n in range(7)}, "current": {n: v for n in range(3, 10)}}
        test["oct24"][3] = ("u", "u", 2, 1)
        test["current"][4] = ("a", "z", 2, 2)
        test["current"][5] = ("b", "a", 7, 4)
        train = {"oct24": Counter([1, 7]), "current": Counter([2, 9])}
        groups, _, check = sr.design(test, train, dict(enumerate(range(10))))
        self.assertEqual(check["common_strict"], 2)
        self.assertEqual(check["kind"], {"same": 1, "opposite": 1})
        self.assertEqual(groups["current"]["cross"], {7})
        self.assertEqual(groups["oct24"]["clean"], {0, 4, 5, 6})
        self.assertEqual(check["files"]["oct24"]["own_overlap"], 1)
        self.assertEqual(check["files"]["current"]["rows"], 7)
        with self.assertRaisesRegex(AssertionError, "absence filters"):
            sr.design(test, train, dict(enumerate([7, *range(1, 10)])))

    def test_dependence(self):
        x = np.repeat(np.array([[100, 100, 0], [0, 100, 0]])[:, None, :], 4, axis=1)
        z = sr.summarize(x, 7)["estimates"]
        self.assertEqual(z["public"]["win"]["point"], 50)
        self.assertEqual(z["released"]["win"]["point"], 50)
        self.assertEqual(z["public_minus_released"]["win"]["ci95"], [0, 0])
        x[:, 1] = 0
        z = sr.summarize(x, 8)["estimates"]
        self.assertAlmostEqual(z["public_minus_released"]["win"]["point"], 50 / 3)
        self.assertAlmostEqual(z["public_minus_released"]["raw"]["point"], 100 / 3)


if __name__ == "__main__":
    unittest.main()
