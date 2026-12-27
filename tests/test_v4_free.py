import unittest
from unittest.mock import patch
import numpy as np

from v4 import uf_free as f
from v4 import report_free as rep
from v4 import free_weights as w
from v4 import uf_lexical as l


class NewOutputs(unittest.TestCase):
    def test_stop(self):
        self.assertEqual(f.trim([3, 7, 6, 6], [6], 6, 4), [3, 7, 6])
        self.assertEqual(f.trim([6, 9, 9, 9], [6, 4], 9, 4), [6])
        self.assertEqual(f.trim([5, 5, 6, 8], [4, 8], 9, 4), [5, 5, 6, 8])
        self.assertEqual(f.trim([5, 5, 6, 7], [4, 8], 9, 4), [5, 5, 6, 7])
        with self.assertRaises(AssertionError):
            f.trim([6, 9, 7], [6], 9, 4)
        with self.assertRaises(AssertionError):
            f.trim([6, 9, 7], [5], 9, 4)

    def test_mask(self):
        a, m = f.pack([[3], [2, 1]], 5)
        self.assertEqual(a.tolist(), [[5, 3], [2, 1]])
        self.assertEqual(m.tolist(), [[0, 1], [1, 1]])

    def test_signed(self):
        inputs = [[1, 2], [2], [2, 3], [1]]
        idf, expected, _ = l.fit(inputs, 4)
        grid = w.signed(inputs, idf, np.array([[1, 1], [1, -1]]))
        np.testing.assert_allclose(grid[0], expected)
        np.testing.assert_allclose(grid[1], l.fit(inputs[:2] + inputs[3:] + inputs[2:3], 4)[1])

    def test_cluster(self):
        y = np.array([100.0, 0.0, 100.0])
        one = dict(x=(y, np.ones(3, bool)), z=(y, np.zeros(3, bool)))
        two = dict(x=(100 - y, np.ones(3, bool)), z=(y, np.zeros(3, bool)))
        v = rep.bootstrap([one, two], seed=False, draws=400)
        self.assertEqual(v["x"]["groups"], 3)
        self.assertEqual(v["x"]["ci95"], [50, 50])
        self.assertEqual(v["z"]["n"], 0)
        self.assertLess(rep.bootstrap([one, two], seed=True, draws=400)["x"]["ci95"][0], 50)

    def test_lexical(self):
        m = dict(length=np.array([12, 4, 9]), limit=np.array([0, 100, 0]))
        a = [[1], [1], [1]]
        b = [[2], [1, 2], [2]]
        weights = dict(
            original_idf=np.ones(3),
            original_w=np.array([1, 2, 3]),
            natural_idf=np.ones(3),
            natural_w=np.array([[3, 2, 1]]),
        )
        result = rep.compare((a, m), (b, m), weights, "natural")
        self.assertEqual(result["identify"][0].tolist(), [0, 50, 0])
        self.assertEqual(result["subset"][0].tolist(), [100, 50, 100])
        self.assertEqual(result["both_stop"][1].tolist(), [True, False, True])
        self.assertEqual(result["longer"][0].tolist(), [50, 50, 50])

    def test_censor(self):
        class Tokenizer:
            def batch_decode(self, x, skip_special_tokens):
                return ["a" for _ in x]

            def __call__(self, x, **kw):
                return dict(input_ids=[[3] for _ in x])

        tok = Tokenizer()
        with patch.object(rep, "standard_tokenizer", lambda: tok), patch.object(
            f.data, "prompts", lambda t: [{}, {}, {}]
        ):
            bank = dict(alpaca=[[6], [4] * 1023 + [6], [9] * 1024])
            _, out = rep.decode("alpaca", bank, dict(stop=[6]), tok)
            self.assertEqual(out["length"].tolist(), [0, 1023, 1024])
            self.assertEqual(out["limit"].tolist(), [0, 0, 100])
            self.assertEqual(out["count512"].tolist(), [0, 512, 512])


if __name__ == "__main__":
    unittest.main()
