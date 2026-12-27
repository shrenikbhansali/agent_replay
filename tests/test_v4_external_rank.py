import unittest
from itertools import combinations
import numpy as np

from v4 import report_external_rank as audit
from v4 import uf_recover_rank as rr


class ExternalRank(unittest.TestCase):
    def test_clustered_scores(self):
        ids = np.array(list(combinations(range(4), 2)) * 12)
        x = rr.laplacian(ids, 4)
        truth = np.arange(4, dtype=float)
        effects = np.tile(x @ truth, (3, 1))
        rec = audit.joint(ids, effects, truth, np.repeat(np.arange(12), 6), draws=200)
        self.assertEqual(rec["prompts"], 12)
        self.assertEqual(rec["ci9875"], [6, 6])
        np.testing.assert_allclose(rec["score"], np.tile((truth - 1.5)[:, None], (1, 2)), atol=1e-9)

    def test_heldout_quality(self):
        labels = list("abcd")
        levels = dict(zip(labels, range(4)))
        train = dict(zip(labels, [3, 5, 7, 9]))
        pair = list(combinations(labels, 2))
        y = np.array([2 * levels[i] - 2 * levels[j] for i, j in pair])
        slope = audit.exposure_slope(pair, train, levels)
        self.assertAlmostEqual(slope, 2.0)
        out = audit.transport(pair, train, levels, slope, y)
        self.assertEqual(out["h4"]["mse"], 0)
        self.assertEqual(out["slope"]["sign"], 100.0)
        self.assertEqual(out["zero"]["sign"], 50.0)

    def test_treatment_direction(self):
        names = list(audit.d.origin.exposure())[:9]
        exposure = audit.d.origin.exposure()
        ix = np.array(list(combinations(range(9), 2)) * 12)
        n = len(ix) * 2
        ids = np.arange(n).reshape(-1, 2)
        rows = [
            dict(models=(names[i], names[j]), group=str(k // 36), mention=False)
            for k, (i, j) in enumerate(ix)
        ]
        vals = np.array([[exposure[names[i]] for i in ix.ravel()]] * 3)
        levels = dict(released=vals, reversed=-vals, tie_aware=vals * 0, random=vals * 0)
        inputs = dict(
            rows=rows,
            ids=ids,
            length=np.ones(n),
            clip=np.zeros(n, bool),
            ref=np.zeros(n),
            values=levels,
        )
        rec = audit.analysis(inputs, exposure, 2, "zs", "arena", draws=30)
        self.assertTrue(rec["strong"])
        self.assertEqual(rec["main"]["correct"], 36)
        self.assertEqual(rec["sensitivity"]["random_soft"]["correct"], 18)


if __name__ == "__main__":
    unittest.main()
