"""Regression tests for dimension order at the joint score cache boundary."""

import os
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tiebench import assert_privacy_clean
from v4 import swap_score as s


class TestGrid(unittest.TestCase):
    def test_distinct_order_duplicate_docs_and_incomplete(self):
        logits = np.asarray(
            [[1, 0, 2, 10], [2, 2, 2, 10], [0, 3, 4, 18], [0, 0.5, 0.5, 11]], np.float32
        )
        ref = (np.arange(54).reshape(3, 3, 3, 2) * 3 + 1) % 4
        ref[0, 1, 2, 0] = -1
        data = dict(offset=np.arange(5) * 2, ref=ref)
        plan = dict(name="fixture", length=4, choices=[10, 11], code="a" * 64)
        saved = s.published(plan)
        assert_privacy_clean(saved)
        self.assertEqual(saved["model_loader_sha"], plan["code"])
        self.assertNotIn("code", saved)
        batches = [[2, 0], [1, 3]]
        sample = [1, 3]
        sample_rows = logits[sample].copy()
        sample_rows[0, 1] -= 1
        with TemporaryDirectory() as tmp, patch.dict(os.environ, SLURM_JOB_ID="12345"):
            folder = Path(tmp)
            for f, _, ix in s.chunks(folder, batches):
                s.save(f, ix, logits[ix], plan)
            s.save(folder / "anchors.npz", sample, sample_rows, plan)
            values, keep, meta, m = s.assemble(data, folder, plan, batches, sample)
            self.assertEqual(meta["comparison"]["sign_changes"], 1)
            self.assertEqual(meta["comparison"]["max"], 1)
            self.assertEqual(values.shape, (2, 3, 3, 2))
            np.testing.assert_array_equal(keep, [False, True, True])
            self.assertEqual(m["occurrences"], 36)
            self.assertEqual(m["missed"], 1)
            pos = neg = ties = proper = 0
            for q, i, j, h in np.ndindex(values.shape):
                row = logits[ref[q + 1, i, j, h]]
                self.assertEqual(float(values[q, i, j, h]), float(row[0] - row[1]))
                ties += int(row[0] == row[1])
                pos += int(row[0] > row[1])
                neg += int(row[h] > row[1 - h])
                proper += int(row[3] in plan["choices"])
            self.assertEqual(
                (m["ties"], m["a"], m["preferred"], m["observed"]),
                (ties, pos, neg, proper),
            )
            with self.assertRaises(AssertionError):
                s.assemble(data, folder, {**plan, "length": 5}, batches, sample)


if __name__ == "__main__":
    unittest.main()
