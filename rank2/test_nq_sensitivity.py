import itertools
import unittest
import numpy as np
from rank2.nq_sensitivity import range_d


class Nested(unittest.TestCase):
    def test_exhaustive(self):
        # Every score is integral with radius 0 or 1. The allowed order can
        # always use integer coordinates, including an arbitrary tie priority.
        raw = np.array(list(itertools.product(range(4), repeat=4)))
        x = raw[:, :, None]
        y = np.array([0., 1., .5, .75])
        for rad in (0, 1):
            grid = np.array(list(itertools.product(range(-rad, rad+1), repeat=4))).T
            scores = x+grid[None, :, :]
            lo = np.full(len(raw), np.inf)
            hi = -lo
            for perm in itertools.permutations(range(4)):
                z = scores[:, perm, :]
                ok = np.any(np.all(np.diff(z, axis=1) <= 0, axis=1), axis=1)
                d = y[perm[0]]-y[next(i for i in perm if i < 2)]
                lo[ok] = np.minimum(lo[ok], d)
                hi[ok] = np.maximum(hi[ok], d)
            aa, bb = range_d(raw, np.broadcast_to(y, raw.shape), rad, 2)
            np.testing.assert_array_equal(lo, aa)
            np.testing.assert_array_equal(hi, bb)


if __name__ == "__main__":
    unittest.main()
