"""Exercise unseen outcomes through a callback and separately through offline replay."""

import unittest
import numpy as np
from v4.certify import audit, Decision
from v4.report_certify import decisions, simulate


class Replay(unittest.TestCase):
    def test_identical_order(self):
        rng = np.random.default_rng(18)
        for n, m in [(43, 17), (100, 100)]:
            binary = lambda size: rng.integers(0, 2, size)
            y = binary(n + m)
            fixed = np.where(binary(n + m), y, -1)
            d = Decision.allocation(binary(n), binary(m), fixed, binary(n + m))
            draws = 4
            for method in ("direct", "screen", "split", "prior"):
                # The online auditor draws one permutation per stratum.
                # Build the identical order as row priorities for replay.
                from v4.certify import strata

                groups = strata(d, method)[1]
                orders = []
                online = []
                for seed in range(draws):
                    rank = np.zeros(n + m, int)
                    gen = np.random.default_rng(seed)
                    for g in groups:
                        perm = gen.permutation(len(g))
                        rank[g.indices[perm]] = np.arange(len(g))
                    orders.append(rank)
                    online.append(audit(d, lambda ix: y[ix], method=method, seed=seed))
                est = decisions(d, y, np.stack(orders), method)
                self.assertAlmostEqual(np.mean([x["calls"] for x in online]), est["calls"])
                self.assertAlmostEqual(
                    np.mean([x["decision"] != np.sign(d.evaluate(y)) for x in online]), est["error"]
                )

    def test_no_unresolved_work(self):
        z = np.zeros(100, int)
        d = Decision.versus(1 - z, z, 1 - z)
        a = simulate(d, z, "test", draws=10)
        self.assertEqual(a["contrast"], -100.0)
        self.assertEqual(a["ambiguous"], 0)
        for m in ("prior", "split", "screen"):
            self.assertEqual(a["methods"][m]["calls"], 0)
            self.assertEqual(a["methods"][m]["error"], 0)


if __name__ == "__main__":
    unittest.main()
