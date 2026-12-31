"""Replay the historical order and match every unmodified cell, without archive data."""
import unittest
import json
import numpy as np

from rank2 import bag_compare as c, helm_fit as h, helm_assess as ha
from rank2.test_helm_pipeline import generate


class TestPassages(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(3197)
        a = generate(rng, 33, 31, "train")
        b = generate(rng, 43, 31, "test")
        y = b.grades
        b.grades = None
        lock = h.forecast(a, b, {})
        b.grades = y
        main = ha.run(a, b, lock, 81, 81)
        x = {k: b.scores["c"+k] for k in "qew"}
        x.update(b=x["e"], u=x["q"])
        order = np.asarray(lock["selection"]["c"]["order"])
        with self.assertRaises(AssertionError):
            c.choices(x, order[::-1], lock)
        acts = c.choices(x, order, lock)
        z = c.analyze(b, acts, b.index > 10, main, 81)
        json.dumps(z, allow_nan=False)
        for panel in z.values():
            self.assertEqual(panel["fit"]["n"], 32)
            for subset in ("all", "fit"):
                r = panel[subset]["estimates"]
                for key in ["eb", "uq"]:
                    for suffix in ["S", "A", "D", "S/system", "A/grade"]:
                        self.assertEqual(set(r[f"direct/{key}/{suffix}"].values()), {0.})
                for suffix in ["S", "A", "D", "S/up", "A/down"]:
                    self.assertEqual(r[f"direct/bu/{suffix}"], r[f"direct/eq/{suffix}"])


if __name__ == "__main__":
    unittest.main()
