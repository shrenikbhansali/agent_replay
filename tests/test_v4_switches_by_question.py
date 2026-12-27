import unittest
from itertools import product

import numpy as np

from v4.switches_by_question import events, overlap


class RecurrenceTests(unittest.TestCase):
    def test_all_response_bits(self):
        choices = np.array(list(product(range(2), repeat=10)), int).T
        x, y, s, t, f, g, h, k, a, b = choices
        solo = np.broadcast_to([s, t], (2, 3, 2, len(s)))
        paired = np.broadcast_to([[f, g], [h, k]], (2, 3, 2, 2, len(s)))
        primary = events(solo, paired, np.array([x, y]), np.array([a, b]))
        for i, (x, y, s, t, f, g, h, k, a, b) in enumerate(choices.T):
            active = bool(x != y and s and t)
            pos = active and (x, y, y, x) == (f, g, h, k)
            rev = active and (y, x, x, y) == (f, g, h, k)
            for key, value in dict(both=active, positive=pos, reverse=rev).items():
                self.assertTrue((primary[key][:, :, i] == value).all())
                self.assertTrue(
                    (
                        primary[key + "_eligible"][:, :, i] == bool(value and a and b)
                    ).all()
                )

    def test_shared_questions(self):
        z = np.array(
            [[[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], [[1, 1, 0, 1, 0], [1, 0, 0, 1, 0]]],
            bool,
        )
        a = overlap(z)
        self.assertEqual(a["count"], 10)
        self.assertEqual(a["distinct"], 4)
        self.assertEqual(a["repeated_readers"], 2)
        self.assertEqual(a["histogram"], [1, 1, 1, 1, 1])
        self.assertEqual(a["all_seeds"], [2, 2])
        self.assertEqual(a["any_seed"], [3, 3])


if __name__ == "__main__":
    unittest.main()
