"""Check teacher orientation, credit eligibility and grouped sampling."""

import unittest
from v4.replay_stats import score, summarize


def case(a, b, ok=(1, 1, 1, 1), texts="abcd"):
    scores = [[int(i == pick) for i in range(4)] for pick in (a, b)]
    return score(
        dict(forward=scores[0], reverse=scores[1], options=[dict(stop=1)] * 4),
        ok,
        texts,
    )


class ReplayTest(unittest.TestCase):
    def test_mapping(self):
        for a in range(4):
            for b in range(4):
                scored = case(a, b)
                self.assertEqual(scored["signed"], int(a + b < 3) - int(a + b > 3))
                self.assertEqual(scored["text_change"], int(a + b != 3))
                self.assertEqual(scored["reverse_pick"], 3 - b)

    def test_changed_grade_or_duplicate(self):
        x = case(0, 0, (1, 0, 0, 0))
        self.assertEqual(
            [x[k] for k in ("accepted", "exchange", "grade_change", "signed")],
            [1, 0, 1, 0],
        )
        x = case(0, 0, texts="abca")
        self.assertEqual(
            [x[k] for k in ("id_change", "text_change", "both_pass", "exchange")],
            [1, 0, 1, 0],
        )

    def test_grouping(self):
        stats = summarize([("a", case(0, 0)), ("a", case(3, 3)), ("b", case(0, 3))])
        self.assertEqual(stats["counts"]["exchange_groups"], 1)
        self.assertEqual(stats["rates"]["signed"]["interval95"], [0.0, 0.0])
        self.assertEqual(stats["direction_among_exchanges"]["estimate"], 0.0)
        self.assertIsNone(summarize([("c", case(0, 3))])["direction_among_exchanges"])


if __name__ == "__main__":
    unittest.main()
