"""Standard-library tests, including an optional full replay on the public inputs."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import verify_gpqa as v
else:
    import verify_gpqa as v


def model_panel():
    """Small alphabet with a transparent exact optimum and 13 interchangeable leaders."""
    k = v.MODELS
    blank = ((0,) * k,)
    active = tuple(sorted(tuple(int(i in chosen) for i in range(k))
                          for size in [1, 2] for chosen in combinations(range(k), size)))
    # Only 139 rows can distinguish any two coordinates by one. The rest
    # are fixed. The active rows allow a lone leader or a pair of winners.
    prefix = v.ROWS - v.INITIAL
    rows = [blank] * prefix + [active] * v.INITIAL
    leaders = []
    for m in range(k):
        one = tuple(int(i == m) for i in range(k))
        base = [0] * prefix + [active.index(one)] * v.INITIAL
        alt = [-1] * prefix
        for n in range(k):
            if n != m:
                pair = tuple(int(i in (m, n)) for i in range(k))
                alt.extend([active.index(pair)] * (k - 2))
        alt.extend([-1] * (v.ROWS - len(alt)))
        leaders.append(dict(base=base, switch=alt))
    return rows, dict(format=v.VERSION, leaders=leaders)


class Local(unittest.TestCase):
    def test_independent_enumerator(self):
        # Repeated endpoints, including an incorrect slot used on both sides.
        labels = [True] * 3 + [False] * 29
        pairs = [(0, 3), (3, 0), (1, 4), (5, 2), (2, 6)]
        good, bad, side, legal = v.alternatives(labels, pairs)

        def constraints(vec):
            sides = Counter(zip(side, vec))
            counts = Counter(zip(good, vec))
            return sides, sorted(counts.values())

        reference = {p for p in permutations(bad) if constraints(p) == constraints(bad)}
        self.assertEqual(legal, reference)
        self.assertNotIn((3, 5, 4, 3, 6), legal)  # original repeat lost
        self.assertNotIn((3, 3, 5, 4, 6), legal)  # changed side counts

    def test_tie_goes_right(self):
        pairs = [(0, 1)] * 3 + [(1, 0)] * 2
        old, table = v.row_table([True] + [False] * 31, pairs,
                                 [[0] * 32, [1] + [0] * 31, [0] + [1] * 31])
        self.assertEqual(table[old], (2, 5, 0))
        self.assertEqual(len(v.supports([{1: table[old], 2: table[old]}])[0]), 1)

    def test_common_shift(self):
        self.assertEqual(v.owner([3] * 13, [2] * 12 + [3]), 12)
        with self.assertRaisesRegex(v.Invalid, "switch effect"):
            v.owner([3] * 13, [2] * 11 + [3, 3])

    def test_broken_pin(self):
        with TemporaryDirectory() as d:
            (Path(d) / "data.zip").write_bytes(b"untrusted")
            with self.assertRaisesRegex(v.Invalid, "source digest"):
                v.pinned(Path(d))

    def test_duplicate_key(self):
        with self.assertRaisesRegex(v.Invalid, "duplicate JSON key"):
            json.loads('{"switch": [], "switch": []}', object_pairs_hook=v.distinct)


class Proof(unittest.TestCase):
    def setUp(self):
        self.rows, self.cert = model_panel()
        self.record = self.cert["leaders"][0]
        self.first = v.ROWS - v.INITIAL

    def reject(self, reason):
        with self.assertRaisesRegex(v.Invalid, reason):
            v.verify(self.rows, self.cert)

    def test_sharp_and_requested(self):
        result = v.verify(self.rows, self.cert, list(reversed(range(v.MODELS))))
        self.assertEqual(result["sharp_lead"], 128)
        self.assertEqual(result["strict_orders"], 6227020800)
        self.assertEqual(result["common_shift_switches"], 0)
        self.assertTrue(result["requested_order_checked"])

    def test_coverage(self):
        self.cert["leaders"].pop()
        self.reject("leader coverage")

    def test_order(self):
        with self.assertRaisesRegex(v.Invalid, "permutation"):
            v.verify(self.rows, self.cert, [0] * 13)

    def test_negative_index_and_bool(self):
        for value in (-1, True, 1):
            self.record["base"][0] = value
            self.reject("base ordinal")

    def test_two_switches_same_row(self):
        self.record["switch"][self.first] = [1, 2]
        self.reject("switch ordinal")

    def test_nonunit(self):
        self.record["switch"][self.first] = self.record["base"][self.first]
        self.reject("switch effect")

    def test_missing_switch(self):
        self.record["switch"][self.first] = -1
        self.reject("switch supply")

    def test_wrong_beneficiary(self):
        # Still 132 lawful switches, but an extra one belongs to another model.
        alt = self.record["switch"]
        alt[self.first] = alt[self.first + 11]
        self.reject("switch supply")

    def test_base_gap(self):
        self.record["base"][-1] = self.record["switch"][self.first]
        self.reject("base gaps")

    def test_wrong_upper_bound(self):
        # An unused extra option on a fixed row leaves every witness feasible
        # but invalidates the claim that these witnesses certify optimality.
        self.rows[0] += tuple(sorted(tuple(int(i == j) for i in range(13)) for j in range(13)))
        self.reject("sharpness")


class Release(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(sha256(v.DEFAULT.read_bytes()).hexdigest(),
                         "72cf86bc2290cfbda0cfa6955d1ce0988fc90212295e9c72e1e649dcff42261f")

    @unittest.skipUnless(os.environ.get("GPQA_STORE"), "set GPQA_STORE for public replay")
    def test_public(self):
        records = v.tables(*v.public_panel(Path(os.environ["GPQA_STORE"])))
        cert = json.loads(v.DEFAULT.read_bytes(), object_pairs_hook=v.distinct)
        rows = v.supports(records)
        report = v.verify(rows, cert, [12, 0, 8, 9, 10, 7, 4, 1, 3, 5, 6, 11, 2])
        self.assertEqual(report["joint_credit_vectors"], 5769)
        self.assertEqual(report["common_shift_switches"], 0)
        self.assertEqual(report["strict_orders"], 6227020800)
        self.assertEqual(report["sharp_lead"], 128)
        # Verify that the real certificate is checked on its merits.
        alt = cert["leaders"][0]["switch"]
        alt[next(i for i, x in enumerate(alt) if x != -1)] = -1
        with self.assertRaisesRegex(v.Invalid, "switch supply"):
            v.verify(rows, cert)


if __name__ == "__main__":
    unittest.main()
