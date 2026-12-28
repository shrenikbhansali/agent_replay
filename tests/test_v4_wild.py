"""Eligibility, token collisions and matched workload tests on small public fixtures."""

from itertools import product
from statistics import mean
import unittest
from unittest.mock import patch

from tiebench import hx
from v4 import wild_data as w
from v4 import wild_bank as b


class Fake:
    eos_token_id = 9

    def apply_chat_template(self, conversation, **kw):
        return [111, 112, 113]

    def encode(self, text, **kw):
        return list(map(int, text))


def row(index, winner, good):
    return dict(
        k=3,
        stem="What is 2 plus 2?",
        candidates=["11", "12", "13"],
        id=hx(["test", index]),
        jud_idx=winner,
        pass_idxs=good,
        is_tie=len(good) > 1,
    )


class Tests(unittest.TestCase):
    def test_neutral(self):
        for n in range(2, 7):
            for choices in product(range(3), repeat=n):
                marks = [w.signed(choices, i) for i in range(n)]
                self.assertAlmostEqual(mean(marks), 0)
        self.assertEqual(w.signed([0, 1, 0], 0), 0)
        self.assertAlmostEqual(w.signed([0, 0, 1, 2], 0), 2 / 3)

    def test_matched(self):
        sample = [
            row(0, 0, [0, 1, 2]),
            row(1, 1, [1]),
            row(2, 2, [0, 2]),
            row(3, 2, [1, 2]),
        ]
        original = sample[2]
        original["candidates"][0] = "13"
        fits = {}
        for arm in w.d.ARMS:
            with patch.object(b, "load", return_value=(sample.copy(), [])):
                rec, _, proof = w.prepare(
                    dict(reader="o37", seed=20, arm=arm, limit=10), Fake()
                )
            self.assertEqual(proof["changes"]["tie"], 3)
            self.assertEqual(proof["roots"], 2)
            self.assertEqual(proof["changes"]["Late"], 1)
            self.assertEqual(proof["changes"]["Early"], 1)
            self.assertEqual(proof["changes"]["Logged"], 0)
            fits[arm] = (proof, [(p, y) for p, y, e in rec])
        for entry in fits.values():
            self.assertEqual(fits["Logged"], entry)

    def test_filter(self):
        r = row(0, 0, [0])
        good = {"qwen3": Fake(), "o37": Fake()}
        self.assertIsNone(b.length_filter(r, good, True))
        r["candidates"][0] = "1" * 8189
        self.assertEqual(b.length_filter(r, good, False), "context")
        r["candidates"][0] = "19"
        self.assertEqual(b.length_filter(r, good, True), "malformed")

    def test_list_priority(self):
        for held in (True, False):
            n = 4
            rows = [
                dict(row(i, 0, [0]), problem_hash=str(i // 2), shard=i % 2)
                for i in range(20)
            ]
            for r in rows:
                r.update(id=str(int(r["problem_hash"]) * 2 + r["shard"]).zfill(2))
            with patch.object(b, "SIZE", (n, n)):
                a, _ = b.select(rows, {"o37": Fake()}, held)
                c, _ = b.select(list(reversed(rows)), {"o37": Fake()}, held)
            self.assertEqual(a, c)
            self.assertEqual(len({r["problem_hash"] for r in a}), n if held else 2)
