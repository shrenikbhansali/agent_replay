"""Tiny examples for the public audit. No downloads or model calls."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import annotations as ann
import exposure
import fetch
import heads
import lineage
import orientation as hs
import readout
import records


def chat(q, a):
    return [{"content": q, "role": "user"}, {"content": a, "role": "assistant"}]


class Data(unittest.TestCase):
    def test_membership(self):
        forward = ("x", "A", "B", 1, 0)
        other = ("x", "B", "A", 1, 1)
        z = lineage.membership([forward, forward, other], lineage.released([forward, forward]))
        self.assertEqual((z["n"], z["shared_prompts"], z["same"], z["reverse"]), (3, 1, 2, 1))
        self.assertEqual(
            hs.membership(Counter([forward[:3]] * 2), Counter([other[:3]]))["flipped_distinct"], 1
        )
        self.assertEqual(hs.membership(Counter([forward[:3]] * 2), Counter([forward[:3]]))["same"], 1)

    def test_integrity(self):
        with TemporaryDirectory() as d:
            data = b'{"ok": 1}\n'
            record = dict(bytes=len(data), file="a.jsonl", sha256=hashlib.sha256(data).hexdigest())
            p = Path(d) / "a.jsonl.gz"
            p.write_bytes(gzip.compress(data))
            self.assertEqual(fetch.get(p.parent, record), p)
            p.write_bytes(gzip.compress(data + b" "))
            with self.assertRaises(ValueError):
                fetch.get(p.parent, record)

    def test_conversion(self):
        r = {
            "chosen": chat("q", "a"),
            "rejected": chat("q", "b"),
            "score_rejected": 1,
            "score_chosen": 2,
        }
        self.assertEqual(records.convert_pair(r)[1][-2:], (2.0, 1.0))
        self.assertEqual(hs.pair(r), ("q", "a", "b"))
        r["rejected"] = chat("q ", "b")
        self.assertIsNone(hs.pair(r))
        self.assertEqual(records.convert_pair(r)[0], "different_prompts")
        self.assertEqual(exposure.pair(r)[0], "different_context")

    def test_hidden(self):
        g = [(k, v, u, k, 2 * i) for i, (k, v, u) in enumerate(zip("abcd", [4, 4, 2, 2], [2, 4, 2, 1]))]
        x = lineage.inspect([("q", "a", "c", 4, 2)], {"q": g})["distinct"]
        a = x["overall"]
        self.assertEqual((a["counts"]["strict"]["count"], a["counts"]["first_tied"]["count"]), (1, 1))
        self.assertEqual(a["counts"]["restarted"]["count"], 1)
        self.assertAlmostEqual(a["tie_earliest_null"], 0.5)
        self.assertAlmostEqual(a["winner"]["generator_tv"], 0.5)
        self.assertAlmostEqual(a["same_grade"]["slot_tv"], 0.5)
        self.assertAlmostEqual(a["same_grade"]["reference_length"], 5.0)
        self.assertEqual(x["aspects"]["counts"]["tie"]["count"], 1)
        self.assertIsNone(x["aspects"]["tie_earliest"])

    def test_ambiguity(self):
        g = [("a", 4, 2, "A", 10), ("b", 3, 3, "B", 9), ("c", 3, 4, "C", 5), ("c", 2, 2, "D", 8)]
        self.assertEqual(lineage.align(("q", "a", "b"), {"q": g})[0], "repeated_unselected")
        self.assertEqual(lineage.align(("q", "a", "c"), {"q": g})[0], "repeated_member")
        self.assertEqual(lineage.align(("q", "a", "c"), {"q": None})[0], "repeated_prompt")
        self.assertEqual(lineage.align(("q", "a", "c"), {})[0], "absent")

    def test_per_prompt(self):
        g = [(k, v, v, k, 2) for k, v in zip("abcd", [4, 4, 2, 3])]
        x = lineage.inspect(
            [("p", "a", "c", 4, 2), ("p", "a", "d", 4, 3), ("q", "b", "c", 4, 2)], {"p": g, "q": g}
        )
        self.assertAlmostEqual(x["distinct"]["overall"]["tie_earliest"], 2 / 3)
        self.assertAlmostEqual(x["distinct"]["overall_by_prompt"]["tie_earliest"], 1 / 2)

    def test_human(self):
        g = [("B", 10, 3, "train"), ("A", 10, 1, "train")]
        k, (i, j) = ann.locate(g, "A", "B")
        self.assertEqual(k, "unique")
        d = defaultdict(Counter)
        ann.rate(g, i, j, d, human=True, strength=2)
        self.assertEqual(d["four_rating_tie"]["prefer_earlier"], 1)
        self.assertEqual(d["four_rating_tie"]["prefer_2"], 1)
        self.assertEqual(d["helpful_strict_rating"]["agree"], 1)
        ann.rate(g, i, j, d, human=True, strength=0)
        self.assertEqual(d["four_rating_tie"]["indifferent"], 1)
        self.assertEqual(ann.locate(g + [g[0]], "A", "B")[0], "ambiguous_answer")

    def test_dominance(self):
        g = [("X", (2, 1, 1, 2, 4), "train"), ("Y", (3, 3, 3, 3, 1), "train")]
        bank = {"t": g}
        r = {"chosen": chat("t", "X"), "rejected": chat("t", "Y")}
        self.assertEqual(exposure.subgroup(r, bank), ("inverted", "dominated"))
        d = defaultdict(Counter)
        hs.describe(d, g, 0, 1)
        self.assertEqual(d["dominance_four"]["rejected_strict"], 1)
        self.assertEqual(d["dominance_five"]["rejected_weak"], 0)
        self.assertEqual(d["four"]["lower"], 1)

    def test_distinct_sql(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            pairs, train, val = [root / k for k in ("pairs", "train", "val")]
            pairs.write_text(
                "".join(
                    json.dumps({"chosen": chat(k, "a"), "rejected": chat(k, "b")}) + "\n" for k in "pqr"
                )
            )

            def demo(k, x):
                return (
                    json.dumps(dict(prompt=k, response=x, **{z: int(x == "b") for z in hs.SCORES}))
                    + "\n"
                )

            train.write_text("".join(demo(k, t) for k in "pqr" for t in "ab") + 2 * demo("p", "c"))
            val.write_text(demo("q", "c"))
            a, b = hs.distinct_sql(pairs, train, val)
            self.assertEqual(a, dict(n=1, higher=0, tie=0, lower=1))
            self.assertEqual(b["lower"], 2)


class Projection(unittest.TestCase):
    def test_bf16(self):
        a = np.array([1, -0.125, 0, 0.25, -5, 123], dtype="<f4")
        self.assertTrue(np.array_equal(readout.bf16((a.view("<u4") >> 16).astype("<u2")), a))

    def test_bins(self):
        a = np.zeros((2, 2, 12), dtype="i8")
        a[0, :, 3:7] = [[0, 2, 4, 0], [2, 0, 0, 4]]
        a[0, :, 7:11] = [[1, 0, 129, 0], [0, 1, 0, 129]]
        a[1] = a[0]
        p = readout.predictor(a, "tail")
        self.assertEqual(p["summary"]["supported"], 4)
        self.assertEqual(readout.predictor(a, "all")["summary"]["supported"], 8)
        self.assertEqual(readout.predictor(a, "once")["summary"]["supported"], 2)
        y = p["w"] * 3
        y[3:5] += 10
        y[5:7] -= 21
        self.assertAlmostEqual(readout.signed(p, y), 1)
        self.assertAlmostEqual(readout.signed(p, -y), -1)
        self.assertIsNone(readout.signed(p, y * 0))
        self.assertAlmostEqual(readout.deviations(p, -y, count=12)["observed"], -1)

    def test_prefix(self):
        self.assertEqual(exposure.tail([1, 3], [1, 3, 4]), ([], [4]))
        self.assertEqual(exposure.tail([3, 4, 3], [3, 9, 3]), ([4, 3], [9, 3]))
        self.assertEqual(exposure.tail([], []), ([], []))

    def test_coefficient(self):
        bank = dict()
        for mode in readout.METHODS:
            for k in readout.BANKS:
                x = np.zeros((7, 3))
                x[:, 0] = 1
                if k == "help":
                    x[:] = [0, 0, 100]
                bank[mode, k] = x
        _, v = readout.directions(bank, "help")
        self.assertTrue(np.allclose(v, np.array([[1], [0], [0]])))
        tags, v = readout.directions(bank, "prm")
        self.assertEqual(v[2, tags.index(("all", "help"))], 0)
        self.assertGreater(v[2, tags.index(("all", "prm"))], 0)

    def test_assignment(self):
        a = readout.pairing(np.array([[2.0, 1.0], [0.5, 2.0]]), ("p", "q"))
        self.assertEqual(a["log"]["at_least"], 1)
        self.assertEqual(a["sum"]["best_data_for_model"], {"p": "p", "q": "q"})
        b = readout.pairing(np.ones((3, 3)), ("p", "q", "r"))
        self.assertEqual(b["sum"]["at_least"], 6)

    def test_static_reader(self):
        a = heads.Directory(50, b"abc", b"z")
        self.assertEqual(a.read(2), b"ab")
        self.assertEqual(a.seek(-1, 2), 49)
        self.assertEqual(a.read(2), b"z")
        a.seek(12)
        with self.assertRaises(ValueError):
            a.read(1)


class Choices(unittest.TestCase):
    class Toy:
        @staticmethod
        def encode(rows, **kwargs):
            return [list(map(int, r)) for r in rows]

    def contrasts(self, swap=False):
        import duels

        rows = [
            ("a", 0, "3345", "3344", ()),
            ("a", 0, "34", "34", ()),
            ("b", 1, "7336", "7344", ()),
            ("c", 1, "6666", "7777", ()),
            ("d", 1, "6655", "7344", ()),
            ("e", 0, "83455", "8776", ()),
        ]
        if swap:
            rows = [(q, z, y, x, tags) if z == 0 else (q, z, x, y, tags) for q, z, x, y, tags in rows]
        return duels.join(rows, self.Toy(), vocab=10)

    def test_sum_matches_centered_correlation(self):
        import duels, decisions

        h = self.contrasts()
        coef = np.array([19.0, 2.0, 52.0, 1.0, 6.0, 17.0, 8.0, 3.0, 1.0, 2.0])
        for flag in (True, False):
            a, b = duels.counts(h, 10)[int(flag)]
            ix, bin_id, n = decisions.frame(a, b, "tail")
            c = readout.center((a[ix] - b[ix]) / n, bin_id)
            effect = c @ readout.center(coef[ix], bin_id)
            w = decisions.influence(a + b, coef, "tail")
            scores = decisions.value(h, duels.features(h, flag), w)
            self.assertAlmostEqual(scores.sum(), effect)
            self.assertAlmostEqual(scores[1], 0.0)
            self.assertEqual(decisions.wins(scores)[1], 0.5)

    def test_hold_out(self):
        import duels, decisions

        halves = np.arange(10) % 2

        def design(h):
            features = duels.features(h)
            x, n = decisions.cross_design(h, features, halves)
            for i, col in enumerate(x.T):
                self.assertFalse(np.any(col[halves == i % 2]))
            rng = np.random.default_rng(42)
            model = rng.standard_normal((10, 3))
            score = decisions.cross_predict(h, features, halves, n, model @ (model.T @ x))
            return x, n, score

        a = self.contrasts()
        b = self.contrasts(True)
        x, n, sc = design(a)
        y, m, flipped = design(b)
        np.testing.assert_array_equal(n, m)
        np.testing.assert_array_equal(x[:, :2], y[:, :2])
        test = a["fold"] == 0
        np.testing.assert_allclose(sc[test], -flipped[test])

    def test_omissions(self):
        import omitted

        self.assertEqual(
            omitted.alternatives([3, 3, 1, 1], 0, 2), {"positive": (0, 1), "negative": (2, 3)}
        )
        self.assertEqual(omitted.alternatives([4, 3, 3, 2], 0, 3), {"unused": (1, 2)})
        with self.assertRaises(ValueError):
            omitted.alternatives([3, 3, 1, 1], 0, 1)

    def test_exhaustive_assignments(self):
        import expand
        from itertools import permutations

        rng = np.random.default_rng(192531)
        for n in range(2, 7):
            names = tuple("file" + str(i) for i in range(n))
            for a in (
                np.zeros((n, n)),
                rng.normal(size=(n, n)),
                rng.integers(-3, 4, size=(n, n)).astype(float),
            ):
                all_values = sorted(
                    (float(sum(a[i, j] for i, j in enumerate(p))) for p in permutations(range(n))),
                    reverse=True,
                )
                result = expand.select(a, names)
                self.assertAlmostEqual(result["best"], all_values[0], places=11)
                self.assertAlmostEqual(result["second"], all_values[1], places=11)
                self.assertNotEqual(result["winner"], result["runner_up"])
                self.assertEqual(result["unique"], all_values[0] - all_values[1] > 1e-11)
                for field, value in (("winner", result["best"]), ("runner_up", result["second"])):
                    order = [names.index(result[field][name]) for name in names]
                    self.assertEqual(sorted(order), list(range(n)))
                    self.assertAlmostEqual(a[np.arange(n), order].sum(), value, places=11)
        with self.assertRaises(AssertionError):
            expand.optimal(np.array([[np.nan, -0.1], [0.2, 1.0]]))

    def test_balanced_ranks_and_null(self):
        import expand
        from hashlib import sha256

        names = ["A", "B", "C"]
        a = np.array([[2.0, 1, 2], [0, 3, 2], [0, 1, 1]])
        rec = expand.summarize(a, names, False)
        self.assertEqual(rec["row"]["first"], 1)
        self.assertEqual(rec["column"]["first"], 2)
        self.assertEqual(rec["row"]["ranks"]["A"]["other_ties"], 1)
        self.assertEqual(rec["column"]["ranks"]["C"]["rank"], 3)
        bits = [expand.ext.flip("ab", j) for j in range(37)]
        ref = [
            int(sha256(f"expanded-null-1|ab|{j}".encode()).hexdigest()[1], 16) % 2 for j in range(37)
        ]
        self.assertEqual(bits, ref)
        self.assertEqual(set(bits), {0, 1})

    def test_unpaired_axes(self):
        import unmatched

        rng = np.random.default_rng(8327)
        n, width = 5, 16
        x = 0.05 * rng.standard_normal((n, n, width))
        direction = readout.unit(rng.standard_normal(width))
        for i in range(n):
            x[i, i] += direction
        v, r = unmatched.audit(x, np.ones(n))
        for i in range(n):
            self.assertGreater(v[i, i, 0] @ direction, 0.94)
            self.assertGreater(abs(v[i, i, 1] @ direction), 0.94)
            self.assertGreater(r[i, i], 0.87)
        mats = np.stack([np.eye(n), -np.eye(n)])
        stats = unmatched.trial_stats("check", mats)
        self.assertEqual(stats["values"], [[n, n, n, n], [0, 0, 0, 0]])

    def test_split_predictors(self):
        import unmatched

        rng = np.random.default_rng(45)
        h = rng.integers(1, 7, size=(2, 2, 131))
        p = readout.predictor(h, "tail")
        cells = [rng.permutation(131) < 65 for _ in range(4)]
        b = unmatched.feature_matrix([h], [p], cells, "tail")
        self.assertEqual(b.shape, (131, 9))
        np.testing.assert_allclose(b[:, 0], p["w"], atol=1e-7)
        self.assertFalse(np.any(b[:, 1::2] * b[:, 2::2]))

    def test_zero_heads(self):
        import decisions

        self.assertFalse(decisions.coordinates(np.zeros(10), np.zeros(10), "tail").any())
        a = np.ones(10)
        self.assertFalse(decisions.coordinates(a, a, "tail").any())
        self.assertTrue(np.all(decisions.wins(np.zeros(8)) == 0.5))


if __name__ == "__main__":
    unittest.main()
