"""Small local checks for the mixture comparison. No network or model access."""

import json
import struct
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import wide_source as src
import wide_data as data
import wide_score as score


class Header:
    def __init__(self, b):
        self.length = len(b)
        self.b = b

    def __call__(self, i, j):
        return self.b[i:j]


class Source(unittest.TestCase):
    def test_revisions(self):
        self.assertEqual(len(src.manifest()), 11)
        self.assertEqual(
            src.digest(Path(__file__).resolve().parents[2] / "prereg/v4_wide.md"), src.PLAN
        )
        self.assertEqual(len(set(src.FILES)), 10)
        names = [src.manifest()[k]["data"]["repo"] for k in src.FILES]
        self.assertEqual(len(set(names)), 10)

    def test_header_rejects_bad_layout(self):
        x = dict(shape=[18, 37], shard="weights.safetensors")
        rec = {src.KEY: dict(data_offsets=[120, 120 + 18 * 37 * 2], shape=[18, 37], dtype="BF16")}

        def new():
            m = json.dumps(rec).encode()
            return Header(struct.pack("<Q", len(m)) + m + bytes(65536))

        self.assertEqual(src.parse_header(x, new())["start"], 128 + len(json.dumps(rec).encode()))
        rec[src.KEY]["dtype"] = "F32"
        with self.assertRaises(ValueError):
            src.parse_header(x, new())

    def test_bf16(self):
        r = np.array([1.0, -0.75, 0.125, 0], dtype="<f4")
        self.assertTrue(np.all(src.cast((r.view("<u4") >> 16).astype("<u2"), "BF16") == r))

    def test_cache(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            src.write_record(p, dict(test=True))
            src.write_record(p, dict(test=True))
            with self.assertRaises(ValueError):
                src.write_record(p, dict(test=False))


class Files(unittest.TestCase):
    def test_eligibility(self):
        x = dict(
            chosen=[dict(role="user", content="a", other="x"), dict(role="assistant", content="good ")],
            rejected=[dict(role="user", content="a", other="y"), dict(role="assistant", content="bad")],
        )
        self.assertEqual(data.normalize(x), ("chat", ([("user", "a")], "good ", "bad")))
        x["rejected"][0]["role"] = "system"
        self.assertEqual(data.normalize(x), ("context", None))
        x["chosen"][-1]["role"] = "user"
        self.assertEqual(data.normalize(x), ("roles", None))
        x["chosen"][-1].pop("content")
        self.assertEqual(data.normalize(x), ("missing", None))

    def test_exact_digests(self):
        seq = [
            dict(prompt="q", chosen=x, rejected=y)
            for x, y in [("x", "y"), ("y", "x"), ("x ", "y"), ("x", "x")]
        ]
        stats = Counter()
        k, a, b = data.unpack(seq, stats)
        self.assertEqual(len(np.unique(k["prompts"])), 1)
        self.assertEqual(k["pairs"][0], k["reverse"][1])
        self.assertNotEqual(k["pairs"][2], k["pairs"][0])
        self.assertEqual(stats["identical"], 1)
        x = np.unique(k["pairs"])
        self.assertEqual(len(x), 4)
        self.assertEqual(data.intersection(x, np.unique(k["reverse"])).sum(), 3)
        with TemporaryDirectory() as folder:
            p = Path(folder) / "file.npz"
            proof = data.store(p, k)
            self.assertTrue(np.array_equal(k["pairs"], data.load(p, proof)["pairs"]))

    def test_nested_counts(self):
        rng = np.random.default_rng(2135)
        seq = [dict(prompt="q" + str(i), chosen="a", rejected="b") for i in range(123)]
        keys, a, b = data.unpack(seq, Counter())
        masks = data.conditions(keys, np.arange(123) % 2 == 0)
        h = np.zeros((8, 2, 32), np.int64)
        want = np.zeros_like(h)
        for side in range(2):
            sizes = rng.integers(0, 9, 123)
            ids = rng.integers(0, 36, sizes.sum())
            dropped = data.increment(h, side, ids, sizes, masks)
            self.assertEqual(dropped, int((ids >= 32).sum()))
            for i, chunk in enumerate(np.split(ids, np.cumsum(sizes)[:-1])):
                for t in chunk:
                    if t >= 32:
                        continue
                    want[0, side, t] += 1
                    want[1, side ^ int(masks[0][i]), t] += 1
                    for j, m in enumerate(masks[1:], 2):
                        if m[i]:
                            want[j, side, t] += 1
        np.testing.assert_array_equal(want, h)

    def test_auxiliary(self):
        seq = [
            [[], [5, 4], [3], [9, 3, 3], [2, 3, 6], [20, 0], [3], [1]],
            [[], [5, 3], [3, 1], [9, 3, 3], [2, 8], [1, 0], [7], []],
        ]
        siz = [np.array(list(map(len, g))) for g in seq]
        ids = [np.array(sum(g, [])) for g in seq]
        shared = data.prefix_lengths(ids, siz)
        np.testing.assert_array_equal(shared, [0, 1, 1, 3, 1, 0, 0, 0])
        tall = np.zeros((len(data.LABELS), 2, 16), np.int64)
        rows = np.zeros(len(tall), int)
        lengths = Counter()
        data.supplement(tall, rows, ids, siz, lengths)
        self.assertEqual(lengths["both"], 4)
        self.assertEqual(lengths["one_side"], 2)
        self.assertEqual(lengths["identical_tokens"], 2)
        for side, t in enumerate(ids):
            tall[0, side] = np.bincount(t[t < 16], minlength=16)
        tall[1] = tall[0]
        tall[6] = tall[0]
        tall[12] = tall[10] - tall[11]
        data.validate(tall)
        self.assertEqual(tall[11, 0].sum(), 3)
        self.assertEqual(tall[11, 1].sum(), 4)
        self.assertEqual(tall[13, 0, 6], 2)
        self.assertEqual(tall[13, 1, 6], 0)

    def test_complete_small_pipeline(self):
        import contextlib, io
        from unittest.mock import patch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        def examples(cache, key, fetch):
            x, y = ("red cat", "pink dog") if key == "a" else ("pink dog", "red cat")
            yield [
                dict(prompt="shared", chosen=x, rejected=y),
                dict(prompt="identical", chosen="cat dog", rejected="dog cat"),
                dict(prompt=key, chosen="red pink", rejected="red dog"),
            ]

        with TemporaryDirectory() as f, patch.object(src, "FILES", ("a", "b")), patch.object(
            data, "batches", examples
        ), contextlib.redirect_stdout(io.StringIO()):
            base = Path(f)
            tok = Tokenizer(WordLevel(dict(unk=0, red=1, pink=2, cat=3, dog=4), unk_token="unk"))
            tok.pre_tokenizer = Whitespace()
            tok.save(str(base / "tokens.json"))
            for k in src.FILES:
                data.stage_index(base, base / "out", k)
            info = data.overlap(base, base / "out")
            self.assertEqual(info["table"]["reverse"]["a"]["only_unordered"], 1)
            with patch.object(src, "TOKENS", dict(toy=5)), patch.object(
                src, "canonical", return_value=base / "tokens.json"
            ):
                for k in src.FILES:
                    data.counts(base, base / "out", k, "toy")
                    x = data.totals(base, base / "out", k, "toy")
                    self.assertEqual(int(x["all"].sum()), 12)
                    self.assertEqual(int(x["unique"].sum()), 8)
                    self.assertEqual(int(x["unordered"].sum()), 4)
                    self.assertEqual(int(x["new_prompt"].sum()), 4)
                    self.assertEqual(int(x["suffix"].sum()), 10)
                    self.assertEqual(int(x["first"].sum()), 6)
                    np.testing.assert_array_equal(x["longer"][0], x["longer"][1])


class Scores(unittest.TestCase):
    def test_frequency(self):
        n = np.array([0, 1, 1, 2, 2, 2, 3, 4, 4, 1000, 1050])
        a = np.array([0, 0, 1, 1, 1, 0, 1, 4, 1, 5, 1040])

        def reference(n, a):
            raw = np.zeros_like(n, float)
            for i, t in enumerate(n):
                if t == 0:
                    continue
                b = int(t).bit_length()
                others = [2 * y / x - 1 for x, y in zip(n, a, strict=True) if int(x).bit_length() == b]
                raw[i] = 2 * a[i] / t - 1 - sum(others) / len(others)
            return raw / np.linalg.norm(raw)

        np.testing.assert_allclose(score.feature((a, n - a)), reference(n, a), atol=1e-12)
        np.testing.assert_allclose(score.feature((n - a, a)), -score.feature((a, n - a)), atol=1e-12)
        self.assertEqual(np.count_nonzero(score.feature((a, n - a), "tail")[(n < 2) | (n > 128)]), 0)

    def test_streamed_projection(self):
        rng = np.random.default_rng(110)
        rows, cols = 2035, 91
        d = rng.normal(size=(rows, cols)).astype(np.float32)
        b = np.zeros_like(d)
        pair = ((b, "F32"), (d, "F32"))
        over = {k: {name: rng.integers(0, 18, (2, rows)) for name in data.LABELS} for k in "abc"}
        masks = score.split_masks(rows, 5)
        x = score.compare(over, pair, masks, block=2)
        scale = np.linalg.norm(d.astype(float))
        for key, hist in over.items():
            target = score.feature(hist["all"]) @ d
            got = x["by_file"][key]
            self.assertAlmostEqual(got["all"], np.linalg.norm(target) / scale, 12)
            halves = []
            for w in masks:
                y, z = (score.feature(hist["all"], keep=u) @ d for u in (w, ~w))
                halves.append(score.dot(y, z))
            self.assertAlmostEqual(got["split_all"], np.mean(halves), 6)

    def test_independent(self):
        from itertools import permutations
        import wide_confirm as independent

        rng = np.random.default_rng(280)
        for _ in range(5):
            c = rng.normal(size=(6, 6))
            top = sorted(
                [
                    (sum(c[i, j] for i, j in enumerate(order)), order)
                    for order in permutations(range(6))
                ],
                reverse=True,
            )[:2]
            self.assertEqual(independent.assignments(c), top)
            h = rng.integers(0, 1024, (2, 325), dtype=np.int64)
            np.testing.assert_allclose(independent.direction(h), score.feature(h), rtol=0, atol=1e-12)
        x = np.array([-1.0, 0.0, 1.0, 4.0, 2.0, 9.0], dtype="<f4").reshape(2, 3)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "block"
            for t, b in [
                ("BF16", (x.view("<u4") >> 16).astype("<u2")),
                ("F32", x),
                ("F16", x.astype("<f2")),
            ]:
                p.write_bytes(b.tobytes())
                with p.open("rb") as f:
                    np.testing.assert_array_equal(independent.read_matrix(f, t, 3, 2), x)

    def test_assignment(self):
        panels = {
            k: {
                j: dict(all=(3.0 if (k == j or k == src.EXTRA and j == "o3ig") else 1.0))
                for j in src.FILES
            }
            for k in src.POLICIES
        }
        a = score.summarize(panels)
        self.assertEqual(a["blocks"]["complete"]["all"]["log"]["correct"], 10)
        self.assertEqual(a["extra"]["all"]["instruct"], 1)


if __name__ == "__main__":
    unittest.main()
