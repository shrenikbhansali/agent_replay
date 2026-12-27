import unittest
from unittest.mock import patch
from types import SimpleNamespace
from collections import namedtuple
import sys

import numpy as np

from tiebench import hx
from v4.pass_exchange import assignment, build_design, options, alternative, compare, CELLS, SEEDS
from v4.report_exchange import contrasts, draws


def row(correct=(0, 1, 3), chosen=1, key="x"):
    return dict(k=4, jud_idx=chosen, id=key, pass_idxs=list(correct), candidates=["a", "b", "c", "d"])


class Exchange(unittest.TestCase):
    def test_single_is_unchanged(self):
        r = row((2,), 2)
        for a in CELLS:
            self.assertEqual(assignment(r, a), ([0, 1, 2, 3], 2))

    def test_coded_pair(self):
        r = row((0, 1))
        self.assertEqual(assignment(r, "original"), ([0, 1, 2, 3], 1))
        self.assertEqual(assignment(r, "move"), ([1, 0, 2, 3], 0))
        self.assertEqual(assignment(r, "change"), ([0, 1, 2, 3], 0))
        self.assertEqual(assignment(r, "swapboth"), ([1, 0, 2, 3], 1))
        r["candidates"][0] = " b\n"
        with self.assertRaises(AssertionError):
            alternative(r)

    def test_text_invariance(self):
        r = row()
        other = {**r, "candidates": ["d", "a", "c", "b"], "jud_idx": 3}
        self.assertEqual(r["candidates"][alternative(r)], other["candidates"][alternative(other)])
        r["candidates"][-1] = " a "
        self.assertEqual(alternative(r), 0)
        self.assertEqual(options([r])["counts"]["duplicate_alternative"], 1)

    def test_paired_check(self):
        Example = namedtuple("Example", "uid prompt k valid credit")
        seed = SEEDS[0]
        rows = [row(), row((2,), 2, "z")]

        def build(tok, reader, r, order):
            valid = tuple(i for i, j in enumerate(order) if j in r["pass_idxs"])
            credit = tuple(float(e == r["jud_idx"]) for e in order)
            return Example(r["id"], order, 4, valid, credit)

        def data(*args):
            return [build(None, None, r, list(range(4))) for r in rows], {}, {"n_ties": 1}

        fake = SimpleNamespace(build=build, data=data)
        with patch.dict(sys.modules, {"v4.public": fake}), patch(
            "v4.pass_exchange.load_json", return_value=rows
        ):
            checks = []
            for a in CELLS:
                d, _, meta, proof = build_design(None, "qwen3", seed, a)
                checks.append(proof)
                self.assertEqual(checks[-1], checks[0])
                stats = dict(
                    n=len(d),
                    init="x",
                    seed=seed,
                    order=hx([v.uid for v in d]),
                    valid=hx([v.valid for v in d]),
                    prompt_digest=hx([hx(v.prompt) for v in d]),
                    targets=hx([v.credit for v in d]),
                )
                info = dict(meta=meta, stats=stats, args=dict(reader="qwen3", arm=a, seed=seed))
                compare(proof, a, info)
                stats["valid"] = "wrong"
                with self.assertRaises(AssertionError):
                    compare(proof, a, info)

    def test_factorial(self):
        for k, key in enumerate(("index", "solution", "display")):
            vals = {a: int((i != j, j, i)[k] == 0) for a, (i, j) in CELLS.items()}
            result = contrasts(vals)
            self.assertEqual(result[key], 1)
            for other in {"index", "solution", "display"} - {key}:
                self.assertEqual(result[other], 0)

    def test_boot_pairs(self):
        f = draws([1, 1, 2, 3, 4], 400)
        vals = np.arange(10).reshape(2, 5)
        out = f(contrasts({a: vals + int(i == j) for a, (i, j) in CELLS.items()}))
        self.assertTrue(np.allclose(out["index"]["ci975"], [100, 100]))
        self.assertAlmostEqual(out["solution"]["point"], 0)
        self.assertAlmostEqual(out["index_excess"]["point"], 100)
        swapped = np.array([[1], [0]]) + np.zeros_like(vals)
        out = f(contrasts({a: swapped if i == j else 1 - swapped for a, (i, j) in CELLS.items()}))
        self.assertEqual(out["index_excess"]["point"], 0)
        self.assertEqual(out["index_excess"]["per_seed"], [100, 100])
