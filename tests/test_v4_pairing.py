from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from v4 import pairing_stats as st, report_pairing as report

f = report.f
d = f.d


def documents(n):
    rng = np.random.default_rng(727)
    length = rng.integers(6, 10, n * 4)
    return dict(
        q=np.full(n * 4, 3),
        tokens=rng.integers(1, 64, length.sum()),
        offset=np.r_[0, np.cumsum(length)],
        read=rng.random((n, 4)).argsort(1),
        pad=np.array([0]),
    )


class Design(unittest.TestCase):
    def test_matched(self):
        g = np.array(
            [[6, 5, 4, 1], [7, 6, 5, 2], [8, 7, 6, 2], [8, 5, 4, 2]] * 398, float
        )
        g[-1, 3] = 1
        a = documents(len(g))
        for task in d.TASKS:
            groups, card = d.design(task, dict(train=1504, held=len(g) - 1504), g)
            self.assertEqual(card["retained"], 1472)
            self.assertEqual(card["unused"], 32)
            self.assertEqual(card["split"]["identical_gaps"], 736)
            report.verify_assignment(task, g, groups)
            for seed in d.SEEDS:
                used = set()
                for arm in d.ARMS:
                    pair, order = f.layout(a, groups, seed, arm)
                    active = report.verify_order(
                        task, seed, arm, pair, order, groups, a
                    )
                    self.assertFalse(used & active)
                    used.update(active)
                self.assertEqual(len(used), 2944)
                self.assertEqual(len(order), 46)
            groups["split"][0] = groups["split"][0, ::-1]
            with self.assertRaises(AssertionError):
                report.verify_assignment(task, g, groups)

    def test_direct(self):
        x = np.array(list(product(range(5), repeat=4)))
        z = st.score(x)
        self.assertEqual(len(z["BC"]), 625)
        self.assertTrue((np.abs(z["crossing_contrast"]) <= 100).all())
        self.assertTrue((z["crossing_contrast"] * (x[:, 1] - x[:, 2]) >= 0).all())
        self.assertTrue((z["crossing_contrast"][x[:, 1] == x[:, 2]] == 0).all())
        self.assertEqual(
            st.score(np.array([[5.0, 3.0, 2.0, 1.0]]))["crossing_contrast"][0], 0
        )
        self.assertEqual(
            st.score(np.array([[3.0, 3.0, 2.0, 1.0]]))["crossing_contrast"][0], 25
        )

    def test_pure_reversal(self):
        block = np.arange(32).reshape(-1, 2)
        c = np.ones(len(block), int)
        scores = np.zeros((3, 2, 32, 4))
        scores[:, 0, ::2] = [2, 4, 1, 3]
        scores[:, 1, 1::2] = [2, 4, 1, 3]
        x = st.summarize(scores, (block, c), 131)
        self.assertTrue(x["reversal_clear"])
        self.assertEqual(x["seeds_reversing"], 3)
        self.assertEqual(x["summaries"]["D1"]["ci95"], [50.0, 50.0])
        self.assertEqual(x["summaries"]["D2"]["ci95"], [-50.0, -50.0])
        self.assertEqual(x["summaries"]["swing"]["point"], 100.0)
        self.assertEqual(x["summaries"]["BC_margin"]["point"], 3.0)
        y = st.summarize(scores, (block, -c), 35)
        self.assertEqual(y["seeds_opposite"], 3)
        self.assertEqual(y["summaries"]["swing"]["point"], -100.0)

    def test_margin_without_reversal(self):
        b = np.arange(16).reshape(-1, 2)
        coin = np.ones(len(b), int)
        s = np.zeros((1, 2, 16, 4))
        s[:] = [8, 2, 4, 1]
        s[:, 0, ::2] = s[:, 1, 1::2] = [8, 4, 2, 1]
        record = st.summarize(s, (b, coin), 97)
        self.assertEqual(record["summaries"]["swing"]["point"], 0)
        self.assertGreater(record["summaries"]["BC_margin"]["point"], 0)
        self.assertEqual(record["randomization"]["p_two_sided"], 1)

    def test_independent_recount(self):
        rng = np.random.default_rng(1493)
        pair = np.arange(128).reshape(-1, 2)
        coin = rng.choice([-1, 1], len(pair))
        x = rng.integers(-20, -4, (3, 2, 2, 128, 4)).astype(float)
        ref = rng.integers(-20, -4, (128, 4))
        lens = rng.integers(2, 8, (128, 4))
        views = dict(assigned=(pair, coin), external=(pair[4:], coin[4:]))
        a = st.analyze(x, ref, lens, views, "hs", 129)
        report.check_values(x, ref, views, a["gain"]["two"])
        self.assertEqual(a, st.analyze(x, ref, lens, views, "hs", 129))


@unittest.skipUnless(os.getenv("V4_TINY_NET"), "optional miniature Torch model")
class Training(unittest.TestCase):
    def test_learner(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from copy import deepcopy
        import torch

        torch.manual_seed(7310)
        documents0 = documents(66)
        net = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=64,
                num_key_value_heads=2,
            )
        ).eval()
        ref, _ = f.f.measure(net, documents0, 0)
        partition = np.arange(64).reshape(-1, 2)
        seed = d.SEEDS[0]
        setup = dict(split=partition, draws={seed: d.schedule(partition, "s", seed)})
        initial = set()
        last = set()
        for tag in d.ARMS:
            pair, steps = f.layout(documents0, setup, seed, tag)
            config = dict(arm=tag, seed=seed, updates=len(steps))
            arr, fit = f.fit(deepcopy(net), documents0, config, pair, steps, ref)
            initial.add(fit["initial"]["digest"])
            last.add(fit["measures"][-1]["weights"]["digest"])
            self.assertEqual(arr.shape, (2, len(ref)))
            self.assertFalse(np.array_equal(arr[-1], ref))
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                f.f.write_scores(root, arr, dict(config=config, fit=fit))
                np.testing.assert_array_equal(f.read(root, config, len(ref))[0], arr)
                with self.assertRaises(AssertionError):
                    f.read(root, dict(config, seed=33), len(ref))
        self.assertEqual(len(initial), 1)
        self.assertEqual(len(last), 2)


if __name__ == "__main__":
    unittest.main()
