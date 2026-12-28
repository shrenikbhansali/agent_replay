import unittest
import os
from itertools import product
import numpy as np
from v4 import decode_plan as p


class ExchangeTest(unittest.TestCase):
    def test_before_first(self):
        u = [[3, 1, 0], [4, 0]]
        self.assertIsNone(p.action(u, 0, "before"))
        self.assertEqual(p.action(u, 0, "proposal"), 0)
        self.assertEqual(p.action(u, None, "output"), 0)
        self.assertIsNone(p.action(u, 2, "proposal"))
        self.assertEqual(p.action(u, 0, "after"), 1)

    def test_schedule(self):
        y = [[1, 3, 4, 0], [1, 3, 5, 0]]
        x = [[8, 0], [8, 3, 5, 0]]
        z = [[1, 0], [1, 0]]
        scheduled = p.override([y, x, z], [2, 1, 0], "proposal")
        self.assertEqual(scheduled, {2: [(0, 5), (1, 4)], 1: [(2, 3), (3, 0)]})
        f = p.Redirect(11, scheduled)
        original = np.eye(6)
        for s in range(3):
            before = np.zeros((6, s + 11))
            result = f(before, original.copy())
            self.assertEqual(
                result.argmax(-1).tolist(),
                [[0, 1, 2, 3, 4, 5], [0, 1, 3, 0, 4, 5], [5, 4, 2, 3, 4, 5]][s],
            )
        f.check()

    def test_exact_replay(self):
        from v4.decode_exchange import prefix_override, check_repeat

        y = [[1, 3, 4, 0], [1, 3, 5, 0]]
        x = [[1, 3, 0], [1, 3, 0]]
        sched, on = prefix_override([x, y], [1, 2], "proposal")
        self.assertEqual(on, [False, True])
        self.assertEqual(
            sched, {0: [(2, 1), (3, 1)], 1: [(2, 3), (3, 3)], 2: [(2, 5), (3, 4)]}
        )
        placebo, state = prefix_override([x, y], [1, 2], "placebo")
        self.assertEqual(on, state)
        self.assertEqual(placebo[2], [(2, 4), (3, 5)])
        self.assertTrue(
            check_repeat(y, 2, [y[0], [1, 3, 5, 6, 0]], "placebo", 0, 5)["diverged"]
        )
        with self.assertRaises(AssertionError):
            check_repeat(y, 2, y[::-1], "placebo", 0, 5)
        with self.assertRaises(AssertionError):
            check_repeat(x, 1, y, "placebo", 0, 5)
        self.assertTrue(check_repeat(x, 1, y, "rerun", 0, 5)["diverged"])

    def test_prefix(self):
        z = [[4, 6, 7, 0], [4, 8, 6, 0]]
        self.assertEqual(p.verify(z, 1, z[::-1], "proposal", 0, 5), 1)
        self.assertIsNone(p.verify(z, 1, z, "before", 0, 5))
        with self.assertRaises(AssertionError):
            p.verify(z, 1, z, "proposal", 0, 5)
        with self.assertRaises(AssertionError):
            p.verify(z, 1, z[::-1], "after", 0, 5)
        for ok, bad in (([4, 8, 8, 0], [7, 6, 6, 0]), ([4, 6, 0], [4, 8, 0])):
            with self.assertRaises(AssertionError):
                p.verify(z, 1, [ok, bad], "proposal", 0, 5)

    def test_missing(self):
        z = [[1, 4, 0], [1, 4, 7]]
        self.assertEqual(p.verify(z, 2, z[::-1], "proposal", 0, 3), 2)
        f = p.features(z, z[::-1], z, "proposal", 0)
        self.assertTrue(f["changed"])
        self.assertFalse(f["exchange"])
        z = [[1, 4, 0], [1, 4, 7, 0]]
        f = p.features(z, z[::-1], z, "proposal", 0)
        self.assertTrue(f["exchange_source"] and f["matched"])
        self.assertEqual(p.trim([1, 0, 0], 0, 4), [1, 0])
        self.assertEqual(p.trim([1, 2], 0, 2), [1, 2])

    def test_all_cases(self):
        options = [
            list(s) + [0] for n in range(1, 4) for s in product((1, 2), repeat=n)
        ]
        for left, right, k in product(options, options, range(4)):
            free = [left, right]
            same = p.first(*free)
            for rule in p.RULES:
                u = dict(free=None, before=k - 1, proposal=k, after=k + 1, output=same)[
                    rule
                ]
                step = (
                    None
                    if (
                        u is None
                        or u < 0
                        or u >= min(map(len, free))
                        or left[u] == right[u]
                    )
                    else u
                )
                self.assertEqual(p.action(free, k, rule), step)

    @unittest.skipUnless(os.getenv("V4_TEST_TORCH") == "1", "torch on a compute node")
    def test_greedy_replay(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from v4.decode_exchange import replay, check_repeat, RULES

        class Tok:
            padding_side = "left"
            eos_token_id = 0
            pad_token_id = 1

            @staticmethod
            def pad(x, **kwargs):
                from transformers import BatchEncoding

                w = max(map(len, x["input_ids"]))
                inputs = torch.tensor([[1] * (w - len(i)) + i for i in x["input_ids"]])
                return BatchEncoding(
                    dict(input_ids=inputs, attention_mask=(inputs != 1).long())
                )

        torch.manual_seed(7818)
        m = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=58,
                hidden_size=32,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                eos_token_id=0,
                pad_token_id=1,
            )
        ).eval()
        pairs = [[[7, 17], [7, 22]], [[44, 12, 3], [44, 12, 7]], [[43, 35], [43, 35]]]
        keys = [0, 1, 2]
        from collections import Counter

        audit = Counter()
        trials, n = replay(m, Tok(), dict(cap=9), pairs, keys, audit)
        self.assertEqual(audit["repeat"], 3)
        self.assertEqual(set(trials), set(RULES))
        self.assertGreater(n, 1)
        for key, values in trials.items():
            for i, group in enumerate(values):
                verifier = p.verify if key in p.RULES else check_repeat
                verifier(trials["free"][i], keys[i], group, key, 0, 9)
            self.assertEqual(values[2], trials["free"][2])


class GradeTest(unittest.TestCase):
    def test_signed_pair(self):
        from v4.report_decode import summarize

        left = np.array([1, 0, 0, 0, 1])
        direct = np.stack([left, 1 - left])
        a = {}
        for i, arm in enumerate(("oppF", "oppL")):
            a[arm] = {}
            for name in (*p.RULES, "rerun", "placebo", p.MATCHED):
                invert = (name in ("proposal", p.MATCHED, "output")) ^ bool(i)
                a[arm][name] = np.stack([direct[::-1] if invert else direct] * 3)
        d = summarize(a, left, np.array([1, 1, 2, 3, 4]))
        self.assertTrue(
            d["primary"] and d["robust"] and d["specific"] and d["quantitative"]
        )
        self.assertEqual(d["estimates"]["proposal"]["point"], -100.0)
        self.assertEqual(d["estimates"]["matched"]["point"], -100.0)
        self.assertEqual(d["paired"]["proposal"]["event"]["n"], 15)
        self.assertEqual(
            d["individual"]["proposal"]["oppL"]["exchanged"]["distinct"], 5
        )
        self.assertEqual(d["individual"]["before"]["oppF"]["exchanged"]["distinct"], 0)
        self.assertEqual(d["paired"]["before"]["reverse"]["n"], 0)
        b = {"oppF": a["oppL"], "oppL": a["oppF"]}
        d = summarize(b, left, np.array([1, 1, 2, 3, 4]))
        self.assertFalse(d["primary"])
        self.assertEqual(d["paired"]["proposal"]["reverse"]["n"], 15)


if __name__ == "__main__":
    unittest.main()
