import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from v4 import fallback_data as b, fallback_fit as f


def mock_data():
    rng = np.random.default_rng(8413)
    length = rng.integers(6, 12, 156)
    return dict(
        q=np.full(156, 3),
        tokens=rng.integers(1, 64, size=length.sum()),
        offset=np.r_[0, np.cumsum(length)],
        read=rng.random((39, 4)).argsort(1),
    )


class Design(unittest.TestCase):
    def test_trial(self):
        for task in b.TASKS:
            for seed in b.SEEDS:
                z = b.design(task, seed, 1536)
                self.assertEqual(b.schedule(z), b.schedule(b.design(task, seed, 1536)))
                self.assertEqual(z["steps"].shape, (96, 32))
                self.assertTrue(np.all(z["assigned"][z["pairs"]].sum(1) == 1))
                self.assertTrue(
                    np.all(
                        z["steps"].reshape(-1, 2)
                        == z["pairs"][
                            np.argsort(z["pairs"][:, 0])[
                                np.searchsorted(
                                    z["pairs"][:, 0], z["steps"].reshape(-1, 2)[:, 0]
                                )
                            ]
                        ]
                    )
                )
                z0 = z["assigned"]
                self.assertEqual(1536 * 2, f.roles("x", z0).sum())
                self.assertTrue((f.roles("x", z0) + f.roles("y", z0) == 4).all())
                self.assertTrue((f.roles("stopx", z0) == f.roles("x", z0)).all())
                self.assertFalse(np.array_equal(z0, z["placebo"]))

    def test_filters(self):
        def ex(q):
            return (
                "train",
                q,
                list("adbc"),
                [4, 1, 3, 2],
                [[z] * 4 for z in (4, 1, 3, 2)],
                None,
            )

        groups, z = b.candidates(
            "hs", [ex("a"), ex("A "), ex("b"), ex("ｘ"), ("held", *ex("X")[1:])]
        )
        self.assertEqual(z["train"]["unique"], 1)
        self.assertEqual(z["held"]["unique"], 0)
        self.assertEqual(groups["train"][0][1], list("abcd"))
        self.assertEqual(groups["train"][0][3][1], [3] * 4)
        for issue, answers, grades in (
            ("text", "aabc", [4, 3, 2, 1]),
            ("size", "abc", [1, 2, 3]),
            ("rating", "abcd", [4, 1, 1, 3]),
        ):
            self.assertEqual(
                issue, b.strict("q", list(answers), grades, [[3] * 4] * 4)[0]
            )

    def test_block_schedule(self):
        x = mock_data()
        d = b.design("uf", 149101, 32)
        z = f.make_order(x, d)
        for pos, blocks in enumerate(z):
            self.assertEqual(sorted(sum(blocks, [])), list(range(32)))
            lengths = np.diff(x["offset"]).reshape(-1, 4)
            self.assertTrue(all(lengths[g].max() * 4 * len(g) <= 8192 for g in blocks))


class Estimation(unittest.TestCase):
    def test_alignment(self):
        from v4 import fallback_stats as st

        n = 64
        draws = [b.design("uf", s, n) for s in b.SEEDS]
        rec = np.stack([z["assigned"] for z in draws]).astype(bool)
        ref = np.full((68, 4), -20.0)
        good = np.tile([7, 5, 2, -1.0], (3, 68, 1)) + ref
        x, y = good.copy(), good.copy()
        x[:, :n, 1][rec] -= 8
        y[:, :n, 1][~rec] -= 8
        policies = dict(x=x, y=y, stopx=good, stopy=good, list=good, winner=good)
        p = st.analyze(
            ref,
            policies,
            np.full_like(ref, 4),
            dict(axes=np.ones((68, 4, 4))),
            draws,
            f.METHODS,
            130,
        )
        value = p["main"]["gain"]
        self.assertTrue(all(value["tests"].values()))
        self.assertLess(value["sharp"]["two_sided"]["BC"], 0.01)
        self.assertEqual(value["sharp"]["two_sided"]["all_correct"], 1)
        self.assertEqual(value["all"]["difference"]["BC"]["by_seed"], [-1] * 3)
        self.assertEqual(value["all"]["difference"]["best_to_fallback"]["mean"], -1.0)
        self.assertEqual(value["held"]["x_minus_y"]["BC"]["mean"], 0.0)
        self.assertTrue(p["stop"]["gain"]["over_main"]["joint"])
        self.assertEqual(p["list"]["gain"]["over_main"]["mean_role_pair"]["mean"], 0.0)
        self.assertEqual(p["main"]["reference"]["all"]["reject_B"]["BC"]["mean"], 0.5)

    def test_replay(self):
        from v4 import report_fallback as report

        a = mock_data()
        n = 32
        for seed in b.SEEDS:
            z = b.design("hs", seed, n)
            order = f.make_order(a, z)
            for arm in f.ARMS:
                cfg = dict(losses=b.bank.sha_array(f.roles(arm, z["assigned"])))
                self.assertEqual(
                    report.check_order("hs", seed, n, cfg, arm, order)["visits"], 2 * n
                )
                with self.assertRaises(AssertionError):
                    report.check_order("hs", seed, n, cfg, arm, order[:1])


@unittest.skipUnless(os.getenv("V4_TINY_NET") == "1", "optional local CPU model")
class Learn(unittest.TestCase):
    def test_grads(self):
        import torch

        p = torch.tensor([[0.0, 0, 0, 0], [0.0, 0, 0, 0]], requires_grad=True)
        for arm in ("x", "stopx", "winner", "list"):
            p.grad = None
            r = f.losses(
                arm, p, torch.zeros_like(p), torch.tensor([1, 3]), torch.ones_like(p)
            )
            r.sum().backward()
            grad = p.grad
            self.assertTrue((grad[:, 0] < 0).all())
            if arm == "list":
                self.assertTrue((grad.diff(dim=1) > 0).all())
            elif arm == "x":
                self.assertTrue(grad[0, 1] > 0 and grad[1, 3] > 0)
                self.assertTrue((grad[:, 2] == 0).all())
                torch.testing.assert_close(grad.sum(1), torch.zeros(2))
            else:
                self.assertTrue((grad[:, 1:] == 0).all())

    def test_end(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        import torch
        from copy import deepcopy

        a = mock_data()
        torch.manual_seed(27)
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            num_key_value_heads=2,
        )
        net = LlamaForCausalLM(cfg).eval()
        base, ev = f.measure(net, a, 0)
        self.assertLess(ev["anchor"]["max_doc"], 0.0001)
        z = b.design("hs", 149101, 32)
        order = f.make_order(a, z)
        info = []
        for arm in ("x", "y", "stopx", "list", "winner"):
            setting = dict(seed=149101, arm=arm)
            model, rec = f.train(
                deepcopy(net), a, setting, base, order, f.roles(arm, z["assigned"]), 0
            )
            out, score = f.measure(model, a, 0)
            info.append(rec)
            self.assertFalse(np.array_equal(out, base))
            with TemporaryDirectory() as d:
                root = Path(d)
                vv = f.write_scores(
                    root, out, dict(config=setting, fit=rec, eval=score)
                )
                pred, record, expected = f.read_scores(root, setting, len(base))
                self.assertEqual(vv, expected)
                np.testing.assert_array_equal(out, pred)
                with self.assertRaises(AssertionError):
                    f.read_scores(root, dict(setting, arm="bad"), len(base))
        self.assertEqual(len(set(v["initial"]["digest"] for v in info)), 1)
        self.assertEqual(len(set(v["final"]["digest"] for v in info)), 5)


if __name__ == "__main__":
    unittest.main()
