import os
import unittest
from types import SimpleNamespace

from v4 import two_data as d, two_run as run


def examples():
    # Include a first-token difference, a strict prefix terminated by EOS,
    # empty SQL, no difference, and a skipped example.
    texts = [
        ([5, 4, 3, 0], [6, 4, 0], 0),
        ([3, 1, 0], [3, 0], 1),
        ([0], [6, 0], 0),
        ([4, 0], [4, 0], None),
        ([2, 0], [5, 0], 0),
    ]
    display = [[[3, 2], [4]], [[5, 1, 1], [7, 6, 1, 2]]]
    return [(display, [a, b], k, i == 4) for i, (a, b, k) in enumerate(texts)]


class TwoOrders(unittest.TestCase):
    def test_donor_groups(self):
        strata = ["x", "y", "y", "x", "x", "z"]
        ids = list(range(len(strata)))
        j = d.rotation(ids, strata)
        self.assertEqual([strata[t] for t in j], strata)
        self.assertEqual([t == k for t, k in enumerate(j)], [False] * 5 + [True])
        self.assertEqual(sorted(j), ids)
        self.assertEqual(j, d.rotation(ids, strata))

    def test_batches(self):
        rows = examples()
        tasks = run.prepare(rows)
        sizes = run.schedule(tasks)
        self.assertEqual(sizes["prefix_logits"], 3 * 2 * 2)
        self.assertEqual(sizes["rows"], 16)
        for batch in tasks:
            for tag, i, k, seq, start, n, j, alt in batch:
                self.assertEqual(start + n, len(seq))
                p, body, cut, _ = rows[i]
                prompt = p[int(tag == "other")][k]
                self.assertEqual(seq[: len(prompt)], prompt)
                if tag == "other":
                    self.assertEqual(seq, prompt + body[0][:cut])
                    self.assertEqual(n, 1)
                elif tag == "real":
                    self.assertEqual(seq, prompt + body[0][:-1])
                else:
                    self.assertEqual(seq, prompt + body[1][:-1])
                    self.assertEqual(n, len(body[1]) - cut - 1)

    @unittest.skipUnless(os.environ.get("V4_TORCH_TEST"), "CPU Torch allocation only")
    def test_one_shared_decision_vs_independent_full_sequences(self):
        import torch

        torch.manual_seed(541)
        torch.set_num_threads(1)
        embedding = torch.nn.Embedding(10, 6)
        head = torch.nn.Linear(6, 10)

        def hidden(input_ids, **kwargs):
            x = embedding(input_ids).cumsum(dim=1)
            return SimpleNamespace(last_hidden_state=x)

        model = SimpleNamespace(device="cpu", model=hidden, lm_head=head)
        rows = examples()
        sizes, values = run.gather(model, SimpleNamespace(pad_token_id=9), rows)
        run.check_values(rows, values)
        self.assertEqual(values[3], [{}, {}])
        for (display, body, j, skip), record in zip(rows, values, strict=True):
            if skip or j is None:
                continue
            for k, view in enumerate(record):
                for offset, tag in enumerate(("real", "other")):
                    p = display[offset][k]
                    a, b = body
                    logits = head(hidden(torch.tensor([p + a[:j]])).last_hidden_state)[
                        0, -1
                    ]
                    u, v = view[tag][:2]
                    self.assertAlmostEqual(
                        u - v, float(logits[a[j]] - logits[b[j]]), places=5
                    )
                p = display[0][k]
                x, y, s, t, common, tail = view["real"]
                out = [common + s + tail, common + t + view.get("tail", [0])[0]]
                for want, target in zip(out, body, strict=True):
                    z = head(hidden(torch.tensor([p + target[:-1]])).last_hidden_state)[
                        0, len(p) - 1 :
                    ]
                    total = -torch.nn.functional.cross_entropy(
                        z, torch.tensor(target), reduction="sum"
                    )
                    self.assertAlmostEqual(float(total), want, places=5)


class TwoStatistics(unittest.TestCase):
    def test_both_histories_obey_opposite_slots_and_have_useful_content(self):
        from v4 import two_metrics as m
        import numpy as np

        n = 10
        x = np.zeros((2, 3, 4, 2, n))
        content = np.tile([1, -1], n // 2)
        ok = np.array([content == 1, content == -1], int)
        public = np.ones_like(ok)
        for i, s in enumerate([3, -3]):
            x[i, :, 0, 0] = content + s
            x[i, :, 0, 1] = content - s
            x[i, :, 1] = -content
        z = m.summary(
            x,
            ["F", "L"],
            ok,
            public,
            np.ones((n, 2)),
            np.ones(n, bool),
            np.arange(n),
            1500,
        )
        for k, v in {
            "gain": 50.0,
            "balanced": 50.0,
            "displaced": 100.0,
            "fixed_A": 50.0,
            "fixed_B": 50.0,
        }.items():
            self.assertEqual(z["tests"][k]["point"], v)
        self.assertTrue(z["recovered"])
        self.assertTrue(z["useful"])
        self.assertEqual(z["sets"]["all"]["by_arm"]["F"]["on_disagreement"], 100.0)
        self.assertEqual(z["sets"]["conflict"]["scores"]["separate"], 50.0)

    def test_one_class_and_no_public_conflicts(self):
        from v4 import two_metrics as m
        import numpy as np

        x = np.zeros((2, 1, 4, 2, 7))
        ok = np.zeros((2, 7), int)
        ok[1] = 1
        z = m.summary(
            x, ["F", "L"], ok, ok, np.ones((7, 2)), np.zeros(7, bool), np.arange(7), 200
        )
        self.assertIsNone(z["tests"]["balanced"])
        self.assertFalse(z["recovered"])
        self.assertEqual(z["sets"]["both_public"], dict(n=0))
        self.assertEqual(z["tests"]["fixed_A"]["point"], 0)
        self.assertEqual(z["sets"]["all"]["scores"]["even"], 50)
        self.assertEqual(z["sets"]["all"]["fallback"]["even"], 100)

    def test_disappearing_database_interval(self):
        from v4 import two_metrics as m
        import numpy as np

        a = m.Resample(np.arange(3), 3, 2000)
        masks = [np.array([1, 0, 0], bool), np.array([0, 1, 1], bool)]
        z = a.summary(np.full((3, 3), 0.5), masks, -0.5, 0.5)
        self.assertGreater(z["missing"], 300)
        self.assertEqual(z["simultaneous6"], [0.0, 50.0])
        self.assertFalse(z["passed"])

    def test_full_score_uses_common_prefix(self):
        from v4 import two_metrics as m
        import numpy as np

        measured = dict(real=[5, 3, -1, -3, -2, -2], other=[0, 1, -3, -2], tail=[-1.0])
        x = m.unpack([[measured, measured]], [[3, 4]])
        np.testing.assert_allclose(x[:, 0, 0], [2, -1, 1, -5 / 3 + 6 / 4])
