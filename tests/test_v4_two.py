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
