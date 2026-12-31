"""Run with ICE runtime, actual tokenizers, synthetic tasks and no test data."""

from types import SimpleNamespace
import sys
import torch
from transformers import AutoTokenizer
from tiebench import model_path
from v4 import award_train as t, award_screen as s
from v4.award_bank import clean
from v4.award_data import OUT


def losses():
    torch.manual_seed(11)
    emb = torch.nn.Embedding(24, 9)
    head = torch.nn.Linear(9, 24)

    def layer(input_ids, use_cache=False):
        return SimpleNamespace(last_hidden_state=emb(input_ids).cumsum(1))

    model = SimpleNamespace(
        base_model=SimpleNamespace(model=SimpleNamespace(model=layer, lm_head=head)),
        device="cpu",
    )
    mb = [
        t.row([6, 7], [3, 4], [2, 1, 4], [0.5, 1, 0]),
        t.row([3, 7, 2], None, [7, 8], [0, 0]),
    ]
    params = list(emb.parameters()) + list(head.parameters())
    for v in [0, 1]:
        for p in params:
            p.grad = None
        a, n = t.update(model, 0, mb, 5, v)
        loss = 0.0
        m = 0
        for p, q, y, mask in mb:
            z = q if v and q else p
            out = head(
                layer(torch.tensor([z + y])).last_hidden_state[0, len(z) - 1 : -1]
            )
            for score, label, w in zip(out, y, mask, strict=True):
                u = w if v else 1 - w
                loss -= score.log_softmax(0)[label] * u / 5
                m += u
        assert n == m and abs(a - float(loss)) < 2e-6
        for p, ref in zip(params, torch.autograd.grad(loss, params), strict=True):
            torch.testing.assert_close(p.grad, ref)
    assert clean(chr(96) * 3 + "python\nprint(10)\n" + chr(96) * 3) == "print(10)"


def bank():
    cs = [f"Compute 7+3. So the answer is \\boxed{{{x}}}." for x in (11, 10, 9, 10)]
    cs[3] = "The result is \\boxed{10}."
    sample = dict(
        stem="What is 7+3?",
        candidates=cs,
        k=4,
        pass_idxs=[1, 3],
        is_tie=True,
        jud_idx=3,
    )
    conflict = dict(sample, pass_idxs=[1], is_tie=False, candidates=cs[:3] + ["Zero"])
    return dict(train=[sample] * 4, conflicts=[conflict], traffic=[conflict])


def smoke(key):
    tok = AutoTokenizer.from_pretrained(model_path(key), local_files_only=True)
    a, e = s.compile_rows(tok, key, "logged", bank())
    b, f = s.compile_rows(tok, key, "full", bank())
    assert e == f and a[0][0] != b[0][0] and a[0][2] == b[0][2] and e[0] != e[1]
    print("render", key, len(a[0][0]), len(a[0][2]))


def gpu(key):
    def compile(tok):
        a, e = s.compile_rows(tok, key, "logged", bank())
        b, f = s.compile_rows(tok, key, "full", bank())
        rows = [
            t.row(i[0], j[0], i[2], [0.5] * len(i[2]))
            for i, j in zip(a, b, strict=True)
        ]
        return rows, e

    t.run(OUT / "smoke" / key, key, "smoke", 258100, {"synthetic": True}, compile, 8)


if __name__ == "__main__":
    losses()
    for key in s.KEYS:
        smoke(key)
    if len(sys.argv) > 1:
        gpu(sys.argv[1])
    print("passed")
