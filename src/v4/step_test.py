"""Small independent tests of the vector implementation, including clipping."""

import math
import torch
from . import step_opt as s


def test_state():
    torch.manual_seed(358758)
    p = torch.nn.Parameter(torch.randn(3, 77))
    z = s.fresh(p.flatten().detach())
    opt = torch.optim.AdamW([p], lr=1e-4, weight_decay=0, foreach=False)
    for i in range(1, 41):
        lr = (0.6 + 0.4 * math.cos(i / 6)) * 1e-4
        opt.param_groups[0]["lr"] = lr
        p.grad = torch.randn_like(p) * [0, 0.00001, 1, 0.01][i % 4]
        g = s.clip(p.grad.flatten())
        copy = s.displacement(g, z["m"], z["v"], i, lr)
        move = s.displacement(g, z["m"], z["v"], i, lr, commit=True)
        torch.testing.assert_close(copy, move, rtol=0, atol=0)
        z["weights"] += move
        torch.nn.utils.clip_grad_norm_([p], 1.0)
        opt.step()
        torch.testing.assert_close(p.flatten(), z["weights"], rtol=1e-6, atol=2e-7)
        torch.testing.assert_close(
            opt.state[p]["exp_avg"].flatten(), z["m"], rtol=1e-6, atol=2e-8
        )
        torch.testing.assert_close(
            opt.state[p]["exp_avg_sq"].flatten(), z["v"], rtol=1e-6, atol=2e-8
        )


def test_schedules():
    torch.manual_seed(132)
    for criterion, stress in (("raw", True), ("full", False), ("full", True)):
        states = [s.fresh(torch.randn(1234)) for i in range(4)]
        failures = 0
        for t in range(1, 34):
            r = []
            for i, z in enumerate(states):
                b = torch.randn_like(z["weights"]) * 2 ** (i - 3)
                # The stress case takes a clipped gradient through zero while another
                # arm barely moves. Some roots are unrepresentable in FP32.
                h = (
                    (b * (-2) if i == 2 else torch.randn_like(b) * 0.05**i)
                    if stress
                    else torch.randn_like(b) * 0.7**i
                )
                if t == 4 and i == 1:
                    h.zero_()
                rec = s.current(z, b, h, t, 1e-4)
                r.append(rec)
            z = s.advance(states, r, criterion)
            failures += z["dropped"]
            f = "raw" if criterion == "raw" else "actual"
            vals = [row[f] for row in z["states"]]
            if t == 4 or z["dropped"]:
                assert max(vals) == 0
            else:
                assert min(vals) > 0 and max(vals) < min(vals) * 1.002
        if stress and criterion == "full":
            assert 0 < failures < 32, failures
        else:
            assert failures == 0, failures
        print(
            "optimizer",
            criterion,
            "extreme collinearity",
            stress,
            "omitted steps",
            failures,
        )


def test_separation():
    from types import SimpleNamespace

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = "cpu"
            self.first = torch.nn.Embedding(17, 13)
            self.lm_head = torch.nn.Linear(13, 17)
            self.base_model = SimpleNamespace(model=self)

        def model(self, input_ids, use_cache):
            return SimpleNamespace(last_hidden_state=self.first(input_ids).cumsum(1))

    torch.manual_seed(28739)
    model = Model()
    params = list(model.parameters())
    tok = SimpleNamespace(pad_token_id=0)
    rows = [
        (q, y, [])
        for y in [[8, 6, 10, 1], [8, 11, 16, 13, 1]]
        for q in [[4, 2], [5, 9, 3]]
    ]
    for key in (0, 1):
        for sign in (-1, 1):
            b, h, loss, c = s.gradient(model, params, tok, rows, [(1, 2)], key, sign)
            model.zero_grad()
            raw = 0
            for i, (p, t, _) in enumerate(rows):
                x = torch.tensor(p + t)
                logits = model.lm_head(model.first(x).cumsum(0)[len(p) - 1 : -1])
                ll = torch.nn.functional.cross_entropy(
                    logits, torch.tensor(t), reduction="none"
                )
                lm = torch.ones_like(ll)
                lm[key + 1] += sign * (0.63 if i in (0, 3) else -0.63)
                raw += (lm * ll).sum() / sum(len(tt) for _, tt, _ in rows)
            raw.backward()
            assert abs(float(raw.detach()) - loss - 0.63 * c) < 2e-6
            torch.testing.assert_close(
                b + 0.63 * h,
                torch.cat([p.grad.reshape(-1) for p in params]),
                rtol=1e-5,
                atol=1e-7,
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_state()
    test_separation()
    test_schedules()
    print(
        "Adam, four-way matching, zero gradient, clipping and paired-loss gradients verified"
    )
