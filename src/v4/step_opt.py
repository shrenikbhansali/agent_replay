"""Compare equal signed interventions on four matched optimization trajectories.

All diagnostics refer to the actual current optimizer state of each history.
The symmetric step is hypothetical. Only the selected step advances Adam.
"""

import math
import numpy as np


def clip(g):
    # torch.nn.utils.clip_grad_norm_(parameters, 1.0) on the flat FP32 vector.
    return g * (1 / (g.norm() + 1e-6)).clamp_max(1.0)


def displacement(g, m, v, step, lr, *, commit=False):
    """AdamW, beta=(.9,.999), zero weight decay, same epsilon as the parents."""
    if not commit:
        m, v = m.clone(), v.clone()
    m.lerp_(g, 0.1)
    v.mul_(0.999).addcmul_(g, g, value=0.001)
    denom = v.sqrt().div_(math.sqrt(1 - 0.999**step)).add_(1e-8)
    return m.div(denom).mul_(-lr / (1 - 0.9**step))


def current(state, ordinary, signed, step, lr):
    b = clip(ordinary)
    trial = displacement(b, state["m"], state["v"], step, lr)
    changed = displacement(clip(ordinary + signed), state["m"], state["v"], step, lr)
    return dict(
        b=ordinary,
        h=signed,
        ordinary=trial,
        step=step,
        lr=lr,
        full=float((changed - trial).norm()),
        raw=float(signed.norm()),
    )


def candidate(state, rec, strength):
    """Displacement with policy gradient, holding moments fixed."""
    g = clip(rec["b"].add(rec["h"], alpha=strength))
    return displacement(g, state["m"], state["v"], rec["step"], rec["lr"])


def solve(state, rec, target, criterion):
    if target == 0:
        return 0.0, 0.0
    full = rec[criterion]
    assert full >= target > 0
    if full == target:
        return 1.0, full
    if criterion == "raw":
        return target / full, target
    left, right = 0.0, 1.0
    best = (1.0, full)
    for _ in range(28):
        strength = (left + right) / 2
        proposed = candidate(state, rec, strength)
        val = float((proposed - rec["ordinary"]).norm())
        if abs(val - target) < abs(best[1] - target):
            best = (strength, val)
        if abs(val - target) < target * 0.0003:
            break
        if val > target:
            right = strength
        else:
            left = strength
    return best


def advance(states, records, criterion):
    import torch

    assert len(records) == len(states) == 4 and criterion in ("raw", "full")
    assert len({(z["step"], z["lr"]) for z in records}) == 1
    target = min(z[criterion] for z in records)
    assert np.isfinite(target) and target >= 0
    fits = [
        solve(s, r, target, criterion) for s, r in zip(states, records, strict=True)
    ]
    failed = bool(target > 0 and max(abs(v / target - 1) for _, v in fits) > 0.0008)
    diagnostics = []
    for state, rec, (c, _) in zip(states, records, fits, strict=True):
        if failed:
            c = 0.0
        b, h = rec["b"], rec["h"]
        shift = h * c
        q = clip(b + shift)
        update = displacement(
            q, state["m"], state["v"], rec["step"], rec["lr"], commit=True
        )
        diff = update - rec["ordinary"]
        state["weights"].add_(update)
        state["path"].add_(diff)
        state["sum"].add_(shift, alpha=rec["lr"])
        notes = dict(
            scale=c,
            unit=rec["raw"],
            full=rec["full"],
            b=float(b.norm()),
            inner=float(torch.dot(b, h)),
            raw=float(shift.norm()),
            clipped=float((q - clip(b)).norm()),
            actual=float(diff.norm()),
            step=float(update.norm()),
            uniform=float(rec["ordinary"].norm()),
        )
        match = notes["raw" if criterion == "raw" else "actual"]
        assert 0 <= c <= 1 and all(map(math.isfinite, notes.values()))
        if failed or target == 0:
            assert match == 0
        else:
            assert abs(match / target - 1) < 0.0009
        diagnostics.append(notes)
    return dict(target=target, dropped=failed, states=diagnostics)


def fresh(x):
    import torch

    return dict(
        weights=x.clone(), **{k: torch.zeros_like(x) for k in ("m", "v", "sum", "path")}
    )


def gradient(model, params, tok, batch, active, position, signed):
    """Separate unit-weight and signed gradients with exactly the old microbatches."""
    import torch

    den = sum(len(t) for p, t, w in batch)
    base = model.base_model.model
    for p in params:
        p.grad = None
    vector = None
    loss = 0.0
    contrast = 0.0
    for i in range(0, len(batch), 2):
        group = batch[i : i + 2]
        k = active[i // 4]
        changed = k is not None
        width = max(len(p) + len(t) for p, t, w in group)
        ids = torch.tensor(
            [
                p + t + [tok.pad_token_id] * (width - len(p) - len(t))
                for p, t, w in group
            ],
            device=model.device,
        )
        hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
        costs = []
        for row, (q, t, _) in enumerate(group):
            a = len(q)
            pred = base.lm_head(hidden[row, a - 1 : a + len(t) - 1]).float()
            costs.append(
                torch.nn.functional.cross_entropy(
                    pred, ids[row, a : a + len(t)], reduction="none"
                )
            )
        common = (costs[0].sum() + costs[1].sum()) / den
        loss += common.detach()
        if changed:
            j = k[position]
            term = (
                (costs[0][j] - costs[1][j]) * (signed if i % 4 == 0 else -signed) / den
            )
            contrast += term.detach()
            g = torch.autograd.grad(term, params, retain_graph=True)
            if vector is None:
                vector = torch.cat([t.reshape(-1) for t in g])
            else:
                start = 0
                for u in g:
                    vector[start : start + u.numel()].add_(u.reshape(-1))
                    start += u.numel()
            del term, g
        common.backward()
        del ids, hidden, costs, pred, common
    grad = torch.cat([p.grad.reshape(-1) for p in params])
    assert grad.dtype == torch.float32
    if vector is None:
        vector = torch.zeros_like(grad)
    assert vector.dtype == torch.float32 and vector.shape == grad.shape
    return grad, vector, float(loss), float(contrast)


def replace(params, x):
    import torch

    assert x.dtype == torch.float32
    with torch.no_grad():
        start = 0
        for p in params:
            assert p.dtype == torch.float32
            p.copy_(x[start : start + p.numel()].view_as(p))
            start += p.numel()
        assert start == x.numel()
