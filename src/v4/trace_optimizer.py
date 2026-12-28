"""One trace per question with an optional two-way soft target."""

import random
import math
import time

import numpy as np


def total_loss(logits, target, change):
    """Sum CE, optionally substitute one class distribution on one causal prefix."""
    import torch

    assert logits.shape[0] == len(target) and logits.ndim == 2
    loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    if change is None:
        return loss.sum()
    j, other, strength = change
    assert 0 <= j < len(loss)
    if other == -1:
        assert strength == 0
        return loss[:j].sum() + loss[j + 1 :].sum()
    assert 0 <= other < logits.shape[-1] and strength in (1, 2)
    # log Z cancels for a normalized mixture of two targets at this prefix.
    return loss.sum() + strength * 0.5 * (logits[j, target[j]] - logits[j, other])


def fit(model, tok, rows, proof, seed, weights):
    """Fit one epoch. Each row is (prompt IDs, target IDs, optional credit edit)."""
    from peft import LoraConfig, get_peft_model
    import torch

    start = time.monotonic()
    assert len(rows) == proof["steps"] * 16 and proof["batch"] == 16
    print("training", proof)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    model.train()
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules())
    initial = weights(model)
    base = model.base_model.model
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.0)
    losses = []
    steps = proof["steps"]
    warm = max(1, int(0.05 * steps))
    for index in range(steps):
        lr = 1e-4 * (
            (index + 1) / warm
            if index < warm
            else 0.55 + 0.45 * math.cos(math.pi * (index - warm) / (steps - warm))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0
        batch = rows[index * 16 : (index + 1) * 16]
        assert len(batch) == 16
        denominator = sum(len(t) for p, t, w in batch)
        for i in range(0, 16, 2):
            raw = batch[i : i + 2]
            mb = [(row[0], row[1]) for row in raw]
            width = max(len(p) + len(t) for p, t in mb)
            # No attention mask is needed. Padding is to the right, outside
            # every queried causal prefix. Only response positions get logits.
            xs = torch.tensor(
                [p + t + [tok.pad_token_id] * (width - len(p) - len(t)) for p, t in mb],
                device=model.device,
            )
            h = base.model(input_ids=xs, use_cache=False).last_hidden_state
            sub = 0
            for j, (p, t) in enumerate(mb):
                k = len(p)
                scores = base.lm_head(h[j, k - 1 : k + len(t) - 1]).float()
                sub = (
                    sub
                    + total_loss(scores, xs[j, k : k + len(t)], raw[j][2]) / denominator
                )
            sub.backward()
            total += sub.item()
            del xs, h, scores, sub
        assert math.isfinite(total)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(total)
        if (index + 1) % 30 == 0 or index + 1 == steps:
            print(
                "step",
                index + 1,
                "loss",
                np.mean(losses[-20:]),
                "elapsed",
                time.monotonic() - start,
            )
    model.eval()
    model.gradient_checkpointing_disable()
    model.base_model.model.disable_input_require_grads()
    final = weights(model)
    assert final != initial
    stats = dict(
        contract=proof,
        initial=initial,
        final=final,
        training_seconds=time.monotonic() - start,
        losses=losses,
    )
    return model, stats
