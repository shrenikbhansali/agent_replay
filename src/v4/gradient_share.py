"""Full-sample losses and signed mask gradients on a common adapter, no text export."""

import argparse
import os
import random
import time
import numpy as np
from tiebench import git_head_sha, load_json, save_json, sha256_file, hx
from . import REPORT, RUN, ROOT, token_design as td, name_run as nr

LOCK = "684908f02d82789871a3e9c9ad2c6e3ba16d667a861170a19779f503339e7eb3"
CONTRAST = ["first", "next", "later", "hard", "paired_first"]
REGIONS = [
    "single",
    "prefix",
    "first",
    "next",
    "later",
    "hard",
    "paired_first",
    "total",
]


def setup(mode, reader, seed):
    assert sha256_file(ROOT / "prereg/v4_gradient_share.md") == LOCK
    key = f"{mode}_{reader}_sym_{seed}"
    ref = REPORT / "token/checks" / (key + ".json")
    _, cfg = td.station(mode, reader, "sym", seed)
    archived = load_json(ref)
    assert archived["config"] == cfg
    folder = RUN / "signals" / key
    return folder, cfg, archived["train"], sha256_file(ref)


def fresh(model, seed):
    from peft import LoraConfig, get_peft_model
    import torch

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
    return model


def cols(group):
    p, a, _ = group[0]
    q, b, _ = group[3]
    assert group[1][:2] == (q, a) and group[2][:2] == (p, b) and p != q
    j = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    assert (j is None) == (a == b)
    k = (
        []
        if j is None
        else [i for i in range(j + 1, min(len(a), len(b))) if a[i] != b[i]]
    )
    return a, b, j, k


def objectives(base, tok, group, den, uid, old):
    import torch

    a, b, j, K = cols(group)
    results = []
    logits = []
    normalization = []
    for pair in (group[:2], group[2:]):
        width = max(len(p) + len(t) for p, t, w in pair)
        xs = torch.tensor(
            [
                p + t + [tok.pad_token_id] * (width - len(p) - len(t))
                for p, t, w in pair
            ],
            device=base.device,
        )
        h = base.model(input_ids=xs, use_cache=False).last_hidden_state
        for ix, (p, t, w) in enumerate(pair):
            left = len(p)
            scores = base.lm_head(h[ix, left - 1 : left + len(t) - 1]).float()
            lls = torch.nn.functional.cross_entropy(
                scores, xs[ix, left : left + len(t)], reduction="none"
            )
            results.append(lls)
            if j is not None:
                logits.append(scores[j, [a[j], b[j]]].detach())
                normalization.append(scores[j].detach().logsumexp(0))
        del h, xs, scores
    k = None
    if K:
        if old is None:
            value = sum(x.detach()[K] for x in results)
            k = K[int(value.argmax().item())]
        else:
            k = old[uid]
            assert k in K
    reg = {}
    effects = []
    m = min(map(len, results))
    for name in REGIONS:

        def extract(x):
            if name == "total" or (name == "single" and j is None):
                return x
            if j is not None:
                if name == "first" or (name == "paired_first" and k is not None):
                    return x[j : j + 1]
                if name == "prefix":
                    return x[:j]
                if name == "later":
                    return x[j + 1 :]
                if name == "next" and j + 1 < m:
                    return x[j + 1 : j + 2]
                if name == "hard" and k is not None:
                    return x[k : k + 1]
            return x[:0]

        parts = [extract(x) for x in results]
        cel = torch.stack([p.sum() for p in parts])
        signed = cel[0] - cel[1] - cel[2] + cel[3]
        n = sum(len(p) for p in parts)
        if name in CONTRAST[:-1]:
            effects.append(signed / den if n else None)
        reg[name] = [
            n,
            float(cel.detach().sum()),
            float(signed.detach()) if name in CONTRAST else 0.0,
        ]
    info = dict(unit=uid, den=den, j=j, k=k, m=m, regions=reg)
    if j is not None:
        # The two target lengths may change the numerical implementation, even at identical prefixes.
        delta = (logits[0][1] - logits[0][0]) - (logits[1][1] - logits[1][0])
        err = reg["first"][2] - float(delta)
        z = max(
            float((normalization[i] - normalization[i + 2]).abs()) for i in range(2)
        )
        diff = max(float((logits[i] - logits[i + 2]).abs().max()) for i in range(2))
        assert abs(err) <= 2 * (diff + z) + 1e-4
        info.update(logit=float(delta), error=err, normalizer=z, score=diff)
    return effects, info


def measure(model, tok, rows, point, old):
    import torch

    model.train()
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules())
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    num = sum(p.numel() for p in params)
    print(point, num, "adapter parameters", flush=True)
    device = model.device
    totals = torch.zeros((2, len(CONTRAST), num), device=device, dtype=torch.float32)
    steps = []
    items = []
    hit = 0
    start = time.monotonic()
    for step in range(len(rows) // 8):
        raw = rows[step * 8 : step * 8 + 8]
        den = sum(len(t) for p, t, w in raw)
        sums = None
        for u in range(2):
            group = raw[u * 4 : u * 4 + 4]
            _, _, j, _ = cols(group)
            with torch.set_grad_enabled(j is not None):
                effects, info = objectives(
                    model.base_model.model, tok, group, den, 2 * step + u, old
                )
            if j is not None:
                active = [i for i, x in enumerate(effects) if x is not None]
                grads = torch.zeros_like(totals[0])
                for index in active:
                    param_grad = torch.autograd.grad(
                        effects[index], params, retain_graph=(index != active[-1])
                    )
                    torch.cat([z.flatten() for z in param_grad], out=grads[index])
                    del param_grad
                if info["k"] is not None:
                    grads[-1].copy_(grads[0])
                totals[hit % 2] += grads
                info["gram"] = (grads @ grads.T).cpu().double().tolist()
                if sums is None:
                    sums = grads.clone()
                else:
                    sums += grads
                hit += 1
                del grads
            items.append(info)
            del effects
        if sums is not None:
            steps.append([step, (sums @ sums.T).cpu().double().tolist()])
            del sums
        if step % 25 == 0 or step + 1 == len(rows) // 8:
            print(
                step + 1,
                "batches",
                hit,
                "ties",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    flat = totals.reshape(-1, num)
    return dict(
        items=items,
        steps=steps,
        halves=(flat @ flat.T).cpu().double().tolist(),
        nparam=num,
        elapsed=time.monotonic() - start,
    )


def run(mode, reader, seed, point):
    from .math_generate import load_model
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder, cfg, ref, digest = setup(mode, reader, seed)
    path = folder / (point + ".json")
    if path.exists():
        assert load_json(path)["protocol"] == LOCK
        print("present", path)
        return
    model, tok = load_model(reader)
    rows, contract = td.training(cfg, tok)
    assert contract == ref["contract"]
    old = None
    if point == "initial":
        model = fresh(model, seed)
        initial = nr.weights(model)
    else:
        initialdata = load_json(folder / "initial.json")
        assert initialdata["source"] == digest
        old = [z["k"] for z in initialdata["measurement"]["items"]]
        model, stats = nr.fit(model, tok, cfg, td)
        initial = stats["initial"]
    assert initial == ref["initial"]
    checkpoint = nr.weights(model)
    rec = measure(model, tok, rows, point, old)
    assert checkpoint == nr.weights(model)
    data = dict(
        config=cfg,
        job=os.environ["SLURM_JOB_ID"],
        protocol=LOCK,
        program=sha256_file(__file__),
        head=git_head_sha(),
        source=digest,
        initial=initial,
        checkpoint=checkpoint,
        archive_equal=checkpoint == ref[point],
        measurement=rec,
        point=point,
        gpu=torch.cuda.get_device_name(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        contract=hx(contract),
    )
    save_json(path, data)
    print("recorded", folder.name, point, rec["elapsed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=td.SPLITS)
    p.add_argument("reader", choices=td.READERS)
    p.add_argument("point", choices=["initial", "final"])
    p.add_argument("--seed", type=int, default=142701, choices=td.SEEDS)
    run(**vars(p.parse_args()))
