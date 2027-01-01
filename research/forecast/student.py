"""Paired *development* runs. No access to reserve. Store prompts, outputs and full loss receipts."""

from common import (
    D,
    R,
    draw,
    grade,
    get,
    encode,
    prompt,
    read,
    write,
    sha,
    infer,
    sources,
    key,
    normalize,
)
import argparse, os, random, json, time
from pathlib import Path


def schedule(w, collection, arm, seed, n):
    rows = collection["logs"]
    accepted = []
    for z in rows:
        r = z["data"]
        assert z["order"] == draw(w, r, "native") and z["prompt"] == prompt(
            w, r, z["order"]
        )
        if w == "A":
            assert z["target"] == z["order"][z["output"]["y"]]
            passed = z["target"] in r["pass_ids"]
        else:
            assert z["target"] == z["output"]["y"]
            passed = grade(r, z["target"])
        assert z["keep"] == passed
        if passed:
            accepted.append(z)
    assert len(accepted) >= n
    selected = accepted[:n]
    random.Random(seed).shuffle(selected)
    for z in selected:
        r = z["data"]
        order = z["order"]
        if arm == "redraw":
            order = draw(w, r, ["refresh", seed])
        if arm == "remove":
            assert w == "B"
            order = []
        if arm == "reverse":
            assert w == "A"
            order = order[::-1]
        y = z["target"]
        label = order.index(y) if w == "A" else y
        assert (order[label] == y and y in r["pass_ids"]) if w == "A" else grade(r, y)
        yield r, order, label, y


def view(w, r, k):
    if w == "B":
        return {"native": [0], "alternate": [1], "none": []}[k]
    order = list(range(len(r["c"])))
    if k == "native":
        return order
    passed = set(r["pass_ids"])
    if not passed or len(passed) == len(order):
        return order
    # Diagnostic only. Put all passing options ahead of or after distractors.
    return sorted(
        order, key=lambda i: (i not in passed) if k == "early" else (i in passed)
    )


def fit(model, tok, m, w, data, seed):
    import torch
    from peft import LoraConfig, get_peft_model
    from v4.choice import logits, digits, Example
    from torch.nn.functional import cross_entropy

    conf = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    torch.manual_seed(seed)
    random.seed(seed)
    model = get_peft_model(model, conf)
    trainable = [p for p in model.parameters() if p.requires_grad]

    def checksum():
        import hashlib

        h = hashlib.sha256()
        for t in trainable:
            h.update(t.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()

    init = checksum()
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0)
    ids = torch.tensor(digits(tok), device=model.device) if w == "A" else None
    stop = model.generation_config.eos_token_id or tok.eos_token_id
    stop = stop[0] if isinstance(stop, list) else stop
    manifest = []
    steps = []
    encoded = []
    batch = 8
    for r, a, target, y in data:
        x = encode(tok, m, w, r, a)
        ans = (
            [int(target)]
            if w == "A"
            else tok.encode(target, add_special_tokens=False) + [stop]
        )
        encoded.append((x, ans, len(a)))
        manifest.append(
            dict(
                id=r["id"],
                prompt=prompt(w, r, a),
                input_hash=sha(json.dumps(x).encode()),
                order=a,
                target=y,
                label=target,
                loss_units=len(ans),
            )
        )
    assert len(encoded) % batch == 0
    for start in range(0, len(encoded), batch):
        group = encoded[start : start + batch]
        denom = sum(len(a) for x, a, k in group)
        opt.zero_grad(set_to_none=True)
        lr = 1.0e-4 * min(1, (start / batch + 1) / 3)
        opt.param_groups[0]["lr"] = lr
        total = 0.0
        mb = 1 if w == "A" else 4
        for j in range(0, len(group), mb):
            part = group[j : j + mb]
            if w == "A":
                score = logits(
                    model, tok, [Example("", x, k, ()) for x, a, k in part], ids
                )
                y = torch.tensor([a[0] for x, a, k in part], device=model.device)
                loss = cross_entropy(score, y, reduction="sum") / denom
            else:
                # Match the project's trace_optimizer causal right padding. Avoid
                # backpropagating through fully masked left-padded rows.
                width = max(len(x) + len(y) for x, y, k in part)
                t = torch.tensor(
                    [
                        x + y + [tok.pad_token_id] * (width - len(x) - len(y))
                        for x, y, k in part
                    ],
                    device=model.device,
                )
                base = model.get_base_model()
                hidden = base.model(input_ids=t, use_cache=False).last_hidden_state
                targets = torch.tensor(
                    [v for x, y, k in part for v in y], device=model.device
                )
                h = torch.cat(
                    [
                        hidden[j, len(x) - 1 : len(x) - 1 + len(y)]
                        for j, (x, y, k) in enumerate(part)
                    ]
                )
                assert h.shape[0] == len(targets)
                loss = (
                    cross_entropy(base.lm_head(h).float(), targets, reduction="sum")
                    / denom
                )
            assert torch.isfinite(loss)
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
        opt.step()
        steps.append(dict(loss=total, norm=float(norm), lr=lr, units=denom))
        if len(steps) % 8 == 0:
            print("step", len(steps), steps[-1])
    assert checksum() != init
    model.gradient_checkpointing_disable()
    model.eval()
    return model, dict(initial=init, final=checksum(), steps=steps, rows=manifest)


def run(w, arm, seed, source, m="qwen3"):
    import torch
    from v4.choice import load_reader

    start = time.monotonic()
    job = os.environ["SLURM_JOB_ID"]
    assert arm in ("base", "keep", "redraw", "remove" if w == "B" else "reverse")
    assert m == "qwen3"
    prefix = D / f"pilot_{w}_{arm}_{seed}_{job}"
    f = D / f"collect_{w}_{source}.gz"
    tr = read(f)
    assert tr["config"]["w"] == w
    n = 256 if w == "A" else 512
    train = list(schedule(w, tr, arm, seed, n)) if arm != "base" else []
    test = get(w, "pilot")[: 256 if w == "A" else 384]
    cal = get(w, "cal")[:128]
    assert not {d["data"]["group"] for d in tr["logs"]} & {
        r["group"] for r in cal + test
    }
    assert not {r["group"] for r in cal} & {r["group"] for r in test}
    info = dict(
        job=job,
        stage="development",
        arm=arm,
        seed=seed,
        teacher=source,
        bank=sha(f.read_bytes()),
        workflow=w,
        model=m,
        code=sha(Path(__file__).read_bytes()),
        sources=sources(m),
        device=torch.cuda.get_device_name(),
    )
    model, tok = load_reader(m)
    if train:
        model, receipt = fit(model, tok, m, w, train, seed)
        info["steps"] = len(receipt["steps"])
        write(str(prefix) + ".training.gz", receipt)
        model.save_pretrained(str(prefix) + "_adapter", save_embedding_layers=False)
    info["fit_and_load_s"] = time.monotonic() - start
    print("ready", info["fit_and_load_s"])

    def evaluate(items):
        jobs = [(r, encode(tok, m, w, r, a)) for r, a in items]
        y = infer(model, tok, w, jobs)
        return [
            dict(
                id=r["id"],
                group=r["group"],
                order=a,
                output=d,
                passed=int(
                    a[d["y"]] in r["pass_ids"] if w == "A" else grade(r, d["y"])
                ),
                prompt=prompt(w, r, a),
            )
            for (r, a), d in zip(items, y, strict=True)
        ]

    result = {}
    for split, rows in [("cal", cal), ("pilot", test)]:
        for k in (
            ["native", "early", "late"] if w == "A" else ["native", "alternate", "none"]
        ):
            items = [(r, view(w, r, k)) for r in rows]
            z = evaluate(items)
            result[split + "_" + k] = z
            print(
                split,
                k,
                len(z),
                sum(v["passed"] for v in z),
                round(time.monotonic() - start, 1),
            )
            if split == "pilot" and k == "native":
                check = evaluate(items[:16])
                result["repeat"] = check
                info["changed"] = sum(
                    x["output"]["y"] != y["output"]["y"] for x, y in zip(check, z)
                )
    info["wall_s"] = time.monotonic() - start
    info["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
    write(str(prefix) + ".gz", dict(info=info, result=result))
    (R / (prefix.name + ".json")).write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n"
    )
    print("finished", info["wall_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("workflow", choices=["A", "B"])
    p.add_argument("arm")
    p.add_argument("seed", type=int)
    p.add_argument("source")
    args = p.parse_args()
    run(args.workflow, args.arm, args.seed, args.source)
