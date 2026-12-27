"""Probe first response divergence under exact sums of unmerged LoRA updates."""

import argparse
import time

from tiebench import sha256_file, load_json, save_json, git_head_sha, hx
from .weight_design import (
    MODELS,
    DOMAINS,
    REPS,
    WEIGHTS,
    paths,
    panel,
    signs,
    batches,
    prepare,
    metadata,
)


class Intervene:
    def __init__(self, reader, folders):
        from .choice import load_reader
        from peft import PeftModel
        from peft.tuners.lora.layer import Linear

        backbone, self.tok = load_reader(reader)
        model = None
        for a, path in folders.items():
            if model is None:
                model = PeftModel.from_pretrained(
                    backbone, str(path), adapter_name="policy_" + a, is_trainable=False
                )
            else:
                model.load_adapter(str(path), adapter_name="policy_" + a, is_trainable=False)
        self.model = model.eval()
        self.layers = [(name, m) for name, m in model.named_modules() if isinstance(m, Linear)]
        assert len(self.layers) == 7 * backbone.config.num_hidden_layers
        self.scrambled = False
        for _, m in self.layers:
            assert set(m.lora_A) == set(m.lora_B) == {"policy_" + a for a in folders}
            assert not m.merged and not m.lora_variant and all(x == 2 for x in m.scaling.values())

    def scramble(self):
        import torch

        # Multiplication by the same diagonal sign matrix on the right of both
        # effective updates. Applying twice restores every parameter exactly.
        with torch.no_grad():
            for name, m in self.layers:
                x = m.lora_A["policy_x"].weight
                v = torch.tensor(signs(name, x.shape[1]), device=x.device, dtype=x.dtype)
                x.mul_(v)
                m.lora_A["policy_y"].weight.mul_(v)
        self.scrambled = not self.scrambled

    def select(self, rule):
        import torch

        if rule.startswith("scramble") != self.scrambled:
            self.scramble()
        scale = {"policy_" + k: v for k, v in WEIGHTS[rule].items()}
        self.model.base_model.set_adapter(list(scale), inference_mode=True)
        self.model.eval()
        for _, m in self.layers:
            assert list(m.active_adapters) == list(scale) and not m.disable_adapters and not m.merged
            for k, v in scale.items():
                m.set_scale(k, v)
                assert m.scaling[k] == 2 * v
        # Verify the actual wrapped forward on representative attention and MLP
        # modules against the algebra of the independent base and adapter maps.
        with torch.inference_mode():
            verified = {}
            for name, m in self.layers:
                family = name.split(".")[-1]
                if family in verified:
                    continue
                p = m.base_layer.weight
                x = torch.linspace(
                    -1.0, 1.0, 2 * p.shape[1], device=p.device, dtype=torch.float32
                ).reshape(2, -1)
                x = x.to(p.dtype)
                out = m(x)
                expected = m.base_layer(x)
                for key, v in scale.items():
                    a = m.lora_A[key].weight
                    b = m.lora_B[key].weight
                    assert a.dtype == b.dtype == torch.float32
                    expected = expected + ((x.float() @ a.T) @ b.T) * (v * 2.0)
                err = (out - expected.to(p.dtype)).abs().max().item()
                assert err == 0, (name, err)
                verified[family] = err
        assert len(verified) == 7
        return dict(
            scale={k: 2 * v for k, v in scale.items()},
            layers=len(self.layers),
            verified=verified,
            scrambled=self.scrambled,
        )


def measure(model, tok, rows):
    import torch

    out = [[None, None] for _ in rows]
    with torch.inference_mode():
        for j, group in enumerate(batches(rows)):
            prompt = [rows[i]["prompts"][s] for i, s in group]
            n = max(map(len, prompt))
            ids = torch.tensor(
                [q + [tok.pad_token_id] * (n - len(q)) for q in prompt], device=model.device
            )
            end = torch.tensor([len(q) - 1 for q in prompt], device=ids.device)
            idx = torch.arange(len(group), device=ids.device)
            target = torch.tensor([rows[i]["tokens"] for i, s in group], device=ids.device)
            logits = (
                model(input_ids=ids, logits_to_keep=end, use_cache=False).logits[idx, idx, :].float()
            )
            # Always store X and Y in the same order, including when displayed Y, X.
            proposed = logits.gather(1, target)
            winner = logits.argmax(1)
            vals = torch.cat(
                [proposed, logits.logsumexp(1, keepdim=True), logits.max(1, keepdim=True).values], 1
            )
            assert torch.isfinite(vals).all()
            for (i, s), scores, pick in zip(group, vals.tolist(), winner.tolist(), strict=True):
                assert out[i][s] is None
                out[i][s] = [scores, pick]
            if j % 50 == 0:
                print("probe batch", j)
    assert all(all(z is not None for z in x) for x in out)
    return out


def run(task, reader, rep):
    import torch

    root, dirs, cfg = paths(task, reader, rep)
    if (root / "complete.json").exists():
        raise FileExistsError(root)
    tic = time.monotonic()
    net = Intervene(reader, dirs)
    p = panel(task)
    rows, counts = prepare(net.tok, task, reader, p)
    info = dict(
        cfg=cfg, panel=p.hashes, counts=counts, items=metadata(rows), batches=hx(list(batches(rows)))
    )
    meta = root / "metadata.json"
    if meta.is_file():
        assert load_json(meta) == info
    else:
        save_json(meta, info)
    print("enrolled", counts, info["batches"])
    refs = {}
    for rule in WEIGHTS:
        path = root / (rule + ".json")
        if path.exists():
            prev = load_json(path)
            assert (
                prev["inputs"] == sha256_file(meta)
                and prev["rule"] == rule
                and len(prev["results"]) == len(rows)
            )
            refs[rule] = sha256_file(path)
            continue
        start = time.monotonic()
        applied = net.select(rule)
        results = measure(net.model, net.tok, rows)
        refs[rule] = save_json(
            path,
            dict(
                inputs=sha256_file(meta),
                rule=rule,
                edit=applied,
                results=results,
                seconds=time.monotonic() - start,
                head=git_head_sha(),
            ),
        )
        print(rule, round(time.monotonic() - start, 1), refs[rule])
    receipt = dict(
        inputs=sha256_file(meta),
        scores=refs,
        head=git_head_sha(),
        seconds=time.monotonic() - tic,
        device=torch.cuda.get_device_name(),
    )
    print("finished", save_json(root / "complete.json", receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=DOMAINS)
    parser.add_argument("reader", choices=MODELS)
    parser.add_argument("rep", type=int, choices=REPS)
    run(**vars(parser.parse_args()))
