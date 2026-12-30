"""Four presentations, two suffix scores, no gold answers."""

import argparse
import json
import os
from pathlib import Path
import torch

from tiebench import hx, sha256_file
from . import recognition_infer as inf
from . import recognition_public_score as s
from .recognition_score import BATCH
from .recognition_proposals import put


HOME = s.HOME / "choice"
PARTS = 2


@torch.inference_mode()
def evaluate(model, tok, texts):
    # D0 likelihood, exposing also the logits at the first generated token.
    pairs = [inf.encode_options(tok, t, ("1", "2")) for t in texts]
    assert all(
        len(a) == len(b) == 2 and a[0] != b[0] and a[1] == b[1] for _, (a, b) in pairs
    )
    size = len(texts)
    seqs = [(p, t) for p, two in pairs for t in two]
    width = max(len(p) + 1 for p, _ in seqs)
    if width + 1 > 8192:
        raise ValueError("choice context")
    ids = torch.tensor(
        [p + t[:1] + [tok.pad_token_id] * (width - 1 - len(p)) for p, t in seqs],
        device=model.device,
    )
    loc = torch.tensor([[len(p) - 1, len(p)] for p, t in seqs], device=model.device)
    slots, idx = torch.unique(loc, return_inverse=True)
    z = model(input_ids=ids, logits_to_keep=slots, use_cache=False).logits
    z = z[torch.arange(2 * size, device=model.device)[:, None], idx.view(-1, 2)].float()
    choices = torch.tensor([t for p, t in seqs], device=model.device)
    prob = z.log_softmax(-1).gather(-1, choices.unsqueeze(-1)).squeeze(-1)
    assert torch.isfinite(prob).all()
    prob = prob.view(size, 2, 2)
    lead = z[::2, 0, :]
    names = choices[:, 0].reshape(size, 2)
    vals = lead.gather(1, names)
    gap = vals[:, 0] - vals[:, 1]
    top = lead.argmax(-1)
    action = (top == names[:, 0]).float() - (top == names[:, 1]).float()
    full = prob.sum(-1)
    eos = full[:, 0] - full[:, 1]
    return torch.stack([eos, gap, action], dim=1).tolist()


def tasks(shard):
    assert shard in range(PARTS)
    rows = []
    for r in s.panel()[shard::PARTS]:
        x = r["solutions"]
        for mode in range(4):
            i = mode % 2
            message = inf.teacher(r["q"], x[i], x[1 - i], mode >= 2)
            rows.append(([r["id"], mode], message))
    return sorted(rows, key=lambda y: len(y[1][0]["content"]))


def config(key, shard, rows):
    return dict(
        source=sha256_file(Path(__file__)),
        inference=sha256_file(inf.__file__),
        model=sha256_file(s.ROOT / f"env/{key}.json"),
        items=hx(rows),
        panel=sha256_file(s.WORK / "manifest.json"),
        key=key,
        shard=shard,
        parts=PARTS,
        batch=BATCH[key],
    )


def run(key, shard):
    inf.setup()
    rows = tasks(shard)
    cfg = config(key, shard, rows)
    path = HOME / key / f"{shard}.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        assert old["cfg"] == cfg and old["digest"] == hx(old["scores"])
        return
    model, tok = inf.load_model(key)
    prompts = [inf.render(tok, key, m) for _, m in rows]
    assert all(m[0]["content"] in t for t, (_, m) in zip(prompts, rows, strict=True))
    results = []
    batch = cfg["batch"]
    for i in range(0, len(rows), batch):
        texts = prompts[i : i + batch]
        values = evaluate(model, tok, texts)
        if i == 0:
            check = inf.score(model, tok, texts)
            delta = max(
                abs(a[0] - (b[0] - b[1])) for a, b in zip(values, check, strict=True)
            )
            print("D0 likelihood replication", delta)
            assert delta < 0.001
        results.extend(
            [
                [u, j, *v]
                for ((u, j), _), v in zip(rows[i : i + batch], values, strict=True)
            ]
        )
        if (i // batch) % 50 == 0:
            print("completed", len(results), "/", len(rows), flush=True)
    put(
        path,
        dict(
            cfg=cfg,
            scores=results,
            digest=hx(results),
            job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=list(BATCH))
    ap.add_argument("shard", type=int, choices=range(PARTS))
    run(**vars(ap.parse_args()))
