"""Frozen writer, fixed token and prefix, crossed competitor and display."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import torch
from tiebench import hx, sha256_file
from . import ROOT, RUN
from . import late_bank as bank
from . import derivation_data as d
from . import recognition_infer as inf
from .recognition_proposals import put

HOME = RUN / "late-choices/local"
PLAN = ROOT / "prereg/v4_late_local.md"
PARTS = 4
BATCH = 6


def panel():
    path = bank.pool.OUT / "support.json"
    meta = json.loads(path.read_bytes())
    assert meta["program"] == sha256_file(bank.__file__)
    assert meta["rows"] == sha256_file(bank.OUTPUT)
    rows = json.loads(bank.OUTPUT.read_bytes())
    matched = [r for r in rows if r["matched"]]
    data = matched if len(matched) >= 128 else rows
    assert len(data) >= 128 and len({r["id"] for r in data}) == len(data)
    return sorted(data, key=lambda r: hx(["local-late-1", r["id"]]))[:256]


def design(tok, key, r):
    seq = [tok.encode(x, add_special_tokens=False) for x in r["x"]]
    t = r["j"][key]
    a, b, c, e = seq
    assert t >= 8 and bank.divergence(a, b) == t
    assert all(bank.divergence(a, x) <= t - 2 and len(x) > t for x in (c, e))
    ratio = max(len(b), len(e)) / min(len(b), len(e))
    if r["matched"]:
        assert ratio <= 1.25
    cases = []
    for i in [1, 3]:
        for order in [[0, 2, i], [i, 2, 0]]:
            item = dict(stem=r["q"], k=3, candidates=[r["x"][j] for j in order])
            p = d.encode(tok, key, item, "original")
            assert len(p) + len(a) <= 8192
            cases.append(p)
    # An order reversal may not move the absolute input position of the answer.
    assert len(cases[0]) == len(cases[1]) and len(cases[2]) == len(cases[3])
    return cases, a, t, ratio


def config(key, part, rows):
    assert key in bank.KEYS and part in range(PARTS)
    return dict(
        source=sha256_file(Path(__file__)),
        template=sha256_file(d.__file__),
        plan=sha256_file(PLAN),
        model=sha256_file(ROOT / f"env/{key}.json"),
        support=sha256_file(bank.pool.OUT / "support.json"),
        input=hx(rows),
        key=key,
        part=part,
        parts=PARTS,
        batch=BATCH,
    )


@torch.inference_mode()
def measure(model, tok, cases):
    width = max(len(x) for x, _ in cases)
    ids = torch.tensor(
        [x + [tok.pad_token_id] * (width - len(x)) for x, _ in cases],
        device=model.device,
    )
    ix = torch.tensor([[len(x) - 2, len(x) - 1] for x, _ in cases], device=model.device)
    wanted = torch.tensor([target for _, target in cases], device=model.device)
    slots, inverse = torch.unique(ix, return_inverse=True)
    z = model(input_ids=ids, logits_to_keep=slots, use_cache=False).logits
    z = z[
        torch.arange(len(cases), device=model.device)[:, None], inverse.reshape(-1, 2)
    ].float()
    y = z.gather(-1, wanted.unsqueeze(-1)).squeeze(-1)
    loss = z.logsumexp(-1) - y
    other = z.scatter(-1, wanted.unsqueeze(-1), float("-inf")).logsumexp(-1)
    logodds = y - other
    assert (torch.nn.functional.softplus(-logodds) - loss).abs().max().item() < 0.0001
    assert torch.isfinite(logodds).all()
    return torch.stack([loss, logodds], dim=-1).tolist()


def run(key, part):
    inf.setup()
    rows = panel()[part::PARTS]
    cfg = config(key, part, rows)
    path = HOME / key / f"{part}.json"
    if path.exists():
        prev = json.loads(path.read_bytes())
        assert prev["cfg"] == cfg and prev["digest"] == hx(prev["records"])
        return
    model, tok = inf.load_model(key)
    work = []
    records = []
    for row in rows:
        prompts, target, t, ratio = design(tok, key, row)
        ix = len(records)
        records.append(
            dict(
                id=row["id"],
                t=t,
                ratio=ratio,
                width=[len(x) for x in prompts],
                scores=[None] * 4,
            )
        )
        for i, p in enumerate(prompts):
            work.append((ix, i, p + target[:t], target[t - 1 : t + 1]))
    work.sort(key=lambda v: len(v[2]))
    for start in range(0, len(work), BATCH):
        block = work[start : start + BATCH]
        values = measure(model, tok, [(x, y) for _, _, x, y in block])
        for (m, o, _, _), score in zip(block, values, strict=True):
            records[m]["scores"][o] = score
        if start % 90 == 0:
            print("completed", start + len(block), len(work))
    assert all(None not in x["scores"] for x in records)
    assert config(key, part, rows) == cfg
    put(
        path,
        dict(
            cfg=cfg,
            records=records,
            digest=hx(records),
            job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(),
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("key", choices=bank.KEYS)
    ap.add_argument("part", type=int, choices=range(PARTS))
    run(**vars(ap.parse_args()))
