"""Evaluate two choices at the same prefix under both presentation orders."""

import argparse
import math
import os
import time

from tiebench import (
    assert_privacy_clean,
    git_head_sha,
    load_json,
    save_json,
    sha256_file,
    model_path,
)
from . import name_run, single_pass
from . import two_data as d
from .math_generate import load_model

BUDGET = 32500
MAX_BATCH = 48


def prepare(rows):
    """Assign each prompt, target and measurement to exactly one forward pass.

    The answer for solver A supplies both logits at j and all probabilities
    through j in full sequence scores. Only the part strictly after the
    decision is evaluated separately for solver B.
    """
    batches = []
    records = []
    for i, (display, body, j, too_long) in enumerate(rows):
        if too_long or j is None:
            continue
        a, b = body
        assert a[:j] == b[:j] and a[j] != b[j]
        for k in (0, 1):
            p = display[0][k]
            q = display[1][k]
            # tag, question, order, input, begin predicting, #predictions, local j, alternative
            records.append(("real", i, k, p + a[:-1], len(p) - 1, len(a), j, b[j]))
            if j + 1 < len(b):
                records.append(
                    ("tail", i, k, p + b[:-1], len(p) + j, len(b) - j - 1, -1, -1)
                )
            records.append(("other", i, k, q + a[:j], len(q) + j - 1, 1, 0, b[j]))
    records.sort(key=lambda r: -len(r[3]))
    n = 0
    while n < len(records):
        count = max(1, min(MAX_BATCH, BUDGET // len(records[n][3])))
        batches.append(records[n : n + count])
        n += count
    return batches


def schedule(batches):
    return dict(
        batches=len(batches),
        rows=sum(map(len, batches)),
        input_tokens=sum(len(x[3]) for specs in batches for x in specs),
        padded_tokens=sum(
            len(specs) * max(len(x[3]) for x in specs) for specs in batches
        ),
        answer_logits=sum(x[5] for specs in batches for x in specs),
        prefix_logits=sum(x[0] != "tail" for specs in batches for x in specs),
    )


def score_batch(model, tok, rows, records):
    import torch

    width = max(len(x[3]) for x in records)
    padded = [x[3] + [tok.pad_token_id] * (width - len(x[3])) for x in records]
    # Right padding is strictly later than any measured position.
    xs = torch.tensor(padded, device=model.device)
    h = model.model(input_ids=xs, use_cache=False).last_hidden_state
    src = []
    target = []
    alternative = []
    for pos, (tag, i, k, p, start, n, j, other) in enumerate(records):
        assert start >= 0 and start + n == len(p)
        a, b = rows[i][1]
        sub = a if tag == "real" else b[-n:] if tag == "tail" else [a[rows[i][2]]]
        assert len(sub) == n
        src.append(h[pos, start : start + n])
        target += sub
        alternative += [other] * n if tag != "tail" else sub
    inputs = torch.cat(src)
    ids = torch.tensor([target, alternative], device=h.device).T
    vals = []
    for offset in range(0, len(target), 512):
        raw = model.lm_head(inputs[offset : offset + 512]).float()
        chosen = raw.gather(1, ids[offset : offset + 512])
        vals.append(torch.cat([chosen, chosen - raw.logsumexp(1, keepdim=True)], dim=1))
        del raw
    numbers = torch.cat(vals).cpu().numpy()
    out = []
    offset = 0
    for tag, i, k, _, start, n, j, other in records:
        part = numbers[offset : offset + n].astype(float)
        offset += n
        if tag == "tail":
            v = [float(part[:, 2].sum())]
        else:
            v = [float(w) for w in part[j]]
            if tag == "real":
                v.extend([float(part[:j, 2].sum()), float(part[j + 1 :, 2].sum())])
        assert all(map(math.isfinite, v))
        out.append(v)
    assert offset == len(numbers)
    return out


def gather(model, tok, rows):
    import torch

    batches = prepare(rows)
    start = time.monotonic()
    values = [[{}, {}] for _ in rows]
    stats = schedule(batches)
    print("plan", stats)
    with torch.inference_mode():
        for step, records in enumerate(batches, 1):
            outputs = score_batch(model, tok, rows, records)
            for (tag, i, k, *_), val in zip(records, outputs, strict=True):
                assert tag not in values[i][k]
                values[i][k][tag] = val
            if step in (1, len(batches)) or step % 50 == 0:
                print(
                    "scored",
                    step,
                    len(batches),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    return stats, values


def check_values(rows, vals):
    """Reconstruct slice locations and check both token and sequence scores."""
    for (_, body, j, too_long), views in zip(rows, vals, strict=True):
        assert len(views) == 2
        for entry in views:
            if j is None or too_long:
                assert entry == {}
                continue
            a, b = body
            assert a[:j] == b[:j] and a[j] != b[j]
            has_tail = len(b) > j + 1
            assert set(entry) == (
                {"real", "other", "tail"} if has_tail else {"real", "other"}
            )
            assert len(entry["real"]) == 6 and len(entry["other"]) == 4
            for k in ("real", "other"):
                x, y, u, v, *rest = entry[k]
                assert all(map(math.isfinite, entry[k]))
                assert abs((x - y) - (u - v)) < 1e-4 and max(u, v, *rest) <= 1e-5
                assert math.exp(u) + math.exp(v) <= 1 + 1e-5
            prior, finish = entry["real"][-2:]
            assert (j or prior == 0) and (len(a) > j + 1 or finish == 0)
            if has_tail:
                assert (
                    len(entry["tail"]) == 1
                    and math.isfinite(entry["tail"][0])
                    and entry["tail"][0] <= 0
                )


def contract(mode, reader, arm, seed, panel):
    assert sha256_file(d.ROOT / "prereg/v4_two_orders.md") == d.LOCK
    folder, cfg, design, previous, orig = d.configuration(
        mode, reader, arm, seed, panel
    )
    held = load_json(d.enrollment(mode, reader, panel))
    assert held["protocol"] == cfg["protocol"] and held["identity"] == cfg["identity"]
    assert held["digests"] == [
        sha256_file(f)
        for f in (d.__file__, d.base.__file__, d.logged.__file__, d.plan.__file__)
    ]
    cfg["code_digests"] = [
        sha256_file(f) for f in (__file__, name_run.__file__, single_pass.__file__)
    ]
    assert_privacy_clean(cfg)
    return folder, cfg, design, previous, orig, held


def run(mode, reader, arm, seed, panel):
    import torch
    import transformers

    job = os.environ["SLURM_JOB_ID"]
    folder, cfg, design, previous, orig, held = contract(mode, reader, arm, seed, panel)
    if (folder / "complete.json").exists():
        assert load_json(folder / "complete.json")["config"] == cfg
        return
    model, tok = load_model(reader)
    stats = None
    if arm != "base":
        fit = single_pass.fit if design == d.logged else name_run.fit
        model, stats = fit(model, tok, orig, design)
        model = model.merge_and_unload()
        assert all(torch.isfinite(p).all() for p in model.parameters())
    assert model.dtype == torch.bfloat16
    model.eval()
    tasks = {}
    for task in d.SPLITS[mode]:
        data, provenance = d.dataset(mode, task, reader, panel, tok)
        assert provenance == held["tasks"][task]
        start = time.monotonic()
        batches, vals = gather(model, tok, data)
        check_values(data, vals)
        sha = save_json(folder / f"{task}_{job}.json", vals, privacy_check=False)
        tasks[task] = dict(raw=sha, schedule=batches, seconds=time.monotonic() - start)
    saved = dict(
        config=cfg,
        train=stats,
        job=job,
        head=git_head_sha(),
        tasks=tasks,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        device=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
    )
    save_json(folder / "complete.json", saved)
    print("done", job)


def check(mode, reader, arm, seed, panel, write):
    from transformers import AutoTokenizer

    folder, cfg, design, prev, orig, held = contract(mode, reader, arm, seed, panel)
    rec = load_json(folder / "complete.json")
    path = d.HOME / "checks" / (folder.name + ".json")
    assert rec["config"] == cfg and rec["job"].isdecimal()
    assert rec["job"] != os.environ.get("SLURM_JOB_ID")
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    stats = rec["train"]
    if arm != "base":
        _, proof = design.training(orig, tok)
        assert stats["contract"] == proof
        assert len(stats["losses"]) == proof["steps"] and all(
            math.isfinite(x) for x in stats["losses"]
        )
        assert stats["initial"] != stats["final"]
        if (prev / "checked.json").exists():
            prior = load_json(prev / "complete.json")["train"]
            assert prior["contract"] == proof and prior["initial"] == stats["initial"]
        train = {k: v for k, v in stats.items() if k != "losses"}
    else:
        assert stats is None
        train = None
    for task in d.SPLITS[mode]:
        data, provenance = d.dataset(mode, task, reader, panel, tok)
        assert provenance == held["tasks"][task]
        raw = folder / f"{task}_{rec['job']}.json"
        assert sha256_file(raw) == rec["tasks"][task]["raw"]
        vals = load_json(raw)
        check_values(data, vals)
        assert schedule(prepare(data)) == rec["tasks"][task]["schedule"]
    proof = dict(
        config=cfg,
        job=rec["job"],
        tasks=rec["tasks"],
        train=train,
        commit=rec["head"],
        device=rec["device"],
        peak=rec["peak"],
        verified=True,
        record=sha256_file(folder / "complete.json"),
    )
    if write:
        save_json(path, proof)
    assert load_json(path) == proof
    print("checked", folder.name, sha256_file(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "check", "read"))
    p.add_argument("mode", choices=d.SPLITS)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("arm", choices=d.ARMS)
    p.add_argument("seed", type=int)
    p.add_argument("panel", choices=d.PANEL)
    z = vars(p.parse_args())
    op = z.pop("op")
    if op == "run":
        run(**z)
    else:
        check(**z, write=op == "check")
