"""Measure the two local decisions and the probabilities of four complete replies."""

from argparse import ArgumentParser
from itertools import product
import os
from time import monotonic
import numpy as np

from tiebench import load_json, save_json, git_head_sha, model_path, sha256_file, hx
from . import tree_data as d, name_run as trainer, math_generate as base

BUDGET = 22600
MAX = 36
MAX_PROJECTION = 192
CHECK_SEED = 161722


def prepare(rows):
    # Preserve the two bodies and both headings in a common batch per display.
    group = []
    for i, z in enumerate(rows):
        for f, p in enumerate(z["x"]):
            group.append((len(p) + 2 + max(map(len, z["b"])), i, f))
    group.sort(key=lambda r: -r[0])
    jobs = []
    j = 0
    while j < len(group):
        width = group[j][0]
        take = max(1, min(MAX // 4, BUDGET // (4 * width)))
        jobs.append(
            [
                (i, f, h, b)
                for _, i, f in group[j : j + take]
                for h, b in product(range(2), repeat=2)
            ]
        )
        j += take
    assert sorted(r for batch in jobs for r in batch) == list(
        product(range(len(rows)), range(2), range(2), range(2))
    )
    return jobs


def spec(rows, key):
    i, f, h, b = key
    x = rows[i]
    prefix = x["x"][f]
    target = x["h"][h] + x["b"][b]
    j = x["j"]
    if j is None:
        assert x["b"][0] == x["b"][1]
        j = 0
    head = [r[0] for r in x["h"]]
    body = [r[j] for r in x["b"]]
    assert target[0] == head[h] and target[2 + j] == body[b]
    assert x["b"][0][:j] == x["b"][1][:j]
    return prefix + target[:-1], target, 2 + j, head, body


def gather(model, tok, rows, keys, native):
    import torch

    records = [spec(rows, key) for key in keys]
    longest = max(len(x[0]) for x in records)
    padded = [x + [tok.pad_token_id] * (longest - len(x)) for x, *_ in records]
    ids = torch.tensor(padded, device=model.device)
    if native:
        assert len(keys) == 1
        logits = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=len(records[0][1]),
        ).logits[0]
        parts = [logits]
    else:
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        parts = [
            hidden[k, len(x) - len(y) : len(x)] for k, (x, y, *_) in enumerate(records)
        ]
    target = []
    alternatives = []
    for x, y, j, head, body in records:
        target.extend(y)
        alt = [[v, v] for v in y]
        alt[0] = head
        alt[j] = body
        alternatives.extend(alt)
    columns = torch.tensor(
        np.column_stack([target, alternatives]), device=model.device, dtype=torch.long
    )
    samples = []
    offset = 0
    for section in torch.cat(parts).split(MAX_PROJECTION):
        stop = offset + len(section)
        scores = (section if native else model.lm_head(section)).float()
        logprobs = scores.log_softmax(-1)
        values = logprobs.gather(1, columns[offset:stop])
        samples.append(torch.column_stack([values, logprobs.amax(-1)]))
        offset = stop
    assert offset == len(target)
    a = torch.cat(samples).double().cpu().numpy()
    out = []
    start = 0
    for (x, y, j, head, body), key in zip(records, keys, strict=True):
        i, f, h, b = key
        v = a[start : start + len(y)]
        start += len(y)
        assert v[0, 0] == v[0, 1 + h] and v[j, 0] == v[j, 1 + b]
        # 0 total, 1 deterministic path from tag to fork, 2 rest after fork,
        # 3:6 heading log probabilities and vocabulary max, 6:9 likewise at j.
        out.append(
            [v[:, 0].sum(), v[1:j, 0].sum(), v[j + 1 :, 0].sum(), *v[0, 1:], *v[j, 1:]]
        )
    return np.asarray(out)


def validate(rows, x):
    assert x.shape == (len(rows), 2, 2, 2, 9) and np.isfinite(x).all()
    assert np.max(x) <= 1e-6
    for h, b in product(range(2), repeat=2):
        v = x[:, :, h, b]
        assert np.allclose(
            v[..., 0],
            v[..., 1] + v[..., 2] + v[..., 3 + h] + v[..., 6 + b],
            rtol=0,
            atol=1.0e-8,
        )
    for j in [3, 6]:
        assert np.all(x[..., j : j + 2] <= x[..., j + 2 : j + 3])
        ok = np.exp(x[..., j : j + 2]).sum(-1)
        if j == 6:
            ok = ok[[r["j"] is not None for r in rows]]
        assert ok.max() < 1.0001
    # Duplicating the same prompt within a batch should give the same prefix
    # scores. Log the discrepancy. Use one canonical prefix per tree node.
    identical = np.asarray([r["j"] is None for r in rows], bool)
    spread = np.abs(x[..., 3:6] - x[:, :, :1, :1, 3:6])
    diff = np.abs(x[..., 6:9] - x[:, :, :, :1, 6:9])
    return dict(
        n=len(rows),
        identical=int(identical.sum()),
        max_head=float(spread.max()),
        max_program=float(diff.max()),
        max_shared=float(np.abs(x[..., 1] - x[:, :, :, :1, 1]).max()),
    )


def plan(rows):
    jobs = prepare(rows)
    audit = np.random.default_rng(CHECK_SEED).choice(
        len(rows), size=min(4, len(rows)), replace=False
    )
    anchors = list(product(map(int, audit), range(2), range(2), range(2)))
    return jobs, anchors


def evaluate(model, tok, rows):
    import torch

    jobs, anchors = plan(rows)
    t = monotonic()
    vals = np.full((len(rows), 2, 2, 2, 9), np.nan)
    with torch.inference_mode():
        for j, keys in enumerate(jobs):
            v = gather(model, tok, rows, keys, False)
            for row, y in zip(keys, v, strict=True):
                vals[row] = y
            if j % 50 == 0 or j + 1 == len(jobs):
                print(
                    "batches",
                    j + 1,
                    len(jobs),
                    "elapsed",
                    round(monotonic() - t, 2),
                    flush=True,
                )
        native = np.concatenate([gather(model, tok, rows, [k], True) for k in anchors])
    return vals, native


def inspect(rows, values, native):
    jobs, anchors = plan(rows)
    checks = validate(rows, values)
    old = np.stack([values[k] for k in anchors])
    assert native.shape == old.shape and np.isfinite(native).all()
    stats = {}
    for label, j in (("heading", 3), ("program", 6)):
        a, b = [y[:, j] - y[:, j + 1] for y in (old, native)]
        e = np.abs(a - b)
        stats[label] = dict(
            mae=float(e.mean()),
            maximum=float(e.max()),
            changed=int((np.sign(a) != np.sign(b)).sum()),
        )
    diff = np.abs(native[:, 0] - old[:, 0])
    stats.update(n=len(anchors), ll_mae=float(diff.mean()), ll_max=float(diff.max()))
    return dict(
        schedule=hx(jobs),
        batches=len(jobs),
        sample=hx(anchors),
        native=stats,
        alignment=checks,
    )


def contract(mode, reader, arm, seed):
    study, cfg = d.cfg(mode, reader, arm, seed)
    folder = d.LIVE / cfg["original"]
    cfg.update(
        driver=sha256_file(__file__),
        builder=sha256_file(d.__file__),
        trainer=sha256_file(trainer.__file__),
        loader=sha256_file(base.__file__),
        enrollment=sha256_file(d.card(mode, reader)),
    )
    return folder, study, cfg


def run(mode, reader, arm, seed):
    import torch
    import transformers

    folder, study, cfg = contract(mode, reader, arm, seed)
    f = folder / "complete.json"
    if f.exists():
        assert load_json(f)["config"] == cfg
        return
    folder.mkdir(exist_ok=True, parents=True)
    job = os.environ["SLURM_JOB_ID"]
    torch.backends.cuda.enable_cudnn_sdp(False)
    model, tok = base.load_model(reader)
    model, fit = trainer.fit(model, tok, cfg["base"], study)
    model = model.merge_and_unload().eval()
    assert model.dtype == torch.bfloat16 and all(
        torch.isfinite(p).all() for p in model.parameters()
    )
    result = {}
    for task, rows in d.checked(cfg, tok):
        t = monotonic()
        print("start", task, len(rows), flush=True)
        values, native = evaluate(model, tok, rows)
        info = inspect(rows, values, native)
        file = folder / f"{task}_{job}.npz"
        np.savez_compressed(file, values=values, native=native)
        result[task] = dict(
            measured=info, sha256=sha256_file(file), seconds=monotonic() - t
        )
        print("complete", task, info["alignment"], info["native"], flush=True)
    save_json(
        f,
        dict(
            config=cfg,
            job=job,
            train=fit,
            tasks=result,
            head=git_head_sha(),
            peak=torch.cuda.max_memory_allocated(),
            device=torch.cuda.get_device_name(),
            transformers=str(transformers.__version__),
            torch=str(torch.__version__),
        ),
    )


def read(folder, task, record):
    entry = record["tasks"][task]
    f = folder / f"{task}_{record['job']}.npz"
    assert sha256_file(f) == entry["sha256"]
    with np.load(f, allow_pickle=False) as a:
        return a["values"], a["native"]


def destination(mode, reader, arm, seed):
    return d.VISIBLE / "checks" / f"{mode}_{reader}_{arm}_{seed}.json"


def check(mode, reader, arm, seed):
    from transformers import AutoTokenizer

    folder, study, cfg = contract(mode, reader, arm, seed)
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    f = folder / "complete.json"
    record = load_json(f)
    assert record["config"] == cfg and record["job"] != os.environ["SLURM_JOB_ID"]
    fit = record["train"]
    _, proof = study.training(cfg["base"], tok)
    assert fit["initial"] != fit["final"] and fit["contract"] == proof
    assert np.isfinite(fit["losses"]).all()
    original = load_json(study.station(mode, reader, arm, seed)[0] / "complete.json")
    previous = original["train"]
    assert fit["initial"] == previous["initial"] and previous["contract"] == proof
    data = {}
    for task, rows in d.checked(cfg, tok):
        values, native = read(folder, task, record)
        check = inspect(rows, values, native)
        assert record["tasks"][task]["measured"] == check
        for row in rows:
            for side, h, b in product(range(2), repeat=3):
                z = spec([row], (0, side, h, b))
                full = row["x"][side] + row["h"][h] + row["b"][b]
                assert z[0] + [z[1][-1]] == full and z[1] == full[len(row["x"][side]) :]
                assert (
                    z[2]
                    == next(
                        (
                            j
                            for j, (a, y) in enumerate(zip(row["b"][0], row["b"][1]))
                            if a != y
                        ),
                        0,
                    )
                    + 2
                )
        data[task] = check
    doc = dict(
        config=cfg,
        tasks=data,
        trained={k: fit[k] for k in ("initial", "final")},
        prior_match=previous["final"] == fit["final"],
        source=sha256_file(f),
        producer=record["job"],
    )
    target = destination(mode, reader, arm, seed)
    if not target.exists():
        save_json(target, dict(**doc, verifier=os.environ["SLURM_JOB_ID"]))
    back = load_json(target)
    assert back.pop("verifier") != doc["producer"] and back == doc
    print("verified", target.name, sha256_file(target))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "check"))
    cli.add_argument("mode", choices=d.hd.SPLITS)
    cli.add_argument("reader", choices=d.hd.READERS)
    cli.add_argument("arm", choices=d.ARMS)
    cli.add_argument("seed", type=int)
    a = cli.parse_args()
    (run if a.action == "run" else check)(a.mode, a.reader, a.arm, a.seed)
