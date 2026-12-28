"""Blind rerun of forced-choice judgments with native, left-padded model calls."""

from collections import Counter
import argparse
import os
from time import monotonic
import numpy as np
from tiebench import git_head_sha, hx, load_json, save_json, sha256_file
from . import repeat_data as q, swap_score as s

SEED = 552309
CAP = dict(o37=14336, qwen3=16384, q314=13312, ms24=12288, gr8=14336, o332=10240)


def prepare(who, condition):
    raw, prior = q.read(who, condition)
    width = np.diff(raw["offset"])
    # One sequence for long documents. Smaller batches than the initial run.
    rank = np.argsort(width, kind="stable")
    start = len(rank)
    batches = []
    while start > 0:
        lim = max(1, min(18, CAP[who] // int(width[rank[start - 1]])))
        ids = rank[max(0, start - lim) : start].tolist()
        start -= len(ids)
        batches.append(ids)
    assert sorted(i for group in batches for i in group) == list(range(len(rank)))
    sample = np.random.default_rng(SEED).choice(len(rank), 32, replace=False).tolist()
    plan = dict(
        name=who,
        task=q.TASK,
        mode=condition,
        protocol=q.PROTOCOL,
        enrolled=sha256_file(q.manifest(who)),
        implementation=[
            sha256_file(v)
            for v in (
                __file__,
                q.__file__,
                s.__file__,
                q.ROOT / "src/v4/math_generate.py",
            )
        ],
        batches=len(batches),
        schedule=hx(batches),
        sample=hx(sample),
        limit=CAP[who],
        choices=prior["labels"],
        weights=hx(prior["weights"]),
        length=len(rank),
    )
    return raw, plan, q.JOBS / who / condition, batches, sample


def padded(x, ids, pad):
    offsets = x["offset"]
    lengths = np.diff(offsets)[ids]
    n = max(lengths)
    tokens = np.full((len(ids), n), pad, np.int64)
    mask = np.zeros_like(tokens)
    for r, i in enumerate(ids):
        tokens[r, -lengths[r] :] = x["tokens"][offsets[i] : offsets[i + 1]]
        mask[r, -lengths[r] :] = 1
    positions = np.maximum(mask.cumsum(1) - 1, 0)
    assert np.array_equal(positions[:, -1], lengths - 1)
    return tokens, mask, positions


def measure(model, tok, x, ids, plan):
    import torch

    tokens, mask, pos = [
        torch.as_tensor(v, device=model.device)
        for v in padded(x, ids, tok.pad_token_id)
    ]
    pred = model(
        input_ids=tokens,
        attention_mask=mask,
        position_ids=pos,
        use_cache=False,
        logits_to_keep=1,
    ).logits[:, -1, :]
    peak, vocab = pred.max(-1)
    y = (
        torch.column_stack((pred[:, plan["choices"]], peak, vocab.float()))
        .float()
        .cpu()
        .numpy()
    )
    assert np.isfinite(y).all()
    return y


def work(who, condition):
    import torch
    import transformers
    from .math_generate import load_model

    x, plan, folder, batches, sample = prepare(who, condition)
    out = folder / "complete.json"
    if out.is_file():
        assert load_json(out)["config"] == plan
        return
    torch.backends.cuda.enable_cudnn_sdp(False)
    model, tok = load_model(who)
    assert q.d.labels(tok) == plan["choices"]
    torch.cuda.reset_peak_memory_stats()
    t = monotonic()
    done = 0
    print(who, condition, "total", len(batches), len(x["tokens"]), flush=True)
    with torch.inference_mode():
        for file, groups, ids in s.chunks(folder, batches):
            if file.exists():
                s.opened(file, ids, plan)
            else:
                values = np.vstack([measure(model, tok, x, g, plan) for g in groups])
                s.save(file, ids, values, plan)
            done += len(ids)
            print("scored", done, round(monotonic() - t, 1), flush=True)
        f = folder / "anchors.npz"
        if not f.exists():
            y = np.vstack([s.score(model, tok, x, [i], plan, True) for i in sample])
            s.save(f, sample, y, plan)
    _, ok, meta, metrics = s.assemble(x, folder, plan, batches, sample)
    assert ok.all()
    save_json(
        out,
        dict(
            config=plan,
            head=git_head_sha(),
            metrics=metrics,
            job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(0),
            seconds=monotonic() - t,
            peak=torch.cuda.max_memory_allocated(),
            torch=str(torch.__version__),
            transformers=str(transformers.__version__),
            **meta,
        ),
    )
    print("complete", who, condition, done)


def destination(who, condition):
    return q.ROOTOUT / "checks" / f"{who}_{condition}.json"


def check(who, condition, writing=False):
    x, plan, folder, batches, sample = prepare(who, condition)
    out = folder / "complete.json"
    saved = load_json(out)
    assert saved["config"] == plan
    values, ok, meta, metrics = s.assemble(x, folder, plan, batches, sample)
    assert saved["metrics"] == metrics and all(saved[k] == v for k, v in meta.items())
    assert ok.all() and values.shape == (512, 5, 5, 2)
    # Reassemble score offsets and label directions directly from the stored logits.
    per = np.empty(plan["length"], dtype=np.float32)
    count = np.zeros(plan["length"], int)
    for f, groups, ids in s.chunks(folder, batches):
        with np.load(f, allow_pickle=False) as a:
            sel = a["doc"]
            per[sel] = a["values"][:, 0] - a["values"][:, 1]
            np.add.at(count, sel, 1)
        for group in groups:
            y, mask, pos = padded(x, group, -1)
            for j, i in enumerate(group):
                v = x["tokens"][x["offset"][i] : x["offset"][i + 1]]
                assert np.array_equal(y[j, mask[j] == 1], v)
                assert np.array_equal(pos[j, -len(v) :], np.arange(len(v)))
    assert (count == 1).all() and np.array_equal(values, per[x["ref"]])
    jobs = Counter(meta["jobs"])
    assert sum(jobs.values()) == len(per) + len(sample)
    info = dict(
        config=plan,
        completion_sha=sha256_file(out),
        metrics=metrics,
        anchors=meta["comparison"],
        chunks=hx(meta["files"]),
        jobs=dict(jobs),
        producer=saved["job"],
    )
    f = destination(who, condition)
    if writing and not f.exists():
        current = os.environ["SLURM_JOB_ID"]
        assert current not in jobs and current != saved["job"]
        save_json(f, dict(**info, verifier=current))
    r = load_json(f)
    other = r.pop("verifier")
    assert other != saved["job"] and other not in jobs and r == info
    print("verified", who, condition, sha256_file(f))
    return values, sha256_file(f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "check"))
    cli.add_argument("who", choices=q.d.PRIMARY)
    cli.add_argument("condition", choices=q.MODES)
    args = cli.parse_args()
    if args.action == "run":
        work(args.who, args.condition)
    else:
        check(args.who, args.condition, True)
