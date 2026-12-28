"""One frozen A/B decision per joint comparison. Cache each token input exactly once."""

import argparse
from collections import Counter
import os
import time

import numpy as np
from tiebench import sha256_file, load_json, save_json, hx, git_head_sha
from . import ROOT
from . import swap_data as d

BUDGET = dict(
    o37=16384,
    qwen3=20480,
    q314=17408,
    gr8=16384,
    o332=10240,
    ms24=16384,
    q257=16384,
    gemma412=8192,
)
CHUNK = 72


def layout(name, task, x, meta):
    pos = x["offset"]
    lengths = np.diff(pos)
    order = np.argsort(lengths, kind="stable")[::-1]
    batches = []
    i = 0
    while i < len(order):
        count = max(1, min(32, BUDGET[name] // int(lengths[order[i]])))
        group = order[i : i + count]
        batches.append(group.tolist())
        i += len(group)
    assert sorted(k for row in batches for k in row) == list(range(len(order)))
    sample = (
        np.random.default_rng(552309)
        .choice(len(order), size=min(len(order), 32), replace=False)
        .tolist()
    )
    plan = dict(
        name=name,
        task=task,
        inputs=sha256_file(d.lock(name)),
        scoring=sha256_file(__file__),
        code=sha256_file(ROOT / "src/v4/math_generate.py"),
        parser=sha256_file(d.__file__),
        batches=len(batches),
        schedule=hx(batches),
        extra=hx(sample),
        anchors=len(sample),
        cap=BUDGET[name],
        length=len(order),
        choices=meta["labels"],
        model=hx(meta["weights"]),
    )
    return d.OUTPUT / name / task, batches, plan, sample


def published(plan):
    """Use an explicit checksum name in public JSON. Keep raw chunk hashes intact."""
    d = plan.copy()
    d["model_loader_sha"] = d.pop("code")
    return d


def pad(x, indices, pad_token):
    pos = x["offset"]
    lengths = np.diff(pos)[indices]
    buf = np.full((len(lengths), lengths.max()), pad_token, np.int64)
    for j, i in enumerate(indices):
        buf[j, : lengths[j]] = x["tokens"][pos[i] : pos[i + 1]]
    return buf, lengths


def score(model, tok, x, indices, plan, native=False):
    import torch

    ids, nt = pad(x, indices, tok.pad_token_id)
    name = plan["name"]
    a = torch.as_tensor(ids, device=model.device)
    if native:
        assert len(indices) == 1 and a.numel() == nt[0]
        raw = model(
            input_ids=a,
            attention_mask=torch.ones_like(a),
            use_cache=False,
            logits_to_keep=1,
        ).logits
        logits = raw[:, -1, :]
    else:
        # Right pads lie strictly outside every queried causal prefix.
        hidden = model.model(input_ids=a, use_cache=False).last_hidden_state
        ends = hidden[
            torch.arange(len(indices), device=model.device),
            torch.as_tensor(nt - 1, device=model.device),
        ]
        logits = model.lm_head(ends)
        if name == "gr8":
            logits = logits / model.config.logits_scaling
        assert (
            name != "gemma412"
        )  # custom unified output would need its own tested path
    assert logits.ndim == 2 and len(logits) == len(indices)
    best, token = logits.max(-1)
    vals = torch.column_stack((logits[:, plan["choices"]], best, token.float()))
    result = vals.float().cpu().numpy()
    assert np.isfinite(result).all()
    return result


def save(f, indices, a, plan):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.npz")
    assert not f.exists()
    np.savez(
        tmp,
        values=a,
        doc=np.array(indices, np.int32),
        plan=np.array(hx(plan)),
        job=np.array(os.environ["SLURM_JOB_ID"]),
    )
    tmp.replace(f)


def opened(f, indices, plan):
    with np.load(f, allow_pickle=False) as data:
        assert data["plan"].item() == hx(plan) and np.array_equal(data["doc"], indices)
        rows = data["values"]
        job = data["job"].item()
    assert (
        rows.shape == (len(indices), 4) and rows.dtype == np.float32 and job.isdecimal()
    )
    assert np.isfinite(rows).all() and np.all(rows[:, 2] >= rows[:, :2].max(-1))
    assert np.equal(rows[:, 3].astype(int), rows[:, 3]).all()
    return rows, job


def chunks(folder, batches):
    for j in range(0, len(batches), CHUNK):
        b = batches[j : j + CHUNK]
        yield folder / f"part_{j:06d}.npz", b, [idx for group in b for idx in group]


def assemble(x, folder, plan, batches, sample):
    data = np.full((plan["length"], 4), np.nan, np.float32)
    files = {}
    jobs = Counter()
    for f, _, idx in chunks(folder, batches):
        a, job = opened(f, idx, plan)
        jobs[job] += len(idx)
        data[idx] = a
        files[f.name] = sha256_file(f)
    assert np.isfinite(data).all()
    f = folder / "anchors.npz"
    native, job = opened(f, sample, plan)
    files[f.name] = sha256_file(f)
    jobs[job] += len(sample)

    def compliance(y):
        return int(np.isin(y[:, 3], plan["choices"]).sum())

    def delta(y):
        return y[..., 0] - y[..., 1]

    diff = delta(data[sample]) - delta(native)
    meta = dict(
        files=files,
        jobs=dict(jobs),
        comparison=dict(
            n=len(sample),
            max=float(np.abs(diff).max()),
            mae=float(np.abs(diff).mean()),
            sign_changes=int(
                (np.sign(delta(data[sample])) != np.sign(delta(native))).sum()
            ),
            native_compliant=compliance(native),
            batched_compliant=compliance(data[sample]),
        ),
    )
    idx = x["ref"]
    ok = (idx >= 0).all(axis=(1, 2, 3))
    got = idx[ok]
    s = data[got]
    values = delta(s)
    assert len(values) and values.ndim == 4 and values.shape[-1] == 2
    # Positive if model chooses slot A. Last axis 0 means preferred in A.
    c = np.sign(values) * np.array([1, -1])
    metrics = dict(
        total=len(data),
        compliant=compliance(data),
        occurrences=int(got.size),
        observed=compliance(s.reshape(-1, 4)),
        complete=int(ok.sum()),
        missed=int((~ok).sum()),
        ties=int((c == 0).sum()),
        preferred=int((c == 1).sum()),
        a=int((values > 0).sum()),
        strict_consistent=int((c[..., 0] * c[..., 1] > 0).sum()),
        inputs=int(np.diff(x["offset"])[got].sum()),
    )
    return values, ok, meta, metrics


def work(name, tasks):
    import torch
    import transformers
    from .math_generate import load_model

    assert len(tasks) == len(set(tasks)) and name != "gemma412"
    torch.backends.cuda.enable_cudnn_sdp(False)
    model, tok = load_model(name)
    for task in tasks:
        x, info = d.load(name, task)
        folder, batches, plan, sample = layout(name, task, x, info)
        assert d.labels(tok) == plan["choices"]
        file = folder / "complete.json"
        if file.exists():
            assert load_json(file)["config"] == published(plan)
            print("already scored", task, name)
            continue
        print("start", name, task, len(batches), plan["length"], flush=True)
        start = time.monotonic()
        used = 0
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for f, b, idx in chunks(folder, batches):
                if f.exists():
                    opened(f, idx, plan)
                    continue
                scores = np.vstack([score(model, tok, x, g, plan) for g in b])
                save(f, idx, scores, plan)
                used += len(idx)
                print(
                    "scored",
                    name,
                    task,
                    used,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            f = folder / "anchors.npz"
            if not f.exists():
                values = np.vstack(
                    [score(model, tok, x, [i], plan, True) for i in sample]
                )
                save(f, sample, values, plan)
        _, _, meta, metrics = assemble(x, folder, plan, batches, sample)
        summary = dict(
            config=published(plan),
            head=git_head_sha(),
            metrics=metrics,
            gpu=torch.cuda.get_device_name(0),
            seconds=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
            job=os.environ["SLURM_JOB_ID"],
            torch=str(torch.__version__),
            transformers=str(transformers.__version__),
            **meta,
        )
        print("done", name, task, metrics, meta["comparison"], flush=True)
        save_json(file, summary)


def check(name, task, writing=False):
    x, info = d.load(name, task)
    folder, batches, plan, sample = layout(name, task, x, info)
    file = folder / "complete.json"
    record = load_json(file)
    if "postprocess" in record:
        from .swap_finish import original

        plan = original(plan, record)
    elif record["config"]["scoring"] != plan["scoring"]:
        from .swap_finish import PREVIOUS_READER

        plan = dict(plan, scoring=PREVIOUS_READER)
    assert record["config"] == published(plan)
    values, ok, meta, metrics = assemble(x, folder, plan, batches, sample)
    assert record["metrics"] == metrics and all(record[k] == v for k, v in meta.items())
    result = dict(
        config=published(plan),
        summary=metrics,
        producer=record["job"],
        sources=record["jobs"],
        runtime=dict(
            gpu=record["gpu"],
            seconds=record["seconds"],
            peak=record["peak"],
            torch=record["torch"],
            transformers=record["transformers"],
        ),
        completion_sha=sha256_file(file),
        comparison=record["comparison"],
        logits=hx(
            [
                sha256_file(d.source(name, task)),
                sha256_file(d.lock(name)),
                meta["files"],
            ]
        ),
    )
    if "postprocess" in record:
        result["postprocess"] = record["postprocess"]
    f = d.VISIBLE / "checks" / (name + "_" + task + ".json")
    if writing and not f.exists():
        current = os.environ["SLURM_JOB_ID"]
        assert current not in record["jobs"] and current != record["job"]
        save_json(f, dict(**result, verifier=current))
        print(name, task, "verified", metrics["complete"], meta["comparison"])
    loaded = load_json(f)
    verifier = loaded.pop("verifier")
    assert (
        loaded == result
        and verifier not in record["jobs"]
        and verifier != record["job"]
        and verifier != record.get("postprocess", {}).get("job")
    )
    return values, ok, sha256_file(f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "check"))
    cli.add_argument("name", choices=d.SUBJECTS)
    cli.add_argument("tasks", nargs="+", choices=d.TASKS)
    q = cli.parse_args()
    if q.action == "run":
        work(q.name, q.tasks)
    else:
        for t in q.tasks:
            check(q.name, t, True)
