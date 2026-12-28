"""First-letter grid with no answer key access. Score once, check from disk on CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import os
from time import monotonic
import numpy as np

from tiebench import git_head_sha, hx, load_json, save_json, sha256_file
from . import order_bench as o, order_inputs as d
from . import repeat_score, math_generate, edition_score

CAPS = dict(
    qwen3=16384,
    o37=16384,
    q314=14336,
    gr8=15360,
    ms24=12288,
    o332=10240,
    gemma412=8192,
    phi14=13312,
    q257=16384,
    q2514=14336,
)
SEED = 812723
CHUNK = 64


def done(who, part):
    return o.RESULTS / who / part / "complete.json"


def public(who, part):
    return o.BASE / "checks" / (d.identifier(who, part) + ".json")


def prepare(who, part):
    raw, base = d.read(who, part)
    lengths = np.diff(raw["offset"])
    index = np.argsort(-lengths, kind="stable")
    start = 0
    batches = []
    assert max(lengths) <= CAPS[who]
    while start < len(index):
        n = min(128, CAPS[who] // int(lengths[index[start]]))
        assert n >= 1
        group = index[start : start + n].tolist()
        batches.append(group)
        start += len(group)
    assert sorted(i for group in batches for i in group) == list(range(len(index)))
    sample = np.random.default_rng(SEED).choice(len(index), 48, replace=False).tolist()
    plan = dict(
        who=who,
        part=part,
        data=sha256_file(d.destination(who, part)),
        code_digests=[
            sha256_file(k)
            for k in (
                __file__,
                repeat_score.__file__,
                math_generate.__file__,
                edition_score.__file__,
            )
        ],
        schedule=hx(batches),
        batches=len(batches),
        anchors=hx(sample),
        cap=CAPS[who],
        chunk=CHUNK,
        letters=base["label_ids"],
        total=len(index),
        tokens=int(sum(lengths)),
    )
    return raw, plan, batches, sample


@contextmanager
def verified(who):
    """Use per-node scratch for two snapshots. Read all other snapshots in place."""
    if who in ("q257", "q2514"):
        with edition_score.staged(who) as p:
            yield p
        return
    path = d.path(who)
    info = load_json(d.pin(who))
    shards = {k: v for k, v in info["files"].items() if k.endswith(".safetensors")}
    assert shards and set(shards) == {f.name for f in path.glob("*.safetensors")}

    def confirm(k):
        file = path / k
        assert file.stat().st_size == shards[k]["bytes"]
        assert sha256_file(file) == shards[k]["sha256"], k

    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(confirm, shards))
    print("weight hashes verified", who, flush=True)
    yield path


def load_local(who, folder):
    if who not in ("q257", "q2514"):
        return math_generate.load_model(who)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        folder,
        device_map={"": 0},
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_safetensors=True,
    ).eval()
    return model, tok


def scores(model, tok, raw, indices, plan):
    import torch

    x, m, p = [
        torch.as_tensor(z, device=model.device)
        for z in repeat_score.padded(raw, indices, tok.pad_token_id)
    ]
    logits = (
        model(
            input_ids=x,
            attention_mask=m,
            position_ids=p,
            use_cache=False,
            logits_to_keep=1,
        )
        .logits[:, -1, :]
        .float()
    )
    peak, top = logits.max(-1)
    data = torch.column_stack(
        (logits[:, plan["letters"]], torch.logsumexp(logits, -1), peak, top.float())
    )
    return data.cpu().numpy()


def chunks(folder, batches):
    for i in range(0, len(batches), CHUNK):
        batch = batches[i : i + CHUNK]
        indices = sum(batch, [])
        yield folder / f"chunk{i:06d}.npz", batch, indices


def emit(path, ids, values, plan):
    assert not path.exists()
    p = path.with_suffix(f".{os.getpid()}.npz")
    np.savez(
        p,
        id=np.asarray(ids, np.int32),
        values=values,
        plan=np.array(hx(plan)),
        job=np.array(os.environ["SLURM_JOB_ID"]),
    )
    p.replace(path)


def read(path, ids, plan):
    with np.load(path, allow_pickle=False) as z:
        assert z["plan"].item() == hx(plan) and np.array_equal(z["id"], ids)
        y = z["values"]
        job = z["job"].item()
    assert y.shape == (len(ids), 8) and y.dtype == np.float32 and job.isdecimal()
    assert np.isfinite(y).all() and np.all(y[:, 5] >= y[:, 6] - 1e-5)
    assert np.all(y[:, 6] >= y[:, :5].max(axis=1)) and np.all(
        y[:, 7] == y[:, 7].astype(int)
    )
    return y, job


def assemble(who, part, plan, batches, sample):
    folder = done(who, part).parent
    a = np.empty((plan["total"], 8), np.float32)
    hits = np.zeros(plan["total"], int)
    jobs = set()
    for f, _, indices in chunks(folder, batches):
        x, job = read(f, indices, plan)
        jobs.add(job)
        a[indices] = x
        hits[indices] += 1
    assert np.all(hits == 1)
    other, job = read(folder / "anchors.npz", sample, plan)
    jobs.add(job)
    diff = np.abs(a[sample, :5] - other[:, :5])
    evidence = dict(
        rows=plan["total"],
        full=sha256(a.tobytes()).hexdigest(),
        extra=sha256(other.tobytes()).hexdigest(),
        jobs=sorted(jobs),
        anchors=len(sample),
        max_change=float(diff.max()),
        mean_change=float(diff.astype(float).mean()),
        top_change=int((a[sample, 7] != other[:, 7]).sum()),
    )
    return a, other, evidence


def work(who, parts):
    import torch
    import transformers

    start = monotonic()
    assert any(not done(who, p).is_file() for p in parts)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(SEED)
    with verified(who) as folder:
        model, tok = load_local(who, folder)
        for part in parts:
            if done(who, part).is_file():
                print("already scored", who, part, flush=True)
                continue
            raw, plan, groups, sample = prepare(who, part)
            out = done(who, part)
            out.parent.mkdir(parents=True, exist_ok=True)
            t = monotonic()
            print("starting", part, plan["tokens"], round(t - start, 2), flush=True)
            with torch.inference_mode():
                count = 0
                for f, batch, ids in chunks(out.parent, groups):
                    if not f.is_file():
                        y = np.vstack(
                            [scores(model, tok, raw, ix, plan) for ix in batch]
                        )
                        emit(f, ids, y, plan)
                    read(f, ids, plan)
                    count += len(ids)
                    print(
                        "completed", part, count, round(monotonic() - t, 2), flush=True
                    )
                spot = out.parent / "anchors.npz"
                if not spot.is_file():
                    y = np.vstack([scores(model, tok, raw, [j], plan) for j in sample])
                    emit(spot, sample, y, plan)
            _, _, summary = assemble(who, part, plan, groups, sample)
            result = dict(
                config=plan,
                summary=summary,
                commit=git_head_sha(),
                job=os.environ["SLURM_JOB_ID"],
                gpu=torch.cuda.get_device_name(0),
                peak=torch.cuda.max_memory_allocated(),
                seconds=monotonic() - t,
                elapsed=monotonic() - start,
                torch=str(torch.__version__),
                transformers=transformers.__version__,
            )
            save_json(out, result)
            print("verified", who, part, summary, flush=True)


def parse(y, labels, ids):
    k = labels[:, 0]
    columns = np.arange(5) < k[:, None]
    best = np.where(columns, y[:, :5], -np.inf)
    rank = np.argsort(-best, axis=1, kind="stable")
    top = rank[:, 0]
    ix = np.arange(len(k))
    gap = best[ix, top] - best[ix, rank[:, 1]]
    tied = gap == 0
    hit = top == labels[:, 1]
    free = np.any((np.array(ids)[None, :] == y[:, 7, None]) & columns, axis=1)
    mass = np.exp(best.astype(np.float64) - y[:, 5, None]).sum(1)
    assert np.isfinite(mass).all() and mass.max() < 1.0001 and np.all(gap >= 0)
    return dict(hit=hit, top=top, gap=gap, tie=tied, allowed=free, mass=mass)


def checked(who, part, inputs=False):
    raw, plan, batches, sample = prepare(who, part)
    record = load_json(done(who, part))
    assert record["config"] == plan
    y, spot, proof = assemble(who, part, plan, batches, sample)
    assert proof == record["summary"]
    if inputs:
        return plan, y, spot, sample
    return record


def grade(who, part):
    plan, y, spot, sample = checked(who, part, True)
    rows = o.select(part)
    assert o.details(rows) == load_json(o.INVENTORY)["sets"][part]["all"]
    labels, starts = o.indices(rows)
    scored = parse(y, labels, plan["letters"])
    extra = parse(spot, labels[sample], plan["letters"])
    reports = {}
    for task in o.tasks(part):
        mask = np.array([t == task for t, _, _ in rows])
        chosen = starts[mask]
        span = np.repeat(mask, np.diff(np.r_[starts, len(y)]))
        # Uniform over options within an item, then equal weight per item.
        count = np.diff(np.r_[starts, len(y)])
        average = np.add.reduceat(scored["hit"].astype(float), starts) / count
        reports[task] = dict(
            items=int(mask.sum()),
            draws=int(span.sum()),
            original=int(scored["hit"][chosen].sum()),
            mean=float(average[mask].mean()),
            tied=int(scored["tie"][span].sum()),
            letters=int(scored["allowed"][span].sum()),
            mass=float(scored["mass"][span].mean()),
            minimum=float(scored["mass"][span].min()),
        )
    check = load_json(done(who, part))
    result = dict(
        source=sha256_file(done(who, part)),
        measurement=check,
        by_task=reports,
        unpadded_choice_changes=int((extra["top"] != scored["top"][sample]).sum()),
        unpadded_grade_changes=int((extra["hit"] != scored["hit"][sample]).sum()),
        data=sha256_file(o.INVENTORY),
    )
    o.record(public(who, part), result, False)
    print(who, part, reports, flush=True)
    return scored


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "grade"))
    p.add_argument("who", choices=o.MODELS)
    p.add_argument("parts", nargs="+", choices=o.SPLITS)
    a = p.parse_args()
    if a.action == "run":
        work(a.who, a.parts)
    else:
        for part in a.parts:
            grade(a.who, part)
