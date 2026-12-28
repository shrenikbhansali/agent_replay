"""Two randomized negative assignments and matched alternative objectives.

Do not persist checkpoint weights. Each experiment is a single independent
fit with all evaluation scores and the digests of both adapter states saved.
"""

import argparse
import os
import time
import numpy as np

from tiebench import hx, git_head_sha, load_json, save_json, sha256_file
from . import fallback_data as b, uf_network as nn, uf_dpo as base

ARMS = ("x", "y", "stopx", "stopy", "list", "winner")
METHODS = {
    "main": ("x", "y"),
    "stop": ("stopx", "stopy"),
    "list": ("list",),
    "winner": ("winner",),
}
BATCH = 32
CAP = 8192


def folder(task, reader, arm=None, seed=None):
    if arm is None:
        assert seed is None
        k = "ref"
    else:
        assert arm in ARMS and seed in b.SEEDS
        k = f"{arm}_{seed}"
    return b.HOME / task / reader / k


def make_order(a, draw):
    lengths = np.diff(a["offset"]).reshape(-1, 4).max(1)
    return [
        list(nn.batches(block.tolist(), lengths, CAP, card=6, cost=4))
        for block in draw["steps"]
    ]


def roles(arm, z):
    if arm in ("x", "stopx"):
        return np.where(z == 1, 1, 3)
    if arm in ("y", "stopy"):
        return np.where(z == 1, 3, 1)
    assert arm in ("list", "winner")
    return np.zeros(len(z), int)


def cfg(task, reader, arm, seed, rec, a, ref=None):
    packet = dict(
        task=task,
        reader=reader,
        arm=arm,
        seed=seed,
        cohort=sha256_file(b.lock(task)),
        ref=ref,
        learner=sha256_file(nn.__file__),
        environment=sha256_file(base.__file__),
        protocol=b.PRE,
        source=sha256_file(__file__),
        rate=nn.RATE,
        beta=nn.BETA,
        batch=BATCH,
        cap=CAP,
        cudnn_sdp=False,
    )
    if arm is not None:
        n = rec["stats"]["train"]
        draw = b.design(task, seed, n)
        assert rec["design"][str(seed)] == b.schedule(draw)
        order = make_order(a, draw)
        target = roles(arm, draw["assigned"])
        assert len(order) == 2 * n // BATCH
        for group, ids in zip(order, draw["steps"], strict=True):
            assert sorted(sum(group, [])) == sorted(ids)
        packet.update(
            physical=hx(order),
            losses=b.bank.sha_array(target),
            schedule=b.schedule(draw),
        )
        return packet, order, target
    assert ref is None and seed is None
    return packet, None, None


def losses(arm, p, ref, neg, length):
    """Inputs in descending grade order after all four independent forward passes."""
    import torch
    import torch.nn.functional as F

    assert p.shape == ref.shape == length.shape == (len(neg), 4)
    if arm == "winner":
        return -p[:, 0] / length[:, 0]
    gain = p - ref
    if arm == "list":
        a, c = torch.triu_indices(4, 4, offset=1, device=p.device)
        return F.softplus(nn.BETA * (gain[:, c] - gain[:, a])).mean(1)
    assert arm in ("x", "y", "stopx", "stopy")
    bottom = gain.gather(1, neg[:, None]).squeeze(1)
    if arm.startswith("stop"):
        bottom = bottom.detach()
    return F.softplus(nn.BETA * (bottom - gain[:, 0]))


def update(model, opt, a, ref, steps, labels, arm, rate, pad):
    import torch

    for entry in opt.param_groups:
        entry["lr"] = rate
    opt.zero_grad(set_to_none=True)
    total = 0
    assert sum(map(len, steps)) == BATCH
    length = np.diff(a["offset"]) - a["q"]
    for g in steps:
        ids = np.arange(4)[None, :] + 4 * np.array(g)[:, None]
        p = nn.lp(model, a, ids.reshape(-1), pad).reshape(-1, 4)
        to = lambda x: torch.as_tensor(x, device=p.device)
        index = to(a["read"][g])
        pos = ids[np.arange(len(ids))[:, None], a["read"][g]]
        lp = p.gather(1, index)
        obj = losses(arm, lp, to(ref[pos]).to(lp.dtype), to(labels[g]), to(length[pos]))
        loss = obj.sum() / BATCH
        loss.backward()
        total = total + loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1, error_if_nonfinite=True
    )
    opt.step()
    return total.item(), norm.item()


def train(net, a, packet, ref, order, target, pad):
    start = time.monotonic()
    policy = nn.adapt(net, packet["seed"])
    init = nn.weights(policy)
    opt = nn.optimizer(policy)
    loss, norm = [], []
    for i, steps in enumerate(order):
        y, z = update(
            policy, opt, a, ref, steps, target, packet["arm"], nn.lr(i, len(order)), pad
        )
        assert np.isfinite(y) and np.isfinite(z)
        loss.append(y)
        norm.append(z)
        if i < 2 or (i + 1) % 8 == 0:
            print(
                "step",
                i + 1,
                len(order),
                "mean loss",
                round(float(np.mean(loss[-8:])), 4),
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    info = dict(
        initial=init,
        final=nn.weights(policy),
        steps=len(order),
        seconds=time.monotonic() - start,
        loss=loss,
        norm=norm,
    )
    assert info["final"]["digest"] != init["digest"]
    policy.gradient_checkpointing_disable()
    return policy.eval(), info


def anchor(model, a, i):
    """Plain full forward and gathered logits in original document order, no padding."""
    import torch

    with torch.inference_mode():
        v = a["tokens"][a["offset"][i] : a["offset"][i + 1]].tolist()
        x = torch.tensor([v], device=next(model.parameters()).device)
        logits = model(input_ids=x, use_cache=False).logits
        j = int(a["q"][i])
        y = torch.log_softmax(logits[0, j - 1 : -1].float(), -1)
        return float(y.gather(1, x[0, j:, None]).double().sum().item())


def measure(model, a, pad):
    started = time.monotonic()
    length = np.diff(a["offset"])
    out = np.full(len(length), np.nan)
    # Grade and exposure arrays are not read by the evaluation code.
    batches = list(nn.batches(range(len(length)), length, nn.EVAL_CAP))
    import torch

    with torch.inference_mode():
        for j, ids in enumerate(batches):
            assert np.isnan(out[ids]).all()
            out[ids] = nn.lp(model, a, ids, pad).double().cpu().numpy()
            if (j + 1) % 128 == 0:
                print("eval", j + 1, len(batches), flush=True)
    assert np.isfinite(out).all() and (out <= 0).all()
    ix = np.argsort(length, kind="stable")[
        np.linspace(0, len(length) - 1, 16).astype(int)
    ]
    ref = np.array([anchor(model, a, i) for i in ix])
    gap = np.abs(out[ix] - ref)
    err = gap / (length[ix] - a["q"][ix])
    assert np.isfinite(err).all()
    return out, dict(
        duration=time.monotonic() - started,
        layout=hx(batches),
        count=len(out),
        anchor=dict(
            documents=len(ix),
            max_doc=float(gap.max()),
            median_doc=float(np.median(gap)),
            max_token=float(err.max()),
            mean_token=float(err.mean()),
        ),
    )


def write_scores(path, values, meta):
    path.mkdir(parents=True, exist_ok=True)
    assert not (path / "complete.json").exists()
    tmp = path / f"scores.{os.getpid()}.tmp"
    with tmp.open("wb") as f:
        np.save(f, values, allow_pickle=False)
    tmp.replace(path / "scores.npy")
    return save_json(
        path / "complete.json", dict(meta, digest=sha256_file(path / "scores.npy"))
    )


def read_scores(path, packet, n):
    sig = load_json(path / "complete.json")
    assert sig["config"] == packet and sig["digest"] == sha256_file(path / "scores.npy")
    vals = np.load(path / "scores.npy", allow_pickle=False)
    assert (
        vals.dtype == np.float64
        and vals.shape == (n,)
        and np.isfinite(vals).all()
        and (vals <= 0).all()
    )
    assert sig["eval"]["count"] == n and sig["eval"]["anchor"]["documents"] == 16
    return vals, sig, sha256_file(path / "complete.json")


def run(task, reader, arm=None, seed=None):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    a, _, rec = b.load(task, reader)
    n = len(a["q"])
    pad = int(a["pad"][0])
    path = folder(task, reader, arm, seed)
    config, *_ = cfg(task, reader, None, None, rec, a)
    order = target = fit = None
    if arm is not None:
        ref, _, sha = read_scores(folder(task, reader), config, n)
        config, order, target = cfg(task, reader, arm, seed, rec, a, sha)
    if (path / "complete.json").exists():
        read_scores(path, config, n)
        print("Already complete", path.name, flush=True)
        return
    device = base.information()
    print("start", device, task, reader, arm, seed, flush=True)
    model = nn.load(reader)
    if arm is not None:
        model, fit = train(model, a, config, ref, order, target, pad)
    scores, out = measure(model.eval(), a, pad)
    print("anchor", out["anchor"], flush=True)
    meta = dict(
        config=config,
        fit=fit,
        eval=out,
        device=device,
        commit=git_head_sha(),
        gb_peak=float(torch.cuda.max_memory_allocated() / 1e9),
    )
    print(write_scores(path, scores, meta))
    read_scores(path, config, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=b.TASKS)
    p.add_argument("reader", choices=b.READERS)
    p.add_argument("arm", nargs="?", choices=ARMS)
    p.add_argument("seed", nargs="?", type=int, choices=b.SEEDS)
    run(**vars(p.parse_args()))
