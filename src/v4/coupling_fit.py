"""Two complementary DPO fits with identical documents, roles and fork state."""

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path
import random
import time

import numpy as np

from tiebench import git_head_sha, load_json, sha256_file, hx
from . import ROOT, RUN, REPORT, fallback_data as b, fallback_fit as f, uf_network as nn


SPEC = ROOT / "prereg/v4_coupling.md"
PRE = "3d06dfc212a4a72c01b5e449dff39616e639c68b706ddec633bfdb91d52eba64"
OUT = REPORT / "coupling"
ARMS = ("x", "y")


def folder(task, reader, seed):
    return RUN / "coupling" / task / reader / str(seed)


def setup(task, reader, seed):
    assert sha256_file(SPEC) == PRE and seed in b.SEEDS
    a, _, r = b.load(task, reader)
    ref_cfg = f.cfg(task, reader, None, None, r, a)[0]
    ref, _, digest = f.read_scores(f.folder(task, reader), ref_cfg, len(a["q"]))
    n = r["stats"]["train"]
    d = b.design(task, seed, n)
    assert b.schedule(d) == r["design"][str(seed)]
    order = f.make_order(a, d)
    assert len(order) == 2 * n // f.BATCH
    for pack, block in zip(order, d["steps"], strict=True):
        assert sorted(sum(pack, [])) == sorted(block)
        assert d["assigned"][sum(pack, [])].sum() == 16
    cfg = dict(
        task=task,
        reader=reader,
        seed=seed,
        protocol=PRE,
        ref=digest,
        cohort=sha256_file(b.lock(task)),
        rate=nn.RATE,
        beta=nn.BETA,
        training=b.schedule(d),
        physical=hx(order),
        updates=len(order),
        batch=f.BATCH,
        sources={
            Path(p).name: sha256_file(p)
            for p in [__file__, f.__file__, b.__file__, nn.__file__, f.base.__file__]
        },
    )
    return a, ref, d, order, cfg


def loss(lp, ref, matching):
    import torch
    import torch.nn.functional as F

    assert lp.shape == ref.shape == (len(matching), 4)
    s = nn.BETA * (lp - ref)
    winners = s[:, :2]
    losers = torch.where(matching[:, None], s[:, 2:], s[:, 2:].flip(1))
    return F.softplus(losers - winners).mean(1)


def update(policy, opt, a, ref, groups, labels, rate, pad, shared=False):
    import torch

    for g in opt.param_groups:
        g["lr"] = rate
    opt.zero_grad(set_to_none=True)
    assert sum(map(len, groups)) == f.BATCH
    total = 0.0
    diff = []
    for pack in groups:
        ids = 4 * np.asarray(pack)[:, None] + np.arange(4)[None, :]
        pos = np.take_along_axis(ids, a["read"][pack], axis=1)
        logits = nn.lp(policy, a, ids.ravel(), pad).reshape(-1, 4)
        chosen = torch.as_tensor(a["read"][pack], device=logits.device)
        lp = logits.gather(1, chosen)
        if shared:
            same = lp.detach().double().cpu().numpy()
            diff.extend(np.abs(ref[pos] - same).ravel().tolist())
            ref[pos] = same
        z = torch.as_tensor(ref[pos], device=lp.device, dtype=lp.dtype)
        m = torch.as_tensor(labels[pack], device=lp.device, dtype=torch.bool)
        obj = loss(lp, z, m)
        if shared:
            assert torch.equal(lp, z)
            other = loss(lp, z, ~m)
            grad = lambda v: torch.autograd.grad(v.sum(), lp, retain_graph=True)[0]
            assert torch.equal(obj, other) and torch.equal(grad(obj), grad(other))
        val = obj.sum() / f.BATCH
        val.backward()
        total = total + val.detach()
    norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(), 1, error_if_nonfinite=True
    )
    opt.step()
    trace = dict(loss=float(total.item()), norm=float(norm.item()), lr=float(rate))
    assert np.isfinite(list(trace.values())).all()
    if shared:
        assert len(diff) == 4 * f.BATCH
        trace.update(
            ref_max_doc=max(diff), ref_mean_doc=float(np.mean(diff)), grad_equal=True
        )
    return trace


def opt_digest(opt):
    h = hashlib.sha256()
    state = opt.state_dict()
    assert len(state["state"]) > 0
    for i, entry in sorted(state["state"].items()):
        for k, t in sorted(entry.items()):
            h.update(repr((i, k, t.dtype, tuple(t.shape))).encode())
            h.update(t.detach().cpu().numpy().tobytes())
    h.update(repr(state["param_groups"]).encode())
    return h.hexdigest()


def fork(policy, opt):
    """Keep only in-memory copies of parameters with gradients and optimizer moments."""
    import torch

    opt.zero_grad(set_to_none=True)
    snap = [(p, p.detach().clone()) for p in policy.parameters() if p.requires_grad]
    state = deepcopy(opt.state_dict())
    cpu = torch.get_rng_state()
    device = next(policy.parameters()).device
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    py = random.getstate()
    npstate = np.random.get_state()
    mark = dict(weights=nn.weights(policy), optimizer=opt_digest(opt))

    def restore():
        policy.train()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, x in snap:
                p.copy_(x)
        opt.load_state_dict(deepcopy(state))
        assert mark["weights"] == nn.weights(policy)
        assert mark["optimizer"] == opt_digest(opt)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, device)
        random.setstate(py)
        np.random.set_state(npstate)

    return restore, mark


def fit(net, a, ref, draw, order, cfg, pad):
    start = time.monotonic()
    policy = nn.adapt(net, cfg["seed"])
    initial = nn.weights(policy)
    opt = nn.optimizer(policy)
    assigned = draw["assigned"].astype(bool)
    working = ref.copy()
    shared = update(
        policy, opt, a, working, order[0], assigned, nn.lr(0, len(order)), pad, True
    )
    restore, mark = fork(policy, opt)
    assert mark["weights"]["digest"] != initial["digest"]
    print("shared", shared, flush=True)
    results = []
    arms = {}
    for k, v in zip(ARMS, (assigned, ~assigned), strict=True):
        restore()
        checks = []
        for i in range(1, len(order)):
            z = update(policy, opt, a, working, order[i], v, nn.lr(i, len(order)), pad)
            checks.append(z)
            if i == 1 or (i + 1) % 8 == 0:
                print(
                    k,
                    "step",
                    i + 1,
                    "of",
                    len(order),
                    "loss",
                    z["loss"],
                    "elapsed",
                    time.monotonic() - start,
                    flush=True,
                )
        vals, report = f.measure(policy.eval(), a, pad)
        results.append(vals)
        arms[k] = dict(
            final=nn.weights(policy),
            steps=checks,
            eval=report,
            restored=True,
            seconds_elapsed=time.monotonic() - start,
        )
    return np.stack(results), dict(
        initial=initial,
        shared=shared,
        fork=mark,
        arms=arms,
        ref_train=b.bank.sha_array(working),
        seconds=time.monotonic() - start,
    )


def read(path, cfg, n):
    meta = load_json(path / "complete.json")
    assert meta["config"] == cfg
    assert meta["digest"] == sha256_file(path / "scores.npy")
    val = np.load(path / "scores.npy", allow_pickle=False)
    assert val.shape == (2, n) and val.dtype == np.float64
    assert np.isfinite(val).all() and (val <= 0).all()
    info = meta["fit"]
    sh = info["shared"]
    assert sh["grad_equal"] and abs(sh["loss"] - np.log(2.0)) < 1.0e-6
    assert np.isfinite(
        [sh[k] for k in ("norm", "lr", "ref_max_doc", "ref_mean_doc")]
    ).all()
    assert info["initial"]["digest"] != info["fork"]["weights"]["digest"]
    assert len(info["fork"]["optimizer"]) == 64 and len(info["ref_train"]) == 64
    layouts = set()
    for key in ARMS:
        g = info["arms"][key]
        assert g["restored"] and len(g["steps"]) + 1 == cfg["updates"]
        assert g["eval"]["count"] == n and g["eval"]["anchor"]["documents"] == 16
        assert g["final"]["digest"] != info["initial"]["digest"]
        assert g["final"]["parameters"] == info["initial"]["parameters"]
        layouts.add(g["eval"]["layout"])
        for i, q in enumerate([sh, *g["steps"]]):
            assert np.isfinite([q["norm"], q["loss"]]).all()
            assert q["lr"] == nn.lr(i, cfg["updates"])
    assert len(layouts) == 1
    return val, meta, sha256_file(path / "complete.json")


def run(task, reader, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    a, ref, d, order, cfg = setup(task, reader, seed)
    path = folder(task, reader, seed)
    n = len(ref)
    if (path / "complete.json").is_file():
        read(path, cfg, n)
        print("verified", path)
        return
    device = f.base.information()
    print(task, reader, seed, device, cfg["updates"], flush=True)
    out, meta = fit(nn.load(reader), a, ref, d, order, cfg, int(a["pad"][0]))
    rec = dict(
        config=cfg,
        device=device,
        fit=meta,
        commit=git_head_sha(),
        peak_gb=float(torch.cuda.max_memory_allocated() / 1.0e9),
    )
    print(f.write_scores(path, out, rec), flush=True)
    read(path, cfg, n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=b.TASKS)
    parser.add_argument("reader", choices=b.READERS)
    parser.add_argument("seed", type=int, choices=b.SEEDS)
    args = parser.parse_args()
    run(args.task, args.reader, args.seed)
