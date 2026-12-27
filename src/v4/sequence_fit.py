"""Continual preference learning with the same multiset of labeled pairs."""

import argparse
import random
import time
from pathlib import Path
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import ROOT, RUN, REPORT, uf_checks as h, channel_checks as a

base = h.net
net = base.nn
channel = a.cf
SEEDS = {"natural": h.d.SEEDS, "votes": a.cd.SEEDS}
CHAINS = ("PN", "NP", "PNE", "NPE", "PE", "NE", "PP", "NN")
LETTERS = "PNE"
LOCK = "b1ee48f38bfdbbb128aa60c3899759e0fdcb7552f6d676c540453ca4e0faaba2"
OUT = REPORT / "sequence"


def folder(reader, task, seed, name):
    if len(name) > 1:
        assert name in CHAINS
        return RUN / "sequence" / reader / task / f"{name}_{seed}"
    if task == "natural":
        rule, sign = {"P": (0, 1), "N": (0, -1), "E": (None, 1)}[name]
        return base.resolve(reader, task, rule, sign, seed)
    return a.b.HOME / reader / channel.key(task, dict(P="p", N="m", E="z")[name], seed)


def objective(signs, chain):
    """The complete per-row positive and negative credit, in half-loss units."""
    support = np.stack([signs[r] for r in chain]).astype(np.int16)
    assert np.isin(support, [-1, 0, 1]).all()
    return np.stack([(1 + support).sum(0), (1 - support).sum(0)], 1)


def balance(steps, signs):
    assert set(signs) == set(LETTERS)
    labels = {k: np.asarray(v) for k, v in signs.items()}
    for v in labels.values():
        assert v.shape == (16384,) and np.isin(v, [-1, 0, 1]).all()
    assert len(steps) == 512 and all(len(sum(block, [])) == 32 for block in steps)
    tie = labels["E"] == 0
    assert 0 < tie.sum() < 16384
    assert np.all(labels["E"][~tie] == 1)
    assert all(np.all(labels[k][~tie] == 1) for k in "PN")
    assert np.all(abs(labels["P"][tie]) == 1) and np.array_equal(labels["P"][tie], -labels["N"][tie])
    order = np.array([i for block in steps for group in block for i in group])
    assert np.array_equal(np.sort(order), np.arange(16384))
    weights = np.repeat([net.lr(i, 512) for i in range(512)], 32)
    reports = {}
    for pair in (("PN", "NP", "EE"), ("PNE", "NPE", "EEE")):
        v = objective(labels, pair[0])
        assert all(np.array_equal(objective(labels, k), v) for k in pair[1:])
        assert np.all(v[tie] == len(pair[0]))
        assert np.all(v[~tie, 0] == 2 * len(pair[0])) and np.all(v[~tie, 1] == 0)
        reports[pair[0]] = dict(
            total=h.b.sha_array(v), scheduled=h.b.sha_array(v[order] * weights[:, None])
        )
    return dict(
        rows=len(tie),
        tied=int(tie.sum()),
        steps=hx(steps),
        order=hx(order.tolist()),
        grouped=reports,
        lr=hx(weights.tolist()),
        labels={k: hx(v.tolist()) for k, v in labels.items()},
    )


def initialize(reader, task):
    assert sha256_file(ROOT / "prereg/v4_sequence.md") == LOCK
    ctx = (h if task == "natural" else a).common(reader, False)
    ctx["start"] = ctx["rec"]["sizes"]["train"] if task == "natural" else channel.start_id(ctx["rec"])
    ctx["task"] = task
    return ctx


def schedules(ctx, seed):
    task = ctx["task"]
    reader = ctx["reader"]
    data = ctx["data"]
    assert seed in SEEDS[task]
    cfg, signs = {}, {}
    steps = None
    for k in LETTERS:
        if task == "natural":
            rule, orient = dict(P=(0, 1), N=(0, -1), E=(None, 1))[k]
            g, signs[k], plan = base.prepare(data, task, rule, orient, seed, reader)
            cfg[k] = base.config(reader, ctx["pack"], ctx["manifest"], task, rule, orient, seed, plan)
        else:
            arm = dict(P="p", N="m", E="z")[k]
            g, signs[k], plan = channel.prepare(data, task, arm, seed)
            cfg[k] = channel.setting(reader, ctx["pack"], task, arm, seed, ctx["manifest"], plan)
        if steps is None:
            steps = g
        assert steps == g
    return dict(seed=seed, steps=steps, signs=signs, configs=cfg, proof=balance(steps, signs))


def config(schedule, chain, parent=None):
    cfg = schedule["configs"][chain[-1]]
    if len(chain) == 1:
        assert parent is None
        return cfg
    assert parent is not None and chain in CHAINS
    return {
        **cfg,
        "sequence": chain,
        "parent": parent["fit"],
        "start": parent["final"],
        "proof": schedule["proof"],
        "continuation": sha256_file(__file__),
        "protocol": LOCK,
    }


def locate(ctx, sched, chain):
    return folder(ctx["reader"], ctx["task"], sched["seed"], chain)


def read(ctx, sched, chain, parent=None):
    cfg = config(sched, chain, parent)
    p = locate(ctx, sched, chain)
    scores, receipt = base.read_parts(ctx["data"], p, ctx["start"], cfg)
    t = load_json(p / "fit.json")
    c = load_json(p / "complete.json")
    if parent:
        assert c["fit"] != parent["fit"] and t["initial"] == parent["final"]
    report = dict(
        fit=c["fit"],
        scores=receipt,
        initial=t["initial"],
        final=t["final"],
        jobs=sorted(set(c["jobs"]) | {t["device"]["job"], c["completed_by"]["job"]}),
        training_seconds=t["seconds"],
        scoring_seconds=c["seconds"],
        gpu=t["device"]["gpu"],
        early=float(np.mean(t["loss"][:16])),
        late=float(np.mean(t["loss"][-16:])),
    )
    return scores, report


def restore(model, path, seed, previous):
    import torch
    from peft import PeftModel

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy = PeftModel.from_pretrained(model, str(Path(path) / "adapter"), is_trainable=True)
    policy.train()
    assert net.weights(policy) == previous, "Incoming adapter differs from exported weights"
    return policy


def step(policy, opt, ctx, batch, sign, lr):
    data, task, pad = ctx["data"], ctx["task"], ctx["rec"]["pad"]
    if task == "natural":
        return net.update(policy, opt, data, task, batch, lr, ctx["ref"], sign, pad)
    loss, norm, slope = channel.update(policy, opt, data, task, batch, sign, lr, ctx["ref"], pad)
    assert not slope
    return loss, norm


def train(model, ctx, sched, chain, prior):
    tic = time.monotonic()
    cfg = config(sched, chain, prior)
    folder = locate(ctx, sched, chain)
    incoming = locate(ctx, sched, chain[:-1])
    policy = restore(model, incoming, sched["seed"], prior["final"])
    optimizer = net.optimizer(policy)
    assert not optimizer.state
    stats = []
    for j, batch in enumerate(sched["steps"]):
        stats.append(step(policy, optimizer, ctx, batch, sched["signs"][chain[-1]], net.lr(j, 512)))
        if j % 32 == 31 or j == 0:
            print(
                chain,
                j + 1,
                float(np.mean(stats[-32:], axis=0)[0]),
                round(time.monotonic() - tic, 1),
                flush=True,
            )
    assert np.isfinite(stats).all()
    loss, norm = map(list, zip(*stats, strict=True))
    final = net.weights(policy)
    policy.save_pretrained(
        str(folder / "adapter"), save_embedding_layers=False, safe_serialization=True
    )
    receipt = dict(
        config=cfg,
        device=base.information(),
        initial=prior["final"],
        final=final,
        adapter=base.digest(folder),
        loss=loss,
        norm=norm,
        seconds=time.monotonic() - tic,
    )
    fname = save_json(folder / "fit.json", receipt)
    policy.gradient_checkpointing_disable()
    return policy.eval(), fname


def execute(reader, task, chain, seed):
    from peft import PeftModel
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    ctx = initialize(reader, task)
    sched = schedules(ctx, seed)
    print(sched["proof"], flush=True)
    parents = {}
    for k in "PN":
        _, parents[k] = read(ctx, sched, k)
    assert parents["P"]["initial"] == parents["N"]["initial"]
    prior = parents[chain[0]]
    if len(chain) == 3:
        _, prior = read(ctx, sched, chain[:2], prior)
    cfg = config(sched, chain, prior)
    dst = locate(ctx, sched, chain)
    dst.mkdir(parents=True, exist_ok=True)
    if not (dst / "complete.json").exists():
        model = net.load(reader)
        if (dst / "fit.json").is_file():
            fit, signature = base.verify_fit(cfg, dst)
            assert fit["initial"] == prior["final"]
            model = PeftModel.from_pretrained(model, str(dst / "adapter"), is_trainable=False).eval()
        else:
            model, signature = train(model, ctx, sched, chain, prior)
        base.evaluate(model, dst, ctx["data"], ctx["rec"]["pad"], cfg, signature, ctx["start"])
    print("Verified", dst.name, read(ctx, sched, chain, prior)[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=h.d.MODELS)
    p.add_argument("task", choices=SEEDS)
    p.add_argument("chain", choices=CHAINS)
    p.add_argument("seed", type=int)
    z = p.parse_args()
    execute(z.reader, z.task, z.chain, z.seed)
