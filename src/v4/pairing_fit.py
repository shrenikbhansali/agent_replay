"""Train on one disjoint half of B>C comparisons. Keep both epoch measurements."""

import argparse
from pathlib import Path
import time
import numpy as np

from tiebench import hx, load_json, sha256_file, git_head_sha
from . import RUN, pairing_design as d, fallback_fit as f

b, nn = f.b, f.nn
HOME = RUN / "pairing"
N_EPOCHS = 2


def folder(task, reader, arm, seed):
    return HOME / task / reader / f"{arm}_{seed}"


def base(task, reader):
    a, extra, card = b.load(task, reader, grades=True)
    design, proof = d.design(task, card["stats"], extra["grade"])
    proof.update(parent=sha256_file(b.lock(task)), ordering=d.fingerprint(a["read"]))
    assert proof == load_json(d.path(task)) and nn.BATCH == d.BATCH
    conf, _, _ = f.cfg(task, reader, None, None, card, a)
    ref, meta, digest = f.read_scores(f.folder(task, reader), conf, len(a["q"]))
    assert meta["fit"] is None
    return a, extra, design, (ref, meta, digest)


def layout(a, design, seed, arm):
    ids = design["split"][:, d.ARMS.index(arm)]
    # Only B and C are in the update domain, in that order for the DPO loss.
    pairs = 4 * ids[:, None] + a["read"][ids][:, list(d.PAIR)]
    assert pairs.shape == (len(ids), 2) and np.array_equal(
        pairs // 4, np.repeat(ids[:, None], 2, axis=1)
    )
    assert len(np.unique(pairs)) == pairs.size
    steps = design["draws"][seed]
    order = []
    for visits in steps:
        small = dict(middle=pairs, offset=a["offset"])
        groups = list(nn.training_steps(small, "middle", visits.ravel().tolist()))
        assert len(groups) == len(visits)
        for pack, block in zip(groups, visits, strict=True):
            assert sorted(sum(pack, [])) == sorted(block.tolist())
        order.extend(groups)
    assert len(order) * nn.BATCH == len(ids) * N_EPOCHS
    return pairs, order


def cfg(task, reader, arm, seed, a, design, ref):
    pairs, order = layout(a, design, seed, arm)
    packet = dict(
        protocol=d.PRE,
        assignment=sha256_file(d.path(task)),
        cohort=sha256_file(b.lock(task)),
        ref=ref,
        methods={
            Path(z).name: sha256_file(z)
            for z in (__file__, f.__file__, nn.__file__, f.base.__file__)
        },
        task=task,
        reader=reader,
        arm=arm,
        seed=seed,
        score_layout=hx(order),
        updates=len(order),
        rate=nn.RATE,
        beta=nn.BETA,
        batch=nn.BATCH,
        capacity=nn.TRAIN_CAP,
        membership=d.fingerprint(pairs),
        steps=d.fingerprint(design["draws"][seed]),
        epochs=N_EPOCHS,
        cudnn_sdp=False,
    )
    return packet, pairs, order


def fit(model, a, packet, pairs, steps, ref):
    started = time.monotonic()
    policy = nn.adapt(model, packet["seed"])
    init = nn.weights(policy)
    opt = nn.optimizer(policy)
    data = dict(a, middle=pairs)
    pad = int(a["pad"][0])
    sign = np.ones(len(pairs), float)
    loss, norm, measure, elapsed, scores = [], [], [], [], []
    for j, pack in enumerate(steps):
        obj, z = nn.update(
            policy, opt, data, "middle", pack, nn.lr(j, len(steps)), ref, sign, pad
        )
        assert np.isfinite(obj) and np.isfinite(z)
        loss.append(obj)
        norm.append(z)
        if j < 2 or (j + 1) % 8 == 0:
            print(
                "step",
                j + 1,
                len(steps),
                "loss",
                np.mean(loss[-8:]),
                "seconds",
                time.monotonic() - started,
                flush=True,
            )
        if (j + 1) % (len(steps) // N_EPOCHS) == 0:
            evaluated, report = f.measure(policy.eval(), a, pad)
            report.update(weights=nn.weights(policy), step=j + 1)
            print("evaluated", report["step"], report["anchor"], flush=True)
            scores.append(evaluated)
            measure.append(report)
            elapsed.append(time.monotonic() - started)
            policy.train()
    assert len(scores) == N_EPOCHS
    return np.stack(scores), dict(
        initial=init, loss=loss, norm=norm, measures=measure, seconds=elapsed
    )


def read(dest, packet, documents):
    path = dest / "complete.json"
    record = load_json(path)
    assert record["config"] == packet and record["digest"] == sha256_file(
        dest / "scores.npy"
    )
    values = np.load(dest / "scores.npy", allow_pickle=False)
    assert values.shape == (N_EPOCHS, documents) and values.dtype == np.float64
    assert np.isfinite(values).all() and values.max() <= 0
    fit = record["fit"]
    assert np.isfinite(np.array([fit["loss"], fit["norm"]])).all()
    assert len(fit["loss"]) == len(fit["norm"]) == packet["updates"]
    assert len(fit["measures"]) == N_EPOCHS
    for j, m in enumerate(fit["measures"], 1):
        assert m["step"] * N_EPOCHS == j * packet["updates"] and m["count"] == documents
        assert m["weights"]["parameters"] == fit["initial"]["parameters"]
        assert m["weights"]["digest"] != fit["initial"]["digest"]
        e = m["anchor"]
        assert e["documents"] == 16
        assert all(np.isfinite(v) and v >= 0 for v in e.values())
    return values, record, sha256_file(path)


def run(task, reader, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    a, _, design, (ref, _, receipt) = base(task, reader)
    packet, pairs, order = cfg(task, reader, arm, seed, a, design, receipt)
    dest = folder(task, reader, arm, seed)
    if (dest / "complete.json").is_file():
        read(dest, packet, len(ref))
        print("verified", dest)
        return
    info = f.base.information()
    print(task, reader, arm, seed, info, flush=True)
    model = nn.load(reader)
    scores, meta = fit(model, a, packet, pairs, order, ref)
    log = dict(
        config=packet,
        fit=meta,
        device=info,
        commit=git_head_sha(),
        peak_gb=float(torch.cuda.max_memory_allocated() / 1e9),
    )
    print(f.write_scores(dest, scores, log))
    read(dest, packet, len(ref))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=d.TASKS)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("arm", choices=d.ARMS)
    p.add_argument("seed", type=int, choices=d.SEEDS)
    run(**vars(p.parse_args()))
