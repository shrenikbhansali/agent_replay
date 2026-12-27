"""DPO with identical physical batches and alternate losses on the same tensors."""

import argparse
import time
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import channel_bank as b
from . import channel_data as cd
from . import uf_network as net
from . import uf_dpo as base


def key(task, arm, seed):
    if task is None:
        assert arm is None and seed is None
        return "ref"
    assert arm in cd.c.ARMS[task] and seed in cd.SEEDS
    return f"{task}_{arm}_{seed}"


def start_id(rec):
    return sum(rec["sizes"][t] for t in cd.TASKS)


def setting(reader, packed, task=None, arm=None, seed=None, reference=None, schedule=None):
    return dict(
        reader=reader,
        inputs=packed,
        design=b.DATA,
        domain=task,
        arm=arm,
        seed=seed,
        reference=reference,
        schedule=schedule,
        engine=sha256_file(base.__file__),
        model=sha256_file(net.__file__),
        local=sha256_file(__file__),
        rate=net.RATE,
        beta=net.BETA,
        batch=net.BATCH,
    )


def prepare(data, task, arm, seed):
    records = cd.read(task, "records")
    order = cd.assignment(task, records, seed)
    label = cd.c.inputs(records, task, arm)
    report = load_json(cd.LOCK)["reports"][task]
    assert hx(order) == report["order"][str(seed)] and hx(label.tolist()) == report["sign"][arm]
    triple = data[task][:, 2] != -1
    assert np.array_equal(triple, [r["kind"] == "low" for r in records])
    # Only used and unused negatives take part in the choice. The winner is
    # present at column zero for both alternatives in the common packed array.
    lengths = np.diff(data["offset"])
    size = np.max(np.where(data[task] >= 0, lengths[data[task]], 0), axis=1)
    phases = []
    for j in range(0, len(order), net.BATCH):
        batch = order[j : j + net.BATCH]
        groups = []
        for tr in (False, True):
            ids = [i for i in batch if triple[i] == tr]
            groups.extend(net.batches(ids, size, net.TRAIN_CAP, card=8, cost=2 + int(tr)))
        assert sorted(batch) == sorted(sum(groups, []))
        phases.append(groups)
    assert len(phases) == 512
    return (
        phases,
        label,
        dict(
            order=hx(order),
            batches=hx(phases),
            sign=hx(label.tolist()),
            entries=cd.N,
            triples=int(triple.sum()),
        ),
    )


def losses(p, ref, sign):
    """Positive sign selects the revised (column 2) loser, negative the old one.

    Both alternatives are evaluated in all arms. On two-column examples, the
    sign has its original interpretation of orientation in DPO.
    """
    import torch
    from torch.nn import functional as F

    assert p.shape == ref.shape and p.shape[0] == len(sign)
    if p.shape[1] == 2:
        return net.dpo(p, ref, sign), None
    assert p.shape[1] == 3
    score = net.BETA * (p - ref)
    a = score[:, 0] - score[:, 1]
    b = score[:, 0] - score[:, 2]
    old = F.softplus(-a)
    new = F.softplus(-b)
    y = torch.where(sign == 0, (old + new) / 2, torch.where(sign > 0, new, old))
    with torch.no_grad():
        x, z = a.detach().double(), b.detach().double()
        diff = F.softplus(-z) - F.softplus(-x)
        slope = torch.where((x - z).abs() > 1e-8, diff / (x - z), torch.sigmoid(-(x + z) / 2))
        correction = diff - (x - z) / 2
        slack = (x * x - z * z).abs() / 8 - correction.abs()
        diag = torch.stack([slope, (x - z).abs(), correction.abs(), slack], dim=1)
    return y, diag


def update(policy, opt, data, task, batch, sign, rate, reference, pad):
    import torch

    assert sum(map(len, batch)) == net.BATCH
    for entry in opt.param_groups:
        entry["lr"] = rate
    opt.zero_grad(set_to_none=True)
    total = 0
    stats = []
    for ix in batch:
        ids = data[task][ix]
        if ids[0, -1] == -1:
            assert (ids[:, 2] == -1).all()
            ids = ids[:, :2]
        assert (ids >= 0).all()
        p = net.lp(policy, data, ids.reshape(-1), pad).reshape(*ids.shape)
        target = torch.as_tensor(reference[ids], device=p.device, dtype=p.dtype)
        sigma = torch.as_tensor(sign[ix], device=p.device, dtype=p.dtype)
        err, s = losses(p, target, sigma)
        if s is not None:
            stats.append(s)
        batch_loss = err.sum() / net.BATCH
        batch_loss.backward()
        total = total + batch_loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    diag = []
    if stats:
        z = torch.cat(stats, dim=0).cpu().numpy()
        assert z.shape == (4, 4) and np.isfinite(z).all()
        assert z[:, 0].max() <= 1.000001 and z[:, 0].min() >= -1e-6 and z[:, 3].min() >= -1e-6
        diag = z.mean(0).tolist()
    return float(total.item()), float(norm.item()), diag


def fit(model, data, ref, pad, cfg, folder, steps, sign):
    import torch

    tic = time.monotonic()
    policy = net.adapt(model, cfg["seed"])
    rec = dict(config=cfg, device=base.information(), initial=net.weights(policy))
    opt = net.optimizer(policy)
    stats = []
    for i, batch in enumerate(steps):
        item = update(policy, opt, data, cfg["domain"], batch, sign, net.lr(i, len(steps)), ref, pad)
        assert np.isfinite(item[:2]).all()
        stats.append(item)
        if (i + 1) % 16 == 0 or i == 0:
            print(
                "update",
                i + 1,
                "loss",
                round(item[0], 4),
                "elapsed",
                round(time.monotonic() - tic, 2),
                "peak GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                flush=True,
            )
    err, norm, diag = map(list, zip(*stats, strict=True))
    rec.update(loss=err, norm=norm, slope_checks=diag, final=net.weights(policy))
    assert rec["initial"]["digest"] != rec["final"]["digest"]
    policy.save_pretrained(
        str(folder / "adapter"), save_embedding_layers=False, safe_serialization=True
    )
    rec.update(adapter=base.digest(folder), seconds=time.monotonic() - tic)
    initial = save_json(folder / "fit.json", rec)
    policy.gradient_checkpointing_disable()
    return policy.eval(), initial


def run(reader, task=None, arm=None, seed=None):
    import torch
    from peft import PeftModel

    reader_home = b.HOME / reader
    dest = reader_home / key(task, arm, seed)
    dest.mkdir(parents=True, exist_ok=True)
    data, meta, digest = b.load(reader)
    pad = meta["pad"]
    torch.backends.cuda.matmul.allow_tf32 = True
    settings = setting(reader, digest)
    start = 0
    if task:
        ref, doc = base.read_parts(data, reader_home / "ref", 0, settings)
        steps, sign, schedule = prepare(data, task, arm, seed)
        settings = setting(reader, digest, task, arm, seed, doc, schedule)
        start = start_id(meta)
    if (dest / "complete.json").exists():
        print("Verified existing", base.read_parts(data, dest, start, settings)[1])
        return
    print(reader, dest.name, settings, flush=True)
    model = net.load(reader)
    if not task:
        model.eval()
        initial = None
    elif (dest / "fit.json").exists():
        _, initial = base.verify_fit(settings, dest)
        model = PeftModel.from_pretrained(model, str(dest / "adapter"), is_trainable=False).eval()
    else:
        model, initial = fit(model, data, ref, pad, settings, dest, steps, sign)
    base.evaluate(model, dest, data, pad, settings, initial, start)
    print("Verified", dest.name, base.read_parts(data, dest, start, settings)[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=cd.d.MODELS)
    p.add_argument("task", choices=cd.TASKS, nargs="?")
    p.add_argument("arm", nargs="?")
    p.add_argument("seed", nargs="?", type=int, choices=cd.SEEDS)
    opt = p.parse_args()
    run(opt.reader, opt.task, opt.arm, opt.seed)
