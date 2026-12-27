"""Strict and tied label interventions on the same physical batches."""

import argparse
import numpy as np

from tiebench import hx, load_json, sha256_file
from . import uf_dpo as base, uf_network as net, orientation_bank as bank


def name(arm, seed):
    if arm is None:
        assert seed is None
        return "ref"
    assert arm in bank.ARMS and seed in bank.SEEDS
    return arm + "_" + str(seed)


def config(r, receipt, arm=None, seed=None, ref=None, design=None):
    return dict(
        reader=r,
        protocol=bank.PROTO,
        packed=receipt,
        domain="visit" if arm else None,
        arm=arm,
        seed=seed,
        reference=ref,
        design=design,
        code_sha256=sha256_file(__file__),
        score=sha256_file(base.__file__),
        engine=sha256_file(net.__file__),
        updates=512,
        batch=net.BATCH,
        rate=net.RATE,
        beta=net.BETA,
    )


def signs(arm, seed, n, strict, left_minus_right):
    assert arm in bank.ARMS and seed in bank.SEEDS and 0 < strict < n
    assert len(left_minus_right) == n and strict % 2 == 0
    z = np.ones(n, np.int8)
    if arm == "min":
        return z
    if arm == "fliptie":
        z[strict:] = -1
    elif arm == "short":
        z[:strict] = -np.sign(left_minus_right[:strict])
    elif arm in ("higher", "split"):
        z[:strict] = -1
        if arm == "split":
            z[strict:] = 0
    else:
        nmark = round(strict * {"coin": 0.5, "weak55": 0.55, "weak60": 0.60}[arm])
        select = np.random.default_rng([seed, 1464]).permutation(strict)
        z[select[:nmark]] = -1
    return z


def order(n, seed, visits=16384):
    rng = np.random.default_rng([seed, 1463])
    draws = (visits + n - 1) // n
    ids = np.concatenate([rng.permutation(n) for _ in range(draws)])[:visits]
    assert np.ptp(np.bincount(ids, minlength=n)) <= 1
    return ids


def prepare(a, arm, seed):
    length = np.diff(a["offset"])
    size = length[a["visit"]].max(1)
    gap = (length - a["q"])[a["visit"]]
    strict = len(a["inverted"])
    n = len(size)
    z = signs(arm, seed, n, strict, gap[:, 0] - gap[:, 1])
    indices = order(n, seed)
    steps = []
    for row in indices.reshape(-1, net.BATCH).tolist():
        groups = list(net.batches(row, size, net.TRAIN_CAP, card=8, cost=2))
        assert sorted(sum(groups, [])) == sorted(row)
        steps.append(groups)
    assert len(steps) == 512 and np.all(np.isin(z, (-1, 0, 1)))
    counts = lambda b: [int(np.sum(b == j)) for j in (1, 0, -1)]
    rec = dict(
        sequence=hx(steps),
        label=hx(z.tolist()),
        strict=counts(z[:strict]),
        tie=counts(z[strict:]),
        visits=counts(z[indices]),
        total=len(indices),
        order=hx(indices.tolist()),
    )
    return steps, z, rec


def reference(r, a, receipt):
    return base.read_parts(a, bank.HOME / r / "ref", 0, config(r, receipt))


def checked(r, a, receipt, arm, seed, ref):
    _, _, design = prepare(a, arm, seed)
    cfg = config(r, receipt, arm, seed, ref, design)
    dest = bank.HOME / r / name(arm, seed)
    vec, sha = base.read_parts(a, dest, 0, cfg)
    fit = load_json(dest / "fit.json")
    assert abs(fit["loss"][0] - np.log(2.0)) < 0.01
    z = load_json(dest / "complete.json")
    return vec, dict(
        completed=sha,
        fit=z["fit"],
        seconds=float(fit["seconds"] + z["seconds"]),
        initial=fit["initial"],
        final=fit["final"],
        device=fit["device"],
        schedule=design,
        jobs=z["jobs"],
        loss1=fit["loss"][0],
        lossN=fit["loss"][-1],
    )


def run(r, arm=None, seed=None):
    import torch
    from peft import PeftModel

    dest = bank.HOME / r / name(arm, seed)
    dest.mkdir(parents=True, exist_ok=True)
    data, meta, receipt = bank.read(r)
    cfg = config(r, receipt)
    if arm:
        ref, source = reference(r, data, receipt)
        groups, label, design = prepare(data, arm, seed)
        cfg = config(r, receipt, arm, seed, source, design)
    print(r, dest.name, cfg, flush=True)
    if (dest / "complete.json").exists():
        print("prior", base.read_parts(data, dest, 0, cfg)[1])
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    m = net.load(r)
    if not arm:
        m.eval()
        start = None
    elif (dest / "fit.json").exists():
        _, start = base.verify_fit(cfg, dest)
        m = PeftModel.from_pretrained(m, str(dest / "adapter"), is_trainable=False).eval()
    else:
        m, start = base.fit(m, data, ref, meta["pad"], cfg, dest, groups, label)
    base.evaluate(m, dest, data, meta["pad"], cfg, start, 0)
    print("verified", dest.name, base.read_parts(data, dest, 0, cfg)[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=bank.MODELS)
    p.add_argument("arm", nargs="?", choices=bank.ARMS)
    p.add_argument("seed", nargs="?", type=int, choices=bank.SEEDS)
    v = p.parse_args()
    run(v.reader, v.arm, v.seed)
