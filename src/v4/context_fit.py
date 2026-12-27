"""Measure scoring context separately from training context in the label test."""

import argparse
import numpy as np
from tiebench import hx, load_json, sha256_file
from . import context_bank as bank, orientation_bank as t
from . import orientation_fit as orig, uf_network as net, uf_dpo as base

KINDS = ("full", "rescore", "balance")
ARMS = ("min", "higher")


def folder(reader, kind=None, arm=None, seed=None):
    if kind is None:
        assert arm is None and seed is None
        return bank.HOME / reader / "ref"
    assert kind in KINDS and arm in ARMS and seed in t.SEEDS
    return bank.HOME / reader / (kind + "_" + arm + "_" + str(seed))


def balance(gap, indices):
    """Match each positive gap to a negative gap of equal size before using any outcome."""
    by = {}
    for j, v in enumerate(gap):
        by.setdefault(int(v), []).append(j)
    mask = gap == 0

    def rank(group):
        return sorted(group, key=lambda i: hx(["context-balance", int(indices[i])]))

    for v in sorted(by):
        if v <= 0 or -v not in by:
            continue
        n = min(len(by[v]), len(by[-v]))
        mask[rank(by[v])[:n]] = True
        mask[rank(by[-v])[:n]] = True
    assert np.sum(gap[mask]) == 0
    assert np.array_equal(np.sort(gap[mask]), np.sort(-gap[mask]))
    return mask


def balanced_visits(matched, seed, m=16384):
    n = len(matched)
    rng = np.random.default_rng([seed, 1463])
    q, r = divmod(m, n)
    assert q >= 1 and matched.any() and not matched.all()
    rows = [rng.permutation(n) for _ in range(q)]
    eligible = np.flatnonzero(~matched)
    # Spread the partial pass across only comparisons with unchanged labels.
    if r:
        rest = np.concatenate(
            [rng.permutation(eligible) for _ in range((r + len(eligible) - 1) // len(eligible))]
        )
        rows.append(rest[:r])
    result = np.concatenate(rows)
    assert len(result) == m
    counts = np.bincount(result, minlength=n)
    assert np.all(counts[matched] == q) and np.ptp(counts[~matched]) <= 1
    return result


def prepare(x, kind, arm, seed):
    assert kind in ("full", "balance") and arm in ARMS
    n = len(x["visit"])
    strict = len(x["inverted"])
    lengths = np.diff(x["offset"])
    L = (lengths - x["q"])[x["visit"]]
    gap = L[:, 0] - L[:, 1]
    if kind == "full":
        switched = np.arange(n) < strict
        ids = orig.order(n, seed)
    else:
        switched = np.r_[balance(gap[:strict], x["row_inverted"]), np.zeros(n - strict, bool)]
        ids = balanced_visits(switched, seed)
        assert np.sum(gap[ids] * switched[ids]) == 0
    z = np.ones(n, np.int8)
    z[:strict] = 0
    z[switched] = 1 if arm == "min" else -1
    size = lengths[x["visit"]].max(1)
    steps = []
    for row in ids.reshape(-1, net.BATCH).tolist():
        groups = list(net.batches(row, size, net.TRAIN_CAP, card=8, cost=2))
        assert sorted(sum(groups, [])) == sorted(row)
        steps.append(groups)
    assert len(steps) == 512
    rec = dict(
        sequence=hx(steps),
        labels=hx(z.tolist()),
        switches=hx(switched.tolist()),
        n=n,
        strict=strict,
        switched=int(switched.sum()),
        equal=int(np.sum((gap == 0) & switched)),
        switch_visits=int(switched[ids].sum()),
        excess=int((gap[ids] * switched[ids]).sum()),
    )
    return steps, z, rec


def config(r, receipt, kind=None, arm=None, seed=None, source=None, design=None):
    a = orig.config(r, receipt, arm, seed, source, design)
    a.update(supplement=bank.PLAN, program=sha256_file(__file__), mode=kind)
    if kind == "rescore":
        a["domain"] = None
    return a


def reference(r, a, h):
    return base.read_parts(a, folder(r), 0, config(r, h))


def original(r, arm, seed):
    a, _, h = t.read(r)
    ref = orig.reference(r, a, h)[1]
    spec = orig.prepare(a, arm, seed)[2]
    cfg = orig.config(r, h, arm, seed, ref, spec)
    dest = t.HOME / r / orig.name(arm, seed)
    rec, sha = base.verify_fit(cfg, dest)
    return dest, dict(weights=rec["adapter"], receipt=sha, source=ref)


def version(r, x, h, kind, arm, seed):
    _, ref = reference(r, x, h)
    if kind == "rescore":
        _, study = original(r, arm, seed)
    else:
        study = prepare(x, kind, arm, seed)[2]
    return config(r, h, kind, arm, seed, ref, study)


def checked(r, x, h, kind, arm, seed):
    dest = folder(r, kind, arm, seed)
    cfg = version(r, x, h, kind, arm, seed)
    scores, sha = base.read_parts(x, dest, 0, cfg)
    prior = load_json(dest / "complete.json")
    meta = dict(job=prior["jobs"], seconds=prior["seconds"], completed=sha, design=cfg["design"])
    if kind != "rescore":
        fit, digest = base.verify_fit(cfg, dest)
        meta.update(
            initial=fit["initial"],
            end=fit["final"],
            fit=digest,
            optimization=fit["seconds"],
            fit_job=fit["device"]["job"],
            first=fit["loss"][0],
        )
    return scores, meta


def run(r, kind=None, arm=None, seed=None):
    import torch
    from peft import PeftModel

    dest = folder(r, kind, arm, seed)
    dest.mkdir(parents=True, exist_ok=True)
    x, meta, h = bank.read(r)
    cfg = version(r, x, h, kind, arm, seed) if kind else config(r, h)
    print(dest.name, cfg, flush=True)
    if (dest / "complete.json").is_file():
        print(base.read_parts(x, dest, 0, cfg)[1])
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    m = net.load(r)
    fit_id = None
    if kind is None:
        m.eval()
    elif kind == "rescore":
        upstream, _ = original(r, arm, seed)
        m = PeftModel.from_pretrained(m, str(upstream / "adapter"), is_trainable=False).eval()
    elif (dest / "fit.json").exists():
        _, fit_id = base.verify_fit(cfg, dest)
        m = PeftModel.from_pretrained(m, str(dest / "adapter"), is_trainable=False).eval()
    else:
        scores, source = reference(r, x, h)
        assert source == cfg["reference"]
        steps, z, design = prepare(x, kind, arm, seed)
        assert design == cfg["design"]
        m, fit_id = base.fit(m, x, scores, meta["pad"], cfg, dest, steps, z)
    base.evaluate(m, dest, x, meta["pad"], cfg, fit_id, 0)
    print("verified", dest.name, base.read_parts(x, dest, 0, cfg)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=t.MODELS)
    p.add_argument("kind", nargs="?", choices=KINDS)
    p.add_argument("arm", nargs="?", choices=ARMS)
    p.add_argument("seed", nargs="?", type=int, choices=t.SEEDS)
    a = p.parse_args()
    run(a.model, a.kind, a.arm, a.seed)
