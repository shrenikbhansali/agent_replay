"""Preference assignments in matched and order-reversed DPO histories."""

import argparse
import hashlib
import time
import numpy as np

from tiebench import hx, sha256_file, save_json, load_json
from . import ROOT, RUN, REPORT
from . import uf_dpo as core, uf_network as net, uf_bank as h4, uf_design as d
from . import context_fit as hs, sequence_fit as seq

TRIAL = "a0612851b01b42495ab74cf9942a24b192d71444c37786f2e2971aad7ac9f295"
HASH = "a5c8f013ec3f09c2ee4f299d567516291cce3ddb6edccbae5e9f14a2fdabf144"
KEY = ROOT / "prereg/v4_rewrites_salts.json"
SEEDS = dict(uf=d.SEEDS, hs=hs.t.SEEDS)
STAGES = dict(
    one=("A", "B"), last=("BA", "AB"), common=("BAE", "ABE"), repeat=("AA", "BB")
)
CHAINS = sum(STAGES.values(), ())
OUT = REPORT / "rewrites"


def folder(reader, task, seed, chain):
    assert seed in SEEDS[task] and chain in CHAINS and reader in d.MODELS
    return RUN / "rewrites" / reader / task / (chain + "_" + str(seed))


def signs(mask, seed):
    assert (
        sha256_file(ROOT / "prereg/v4_rewrites.md") == TRIAL
        and sha256_file(KEY) == HASH
    )
    salts = load_json(KEY)[str(seed)]
    assert set(salts) == set("ABC") and len(set(salts.values())) == 3
    ids = np.flatnonzero(mask).tolist()
    assert mask.dtype == bool and len(ids) % 2 == 0 and 0 < len(ids) < len(mask)
    z = {}
    for k, s in salts.items():
        rank = sorted(
            ids, key=lambda i: hashlib.sha256(f"{s}|{i}".encode("ascii")).digest()
        )
        y = np.ones(len(mask), np.float32)
        y[rank[len(ids) // 2 :]] = -1
        z[k] = y
        assert y[mask].sum() == 0 and np.all(y[~mask] == 1)
    z["E"] = (~mask).astype(np.float32)
    return z


def verify_design(mask, z):
    a, b = z["A"], z["B"]
    assert np.array_equal(mask, z["E"] == 0)
    assert np.all((a == b) | mask)
    cells = [
        [int(((a == i) & (b == j) & mask).sum()) for j in [1, -1]] for i in [1, -1]
    ]
    views = {s: h4.sha_array(y) for s, y in z.items()}
    return dict(
        changed=int((a != b).sum()), total=int(mask.sum()), cells=cells, labels=views
    )


def design_table():
    masks = {
        "uf": np.array([x["tie"] for x in d.read("natural")], bool),
        "hs": np.arange(7164 + 955) < 7164,
    }
    results = {}
    for key, mask in masks.items():
        assert int(mask.sum()) == dict(uf=1942, hs=7164)[key]
        results[key] = {
            str(seed): verify_design(mask, signs(mask, seed)) for seed in SEEDS[key]
        }
    return dict(protocol=TRIAL, salts=HASH, arms=results)


def check_schedule(steps, z):
    """Two paths have the same objective at EVERY corresponding minibatch."""
    assert len(steps) == 512 and all(len(sum(bs, [])) == 32 for bs in steps)
    idx = np.asarray([i for batch in steps for block in batch for i in block])
    assert np.all(np.bincount(idx, minlength=len(z["A"])) > 0)
    rate = np.repeat([net.lr(j, 512) for j in range(512)], 32)
    result = {}
    for name in ("last", "common"):
        one, two = STAGES[name]
        a = seq.objective(z, one)[idx]
        b = seq.objective(z, two)[idx]
        assert np.array_equal(a, b) and np.array_equal(
            a * rate[:, None], b * rate[:, None]
        )
        result[name] = dict(
            objective=h4.sha_array(a), weighted=h4.sha_array(a * rate[:, None])
        )
    return dict(
        matches=result,
        occurrences=h4.sha_array(idx),
        sequence=hx(steps),
        lr=h4.sha_array(rate),
        visits=len(idx),
    )


def groups(x, pairs):
    # Group by actual prefix tokens. Coalescing identical clipped prefixes errs
    # toward fewer clusters. Exact source keys are used as well where available.
    return np.array(
        [
            hashlib.sha256(
                np.asarray(
                    x["tokens"][x["offset"][i] : x["offset"][i] + x["q"][i]],
                    dtype="<i4",
                ).tobytes()
            ).hexdigest()
            for i in pairs[:, 0]
        ]
    )


def inputs(reader, task):
    if task == "uf":
        x, rec, pack = h4.load(reader)
        reference, ref = core.reference(x, reader, pack)
        pairs = x["natural"]
        mask = np.array([v["tie"] for v in d.read("natural")], bool)
        assert len(pairs) == len(mask) == 16384 and mask.sum() == 1942
        valid = x["strict"]
        assert len(valid) == 1728
        train_groups = groups(x, pairs)
        valid_groups = d.h.load_pairs("strict")[2]
        domain = "natural"
    else:
        assert task == "hs"
        x, rec, pack = hs.bank.read(reader)
        reference, ref = hs.reference(reader, x, pack)
        pairs = x["visit"]
        mask = np.arange(len(pairs)) < len(x["inverted"])
        assert len(pairs) == 8119 and mask.sum() == 7164
        valid = x["valid"]
        assert len(valid) == 1783
        train_groups = x["group"][pairs[:, 0]]
        valid_groups = x["group"][valid[:, 0]]
        domain = "visit"
    assert len(valid_groups) == len(valid)
    assert len(reference) == len(x["q"])
    selected = np.unique(np.concatenate([pairs.ravel(), valid.ravel()]))
    assert np.isfinite(reference[selected]).all()
    derived = compact(x, selected)
    assert np.array_equal(derived["q"], x["q"][selected])
    return dict(
        reader=reader,
        task=task,
        data=x,
        doc=derived,
        selection=selected,
        pack=pack,
        ref=reference,
        manifest=ref,
        pad=rec["pad"],
        mask=mask,
        domain=domain,
        pairs=pairs,
        test=valid,
        train_groups=train_groups,
        valid_groups=valid_groups,
    )


def compact(x, selected):
    tokens, off = x["tokens"], x["offset"]
    ends = off[selected + 1]
    starts = off[selected]
    return dict(
        tokens=np.concatenate([tokens[i:j] for i, j in zip(starts, ends, strict=True)]),
        q=x["q"][selected],
        offset=np.r_[0, np.cumsum(ends - starts, dtype=np.int64)],
    )


def plan(ctx, seed):
    task = ctx["task"]
    assert seed in SEEDS[task]
    if task == "uf":
        steps, init, _ = core.prepare(ctx["data"], "natural", 0, 1, seed, ctx["reader"])
    else:
        steps, init, _ = hs.prepare(ctx["data"], "full", "min", seed)
    assert (init == 1).all()
    z = signs(ctx["mask"], seed)
    over = verify_design(ctx["mask"], z)
    assert over == load_json(OUT / "assignments.json")["arms"][task][str(seed)]
    proof = check_schedule(steps, z)
    return dict(steps=steps, signs=z, proof=proof, design=over, seed=seed)


def config(ctx, p, chain, prior):
    assert (prior is None) == (len(chain) == 1)
    return dict(
        protocol=TRIAL,
        salts=HASH,
        reader=ctx["reader"],
        task=ctx["task"],
        chain=chain,
        domain=ctx["domain"],
        seed=p["seed"],
        pack=ctx["pack"],
        reference=ctx["manifest"],
        previous=prior,
        selection=h4.sha_array(ctx["selection"]),
        design=p["design"],
        proof=p["proof"],
        rate=net.RATE,
        beta=net.BETA,
        batch=net.BATCH,
        method=sha256_file(__file__),
        engine=[sha256_file(v.__file__) for v in [core, net, hs, seq]],
    )


def locate(ctx, p, chain):
    return folder(ctx["reader"], ctx["task"], p["seed"], chain)


def lineage(ctx, p, chain):
    prior = None
    for j in range(1, len(chain)):
        path = locate(ctx, p, chain[:j])
        cfg = config(ctx, p, chain[:j], prior)
        info, digest = core.verify_fit(cfg, path)
        if prior is not None:
            assert info["initial"] == prior["final"]
        prior = dict(fit=digest, final=info["final"])
    return prior, config(ctx, p, chain, prior)


def verify(ctx, p, chain):
    dest = locate(ctx, p, chain)
    prior, cfg = lineage(ctx, p, chain)
    y, digest = core.read_parts(ctx["doc"], dest, 0, cfg)
    info, fit = core.verify_fit(cfg, dest)
    done = load_json(dest / "complete.json")
    assert done["fit"] == fit
    if prior:
        assert info["initial"] == prior["final"]
    else:
        assert abs(info["loss"][0] - np.log(2)) < 0.01
    scores = np.full(len(ctx["ref"]), np.nan)
    scores[ctx["selection"]] = y
    return scores, dict(
        fit=fit,
        score=digest,
        initial=info["initial"],
        final=info["final"],
        optimization=info["seconds"],
        evaluation=done["seconds"],
        jobs=sorted(
            set(done["jobs"]) | {info["device"]["job"], done["completed_by"]["job"]}
        ),
        early=float(np.mean(info["loss"][:16])),
        late=float(np.mean(info["loss"][-16:])),
    )


def continue_fit(model, ctx, p, cfg, chain, dest, prior):
    start = time.monotonic()
    policy = seq.restore(model, locate(ctx, p, chain[:-1]), p["seed"], prior["final"])
    opt = net.optimizer(policy)
    assert not opt.state
    stats = []
    y = p["signs"][chain[-1]]
    for j, groups in enumerate(p["steps"]):
        stats.append(
            net.update(
                policy,
                opt,
                ctx["data"],
                ctx["domain"],
                groups,
                net.lr(j, 512),
                ctx["ref"],
                y,
                ctx["pad"],
            )
        )
        if j in (0, 7) or j % 32 == 31:
            print(
                chain,
                j + 1,
                np.mean(stats[-32:], axis=0)[0],
                time.monotonic() - start,
                flush=True,
            )
    assert np.isfinite(stats).all()
    loss, norm = map(list, zip(*stats, strict=True))
    final = net.weights(policy)
    policy.save_pretrained(
        str(dest / "adapter"), save_embedding_layers=False, safe_serialization=True
    )
    obj = dict(
        config=cfg,
        device=core.information(),
        initial=prior["final"],
        final=final,
        loss=loss,
        norm=norm,
        adapter=core.digest(dest),
        seconds=time.monotonic() - start,
    )
    fit = save_json(dest / "fit.json", obj)
    policy.gradient_checkpointing_disable()
    policy.eval()
    return policy, fit


def execute(reader, task, seed, chain):
    import torch
    from peft import PeftModel

    torch.backends.cuda.matmul.allow_tf32 = True
    ctx = inputs(reader, task)
    p = plan(ctx, seed)
    dest = locate(ctx, p, chain)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").is_file():
        verify(ctx, p, chain)
        return
    prior, cfg = lineage(ctx, p, chain)
    print(dest.name, cfg, flush=True)
    model = net.load(reader)
    if (dest / "fit.json").is_file():
        _, fit = core.verify_fit(cfg, dest)
        policy = PeftModel.from_pretrained(
            model, str(dest / "adapter"), is_trainable=False
        ).eval()
    elif prior is None:
        policy, fit = core.fit(
            model,
            ctx["data"],
            ctx["ref"],
            ctx["pad"],
            cfg,
            dest,
            p["steps"],
            p["signs"][chain],
        )
    else:
        policy, fit = continue_fit(model, ctx, p, cfg, chain, dest, prior)
    core.evaluate(policy, dest, ctx["doc"], ctx["pad"], cfg, fit, 0)
    print("complete", verify(ctx, p, chain)[1], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    s = a.add_subparsers(dest="action", required=True)
    s.add_parser("assign")
    cmd = s.add_parser("fit")
    cmd.add_argument("reader", choices=d.MODELS)
    cmd.add_argument("task", choices=SEEDS)
    cmd.add_argument("seed", type=int)
    cmd.add_argument("chain", choices=CHAINS)
    x = a.parse_args()
    if x.action == "assign":
        v = design_table()
        f = OUT / "assignments.json"
        if f.is_file():
            assert load_json(f) == v
        else:
            save_json(f, v)
        print({k: [z["cells"] for z in w.values()] for k, w in v["arms"].items()})
    else:
        execute(x.reader, x.task, x.seed, x.chain)
