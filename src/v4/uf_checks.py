"""Read back each DPO artifact from raw scores and verify paired exposure."""

import os
import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import uf_design as d
from . import uf_bank as b
from . import uf_dpo as net


def certify(path, report, jobs, check):
    if check and not path.exists():
        verifier = os.environ["SLURM_JOB_ID"]
        assert verifier not in jobs
        save_json(path, dict(report, verifier=verifier))
    record = load_json(path)
    assert record.pop("verifier") not in jobs and record == report
    return sha256_file(path)


def common(reader, check=True):
    data, rec, pack = b.load(reader, certify=check)
    verify = load_json(b.PUBLIC / reader / "data.json")
    assert verify == dict(record=rec, input=pack, verified=True)
    ref, manifest = net.reference(data, reader, pack)
    receipt = load_json(b.HOME / reader / "ref/complete.json")
    jobs = set(receipt["jobs"]) | {rec["job"]}
    report = dict(
        verified=True, input=manifest, reference=b.sha_array(ref), pack=pack, metadata=receipt
    )
    path = b.PUBLIC / reader / "reference.json"
    identity = certify(path, report, jobs, check)
    offset = rec["sizes"]["train"]
    sizes = rec["sizes"]
    indices = {}
    for task in d.TASKS:
        end = offset + sizes[task]
        ix = data[task] - offset
        assert ix.min() >= 0 and ix.max() < end - offset
        if task in d.banks.FRAMES:
            pairs = d.banks.load_frame(task, "pairs")
            assert np.array_equal(np.array([r["which"] for r in pairs]), ix)
        else:
            assert np.array_equal(ix, np.arange(sizes[task]).reshape(-1, 2))
        indices[task] = slice(offset, end)
        offset = end
    return dict(
        reader=reader,
        data=data,
        rec=rec,
        ref=ref,
        manifest=manifest,
        pack=pack,
        id=identity,
        indices=indices,
        verified={},
        labels={},
        receipts={"reference": identity},
        check=check,
    )


def arm(ctx, domain, rule, orient, seed):
    reader = ctx["reader"]
    folder = net.resolve(reader, domain, rule, orient, seed)
    data = ctx["data"]
    _, sign, cert = net.prepare(data, domain, rule, orient, seed, reader)
    cfg = net.config(reader, ctx["pack"], ctx["manifest"], domain, rule, orient, seed, cert)
    start = ctx["rec"]["sizes"]["train"]
    scores, source = net.read_parts(data, folder, start, cfg)
    fit_record, fit = net.verify_fit(cfg, folder)
    rec = load_json(folder / "complete.json")
    assert fit == rec["fit"]
    jobs = set(rec["jobs"]) | {fit_record["device"]["job"]}
    # Labels are the only fields that may vary across matched training assignments.
    pair = {k: v for k, v in cert.items() if k != "labels"}
    pair["init"] = fit_record["initial"]
    assert ctx["verified"].setdefault((domain, seed), pair) == pair
    meta = dict(
        verified=True,
        manifest=source,
        fit=fit,
        config=cfg,
        scoring=rec["seconds"],
        jobs=sorted(jobs),
        initial=fit_record["initial"],
        final=fit_record["final"],
        training=fit_record["seconds"],
        gpu=fit_record["device"]["gpu"],
        loss_first=float(np.mean(fit_record["loss"][:16])),
        loss_last=float(np.mean(fit_record["loss"][-16:])),
        scores=b.sha_array(scores[start:]),
    )
    path = b.PUBLIC / reader / "checks" / (folder.name + ".json")
    ctx["receipts"][folder.name] = certify(path, meta, jobs, ctx["check"])
    ctx["labels"][domain, rule, orient, seed] = sign
    print("checked", reader, folder.name, meta["loss_first"], meta["loss_last"], flush=True)
    return scores


def paired(ctx, domain, rule, seed):
    assert rule is not None
    vals = [arm(ctx, domain, rule, s, seed) for s in (1, -1)]
    signs = np.stack([ctx["labels"][domain, rule, s, seed] for s in (1, -1)])
    ties = np.array([row["tie"] for row in d.read(domain)], bool)
    assert np.all(signs[:, ~ties] == 1) and np.all(signs[0, ties] == -signs[1, ties])
    assert np.all(abs(signs[:, ties]) == 1)
    return np.stack(vals)


def frame(ctx, t):
    sl = ctx["indices"][t]
    data = ctx["data"]
    l = (np.diff(data["offset"]) - data["q"])[sl]
    return data[t] - sl.start, ctx["ref"][sl], l, data["clip"][sl]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.MODELS)
    p.add_argument("--domain", choices=d.DOMAINS)
    p.add_argument("--rule", type=int)
    p.add_argument("--seed", type=int, choices=d.SEEDS, default=d.SEEDS[0])
    a = p.parse_args()
    ctx = common(a.reader, True)
    if a.domain and a.rule is not None:
        paired(ctx, a.domain, a.rule, a.seed)
    elif a.domain:
        arm(ctx, a.domain, None, 1, a.seed)
    print(ctx["receipts"])
