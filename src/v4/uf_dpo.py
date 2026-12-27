"""Matched DPO training on natural and source-disjoint H4 comparisons."""

import argparse
import time
import os
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file, git_head_sha
from . import uf_bank as b
from . import uf_network as nn
from . import uf_design as d
from . import uf_terminal as terminal

CHUNK = 2048


def key(domain, rule, orient, seed):
    assert domain in d.DOMAINS and seed in d.SEEDS
    if rule is None:
        assert orient == 1
        sign = "soft"
    else:
        assert orient in (1, -1)
        if domain == "natural":
            assert rule in (0, terminal.RULE)
        else:
            assert 1 <= rule <= 10
        sign = f"{rule:02d}" + ("p" if orient == 1 else "n")
    return f"{domain}_{sign}_{seed}"


def resolve(reader, domain, rule, orient, seed):
    name = key(domain, rule, orient, seed)
    assert reader in d.MODELS
    return b.HOME / reader / name


def forecast(reader, domain, rule):
    if domain == "bridge" and rule is not None and rule > 7:
        source = b.PUBLIC / reader / "forecast.json"
        r = load_json(source)
        assert r["design"] == b.FROZEN and r["reader"] == reader and r["complete"]
        assert r["held"] == d.CUTS[7:]
        return sha256_file(source)
    return None


def prepare(data, domain, rule, orient, seed, reader=None):
    if rule == terminal.RULE:
        assert domain == "natural"
        return terminal.prepare(data, reader, orient, seed)
    enrolled = d.read(domain)
    order, sign = d.assignment(enrolled, domain, rule, orient, seed)
    known = load_json(d.LOCK)["panels"][domain]
    if str(seed) in known["order"]:
        assert hx(order) == known["order"][str(seed)]
    steps = list(nn.training_steps(data, domain, order))
    assert len(steps) == 512
    flags = np.array([z["tie"] for z in enrolled], bool)
    actual = []
    for step in steps:
        ids = sum(step, [])
        labels = d.verify_batch([enrolled[k] for k in ids], domain, rule, orient)
        assert labels == [sign[k] for k in ids]
        actual += ids
    assert sorted(actual) == list(range(d.COUNT))
    strict = [i for i in actual if not flags[i]]
    tie = [i for i in actual if flags[i]]
    same = data["offset"]
    positions = data[domain]
    assert len(tie) == known["ties"]
    cert = dict(
        order=hx(order),
        microbatches=hx(steps),
        strict=hx([[i, sign[i]] for i in strict]),
        ties=hx(tie),
        labels=hx([[i, sign[i]] for i in tie]),
        n_ties=len(tie),
        position=b.sha_array(positions),
        n_strict=len(strict),
        tokens=int(np.diff(same)[positions].sum()),
        steps=len(steps),
        n_micro=sum(map(len, steps)),
    )
    return steps, np.array(sign, np.float32), cert


def config(reader, packed, reference, domain, rule, orient, seed, proof):
    return dict(
        reader=reader,
        inputs=packed,
        reference=reference,
        domain=domain,
        rule=rule,
        orientation=orient,
        seed=seed,
        schedule=proof,
        model=sha256_file(nn.__file__),
        script=sha256_file(__file__),
        design=b.FROZEN,
        beta=nn.BETA,
        batch=nn.BATCH,
        rate=nn.RATE,
        chunk=CHUNK,
        prediction=forecast(reader, domain, rule) if domain else None,
        terminal=sha256_file(terminal.__file__) if rule == terminal.RULE else None,
    )


def digest(folder):
    return {
        k: sha256_file(folder / "adapter" / k)
        for k in ["adapter_model.safetensors", "adapter_config.json"]
    }


def information():
    import torch, peft, transformers

    return dict(
        job=os.environ["SLURM_JOB_ID"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        peft=peft.__version__,
        transformers=transformers.__version__,
        commit=git_head_sha(),
    )


def fit(model, data, ref, pad, cfg, folder, phases, sign):
    import torch

    start = time.monotonic()
    policy = nn.adapt(model, cfg["seed"])
    record = dict(config=cfg, device=information(), initial=nn.weights(policy))
    opt = nn.optimizer(policy)
    losses = []
    norms = []
    for step, groups in enumerate(phases):
        rate = nn.lr(step, len(phases))
        loss, norm = nn.update(policy, opt, data, cfg["domain"], groups, rate, ref, sign, pad)
        assert np.isfinite(loss) and np.isfinite(norm)
        losses.append(loss)
        norms.append(norm)
        if step in (0, 7) or (step + 1) % 32 == 0:
            print(
                folder.name,
                step + 1,
                len(phases),
                "avg32",
                np.mean(losses[-32:]),
                "time",
                round(time.monotonic() - start, 2),
                "maxGB",
                round(torch.cuda.max_memory_allocated() / 1e9, 3),
                flush=True,
            )
    record.update(final=nn.weights(policy), loss=losses, norm=norms)
    assert record["final"]["digest"] != record["initial"]["digest"]
    policy.save_pretrained(
        str(folder / "adapter"), save_embedding_layers=False, safe_serialization=True
    )
    record.update(adapter=digest(folder), seconds=time.monotonic() - start)
    done = save_json(folder / "fit.json", record)
    policy.gradient_checkpointing_disable()
    policy.eval()
    return policy, done


def verify_fit(cfg, folder):
    rec = load_json(folder / "fit.json")
    assert rec["config"] == cfg and digest(folder) == rec["adapter"]
    assert rec["initial"]["parameters"] == rec["final"]["parameters"] > 0
    assert rec["initial"]["digest"] != rec["final"]["digest"]
    y = np.stack([rec["loss"], rec["norm"]])
    assert y.shape == (2, 512) and np.isfinite(y).all() and (y >= 0).all()
    return rec, sha256_file(folder / "fit.json")


def partitions(data, start):
    lengths = np.diff(data["offset"])
    order = np.argsort(lengths[start:], kind="stable") + start
    for i in range(0, len(order), CHUNK):
        yield order[i : i + CHUNK]


def header(cfg, initial, idx, seq):
    return dict(config=hx(cfg), fit=initial, index=idx, order=b.sha_array(seq))


def reader_logps(model, data, ids, pad):
    import torch

    length = np.diff(data["offset"])
    result = np.full(len(length), np.nan)
    with torch.inference_mode():
        for rows in nn.batches(ids, length, nn.EVAL_CAP):
            result[rows] = nn.lp(model, data, rows, pad).cpu().numpy()
    clean = result[ids]
    assert np.isfinite(clean).all() and (clean <= 0).all()
    return clean


def recover_one(path, head, n):
    rec = load_json(path)
    assert rec["header"] == head
    values = np.array(rec["values"], float)
    assert values.shape == (n,) and np.isfinite(values).all() and (values <= 0).all()
    return values, rec["device"]["job"], rec["seconds"]


def evaluate(model, folder, data, pad, cfg, initial, start):
    t = time.monotonic()
    receipts = {}
    jobs = set()
    duration = 0
    env = information()
    for k, seq in enumerate(partitions(data, start)):
        path = folder / f"part_{k:04d}.json"
        head = header(cfg, initial, k, seq)
        if not path.is_file():
            begin = time.monotonic()
            values = reader_logps(model, data, seq, pad)
            save_json(
                path,
                dict(values=values.tolist(), header=head, device=env, seconds=time.monotonic() - begin),
            )
        _, job, seconds = recover_one(path, head, len(seq))
        duration += seconds
        jobs.add(job)
        receipts[path.name] = sha256_file(path)
        print(folder.name, k, len(seq), round(time.monotonic() - t, 2), flush=True)
    save_json(
        folder / "complete.json",
        dict(
            config=cfg,
            fit=initial,
            inputs=receipts,
            completed_by=env,
            first=start,
            total=len(data["q"]) - start,
            jobs=sorted(jobs),
            seconds=duration,
        ),
    )


def read_parts(data, folder, start, cfg):
    done = load_json(folder / "complete.json")
    assert done["config"] == cfg and done["first"] == start and done["total"] == len(data["q"]) - start
    if cfg["domain"]:
        assert done["fit"] == verify_fit(cfg, folder)[1]
    else:
        assert done["fit"] is None
    scores = np.full(len(data["q"]), np.nan)
    seen = set()
    jobs = set()
    seconds = 0
    for k, seq in enumerate(partitions(data, start)):
        path = folder / f"part_{k:04d}.json"
        assert sha256_file(path) == done["inputs"][path.name]
        received, job, elapsed = recover_one(path, header(cfg, done["fit"], k, seq), len(seq))
        assert np.isnan(scores[seq]).all()
        scores[seq] = received
        seen.add(path.name)
        jobs.add(job)
        seconds += elapsed
    assert done["jobs"] == sorted(jobs) and set(done["inputs"]) == seen and seconds == done["seconds"]
    assert np.isfinite(scores[start:]).all() and np.isnan(scores[:start]).all()
    return scores, sha256_file(folder / "complete.json")


def reference(data, reader, packed):
    cfg = config(reader, packed, None, None, None, None, None, None)
    return read_parts(data, b.HOME / reader / "ref", 0, cfg)


def execute(reader, domain=None, rule=None, orient=None, seed=None):
    import torch
    from peft import PeftModel

    data, rec, packed = b.load(reader)
    pad = rec["pad"]
    torch.backends.cuda.matmul.allow_tf32 = True
    if domain is None:
        folder = b.HOME / reader / "ref"
        cfg = config(reader, packed, None, None, None, None, None, None)
        start = 0
    else:
        folder = resolve(reader, domain, rule, orient, seed)
        ref, manifest = reference(data, reader, packed)
        groups, labels, cert = prepare(data, domain, rule, orient, seed, reader)
        cfg = config(reader, packed, manifest, domain, rule, orient, seed, cert)
        start = rec["sizes"]["train"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        print("Already complete", folder.name, read_parts(data, folder, start, cfg)[1])
        return
    print(reader, folder.name, cfg, flush=True)
    model = nn.load(reader)
    if domain is None:
        model.eval()
        initial = None
    elif (folder / "fit.json").exists():
        _, initial = verify_fit(cfg, folder)
        model = PeftModel.from_pretrained(model, str(folder / "adapter"), is_trainable=False).eval()
    else:
        model, initial = fit(model, data, ref, pad, cfg, folder, groups, labels)
    evaluate(model, folder, data, pad, cfg, initial, start)
    print("Verified", folder.name, read_parts(data, folder, start, cfg)[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ["reference", "fit"]:
        s = sub.add_parser(name)
        s.add_argument("reader", choices=d.MODELS)
        if name == "fit":
            s.add_argument("domain", choices=d.DOMAINS)
            s.add_argument(
                "rule",
                help="0 for natural, 1-7 for bridge, 8-10 for withheld, 21 for marker, soft for half labels",
            )
            s.add_argument("orient", type=int, choices=(-1, 1))
            s.add_argument("seed", type=int, choices=d.SEEDS)
    z = p.parse_args()
    if z.action == "reference":
        execute(z.reader)
    else:
        execute(z.reader, z.domain, None if z.rule == "soft" else int(z.rule), z.orient, z.seed)
