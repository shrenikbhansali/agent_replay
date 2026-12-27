"""Apply the four public scalar estimators and their four PPO descendants."""

import argparse
from itertools import chain
import os
import time
from pathlib import Path
import numpy as np

from tiebench import load_json, save_json, sha256_file, hx, git_head_sha
from . import reward_models as m, fine_score as fine, uf_network as net

WIDTH = 96


def plan(name, docs, precision):
    spec = m.manifest()[name]
    size = np.diff(docs["offset"])
    cap = 4096 if name in ("rm70", "uf70") else 12288
    schedule = list(net.batches(range(len(size)), size, cap, card=32))
    assert sorted(chain.from_iterable(schedule)) == list(range(len(size)))
    fixed = [int(schedule[i][0]) for i in np.linspace(0, len(schedule) - 1, 24).astype(int)]
    extra = (
        np.random.default_rng(146921)
        .choice(np.setdiff1d(np.arange(len(size)), fixed), size=24, replace=False)
        .tolist()
    )
    inputs = dict(
        name=name,
        precision=precision,
        protocol=m.DIGEST,
        manifest=m.SOURCES,
        revision=spec["revision"],
        data=m.BANK,
        schedule=hx(schedule),
        scoring=sha256_file(__file__),
        loading=sha256_file(m.__file__),
        dependency=[sha256_file(v.__file__) for v in (net, fine, fine.old)],
        cap=cap,
        anchors=hx([fixed, extra]),
    )
    return inputs, schedule, fixed, extra


def scalar(model, table, q, n):
    """Forward each right-padded causal prefix and gather the two last real positions."""
    import torch

    ids = torch.as_tensor(table, device=model.device, dtype=torch.long)
    sizes = torch.as_tensor(n, device=ids.device, dtype=torch.long)
    states = model.model(input_ids=ids, use_cache=False).last_hidden_state
    ix = torch.arange(len(n), device=ids.device)
    return (
        model.score(torch.stack([states[ix, sizes - 1], states[ix, sizes - 2]], dim=1))
        .squeeze(-1)
        .float()
    )


def anchor(model, docs, indexes, reward):
    import torch

    vals = []
    for i in indexes:
        x, q, n = fine.examples(docs, [i])
        if reward:
            one = torch.as_tensor(x, device=model.device, dtype=torch.long)
            vals.append(
                [
                    float(model(input_ids=one[:, : n[0] - k], use_cache=False).logits.item())
                    for k in (0, 1)
                ]
            )
        else:
            vals.append(fine.old.anchor(model, x[0], q[0], n[0]).astype(float).tolist())
    return vals


def assess(reward, scores, observed, docs, ix):
    target = np.asarray(observed, float)
    if not reward:
        return fine.assess(scores, target, docs, ix)
    assert target.shape == (len(ix), 2) and np.isfinite(target).all()
    diff = abs(scores[ix] - target)
    return dict(
        count=len(ix),
        maximum=diff.max(0).tolist(),
        mean=diff.mean(0).tolist(),
        valid=bool(diff.max() < 0.10),
    )


def chunk(root, cfg, j, groups):
    sig = hx([cfg, j, groups])
    return sig, root / ("part_" + sig + ".npz")


def read_chunk(sig, path, count):
    with np.load(path, allow_pickle=False) as part:
        assert str(part["key"]) == sig
        a = part["scores"]
        assert a.shape == (count, 2) and np.isfinite(a).all()
        return a, str(part["job"])


def load(name, docs, precision="fp16", verify=False):
    root = m.LOCAL / precision / name
    r = load_json(root / "complete.json")
    key = sha256_file(root / "complete.json")
    cfg, schedule, fixed, extra = plan(name, docs, precision)
    assert cfg == r["config"] and len(schedule) == r["batches"]
    reward = name in m.RM
    assert sha256_file(root / "scores.npy") == r["sha"]
    spec = m.manifest()[name]
    assert r["weights"]["verified"] == {
        f: v["sha256"] for f, v in spec["files"].items() if f.endswith((".bin", ".safetensors"))
    }
    assert r["conversion"]["overflow"] == 0 and r["conversion"]["peak"] <= 2**-25
    scores = np.load(root / "scores.npy", allow_pickle=False)
    assert scores.shape == (len(docs["q"]), 2) and np.isfinite(scores).all()
    assert reward or scores.max() <= 1e-6
    for k, ix in (("native", fixed + extra), ("bfloat", extra)):
        z = assess(reward, scores, r[k], docs, ix)
        assert z == r[k + "_test"] and (k == "bfloat" or z["valid"]), (k, z)
    if verify:
        jobs = set()
        for j in range(0, len(schedule), WIDTH):
            groups = schedule[j : j + WIDTH]
            ids = sum(groups, [])
            a, job = read_chunk(*chunk(root, cfg, j, groups), len(ids))
            assert np.array_equal(a, scores[ids])
            jobs.add(job)
        assert sorted(jobs) == r["jobs"]
        assert os.environ["SLURM_JOB_ID"] not in jobs | {r["end_job"]}
        evidence = {
            k: r[k]
            for k in (
                "config",
                "weights",
                "conversion",
                "native_test",
                "bfloat_test",
                "runtime",
                "device",
                "jobs",
                "end_job",
                "sha",
                "batches",
                "source",
            )
        }
        evidence.update(verified=True, receipt=key)
        path = m.OUT / precision / (name + ".json")
        if path.is_file():
            assert load_json(path) == evidence
        else:
            save_json(path, evidence)
    return scores, key


def execute(name, precision, local):
    import torch

    t0 = time.monotonic()
    docs = m.data.load(False)[0]
    cfg, schedule, fixed, extra = plan(name, docs, precision)
    root = m.LOCAL / precision / name
    root.mkdir(parents=True, exist_ok=True)
    if (root / "complete.json").exists():
        print("Verified", load(name, docs, precision)[1])
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_cudnn_sdp(False)
    print(cfg, flush=True)
    model, weights = m.network(name, local)
    reward = name in m.RM
    with torch.inference_mode():
        bfloat = anchor(model, docs, extra, reward)
        conversion = fine.convert(model, precision)
        assert conversion["peak"] <= 2**-25
        torch.cuda.empty_cache()
        native = anchor(model, docs, fixed + extra, reward)
        score = scalar if reward else fine.masked
        a = np.full((len(docs["q"]), 2), np.nan)
        jobs = set()
        t1 = time.monotonic()
        for j in range(0, len(schedule), WIDTH):
            groups = schedule[j : j + WIDTH]
            ids = sum(groups, [])
            sig, path = chunk(root, cfg, j, groups)
            if not path.exists():
                for ix in groups:
                    a[ix] = score(model, *fine.examples(docs, ix)).double().cpu().numpy()
                assert np.isfinite(a[ids]).all()
                staged = path.with_suffix(".stage.npz")
                np.savez(staged, key=sig, job=os.environ["SLURM_JOB_ID"], scores=a[ids])
                os.replace(staged, path)
            a[ids], job = read_chunk(sig, path, len(ids))
            jobs.add(job)
            print(name, j, len(schedule), round(time.monotonic() - t1, 1), flush=True)
    assert np.isfinite(a).all()
    x = assess(reward, a, native, docs, fixed + extra)
    y = assess(reward, a, bfloat, docs, extra)
    print("Native unpadded", x, "BF16 sensitivity", y, flush=True)
    np.save(root / "temporary.npy", a, allow_pickle=False)
    os.replace(root / "temporary.npy", root / "scores.npy")
    receipt = dict(
        config=cfg,
        weights=weights,
        conversion=conversion,
        batches=len(schedule),
        native=native,
        bfloat=bfloat,
        native_test=x,
        bfloat_test=y,
        jobs=sorted(jobs),
        source=git_head_sha(),
        end_job=os.environ["SLURM_JOB_ID"],
        device=torch.cuda.get_device_name(),
        runtime=dict(
            stage=t1 - t0, scoring=time.monotonic() - t1, peak=torch.cuda.max_memory_allocated()
        ),
        sha=sha256_file(root / "scores.npy"),
    )
    save_json(root / "complete.json", receipt)
    print("Verified", load(name, docs, precision)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=m.NAMES)
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--local", type=Path)
    a = p.parse_args()
    execute(a.name, a.precision, a.local)
