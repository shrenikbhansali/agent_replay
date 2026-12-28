"""Validate same-instance free replies, fit digests and complete path scores."""

from collections import Counter
from pathlib import Path
import argparse
import os

from tiebench import load_json, save_json, model_path, sha256_file
import numpy as np
from . import mode_likelihood as fit
from . import mode_run as d


def winner(logp):
    q = np.sort(logp, axis=-1)
    margin = q[..., -1] - q[..., -2]
    return np.where(margin > 0, np.argmax(logp, axis=-1), -1), margin


def paths(logp):
    assert logp.shape[-2:] == (4, 2) and np.isfinite(logp).all()
    assert logp.max() <= 1e-6
    flat = logp.reshape(*logp.shape[:-2], 8)
    maximum, gap = winner(flat)
    marginal = np.logaddexp.reduce(logp, axis=-2)
    program, body_gap = winner(marginal)
    mass = np.exp(np.logaddexp.reduce(marginal, axis=-1))
    return dict(
        maximum=maximum, program=program, mass=mass, margin=gap, body_margin=body_gap
    )


def free_ids(output, heads, bodies, stop, cap):
    ids = np.full((len(bodies), 2), -1)
    flags = np.zeros_like(ids, bool)
    heading = np.full_like(ids, -1)
    assert len(output) == 2 and all(len(v) == len(bodies) for v in output)
    for i, pair in enumerate(bodies):
        known = {
            tuple(h + answer): 2 * a + b
            for a, h in enumerate(heads)
            for b, answer in enumerate(pair)
        }
        for f in range(2):
            reply = output[f][i]
            assert 0 < len(reply) <= cap and all(
                type(u) is int and u >= 0 for u in reply
            )
            assert stop not in reply[:-1]
            flags[i, f] = reply[-1] != stop
            assert not flags[i, f] or len(reply) == cap
            if reply[:2] in heads:
                heading[i, f] = heads.index(reply[:2])
            if len(known) == 8:
                ids[i, f] = known.get(tuple(reply), -1)
                if ids[i, f] >= 0:
                    assert ids[i, f] // 2 == heading[i, f]
    return ids, heading, flags


def anchors(t, native):
    v = t[fit.anchors(len(t)), :, :, :, 0]
    assert v.shape == native[..., 0].shape == (4, 2, 4, 2)
    z = native[..., 0]
    a = paths(v)
    b = paths(z)
    err = abs(v - z)
    return dict(
        scored=err.size,
        average=float(err.mean()),
        largest=float(err.max()),
        maximum_disagree=int((a["maximum"] != b["maximum"]).sum()),
        marginal_disagree=int((a["program"] != b["program"]).sum()),
    )


def panel(folder, record, task, tok):
    cfg = record["config"]["training"]
    prefixes, h, b, labels, clusters, meta = fit.data(task, cfg, tok)
    selected = record["tasks"][task]
    assert selected["data"] == meta
    name = task + "_" + record["job"]
    score = folder / (name + ".npz")
    free = folder / (name + ".json")
    assert selected["score_sha"] == sha256_file(score)
    assert selected["free_sha"] == sha256_file(free)
    with np.load(score, allow_pickle=False) as store:
        values = store["values"]
        native = store["anchors"]
    assert values.shape == (len(b), 2, 4, 2, 4)
    assert np.isfinite(values).all() and values.max() <= 1e-6
    assert (values[..., 0] <= values[..., 1] + 1e-6).all()
    assert (values[..., 0] <= values[..., 2] + 1e-6).all()
    current = paths(values[..., 0])
    ids, first, flags = free_ids(load_json(free), h, b, tok.eos_token_id, cfg["cap"])
    informative = np.array([p[0] != p[1] for p in b])[:, None]
    peak = current["maximum"]
    body = current["program"]
    for v in (peak, body):
        v[~informative[:, 0]] = -1
    mass = current["mass"]
    mass[~informative[:, 0]] /= 2
    match = ids[..., None] == np.arange(8)
    top = (values[..., 3] == 0).reshape(len(b), 2, 8)
    meta = dict(
        n=meta["n"],
        identical=meta["identical"],
        calls=len(b) * 2,
        capped=int(flags.sum()),
        off_list=int((ids < 0).sum()),
        copy_not_top=int(np.sum(match & ~top)),
        top_not_copy=int(np.sum(top & ~match)),
        maximum_ok=int(((peak >= 0) & (peak % 2 == labels[:, None])).sum()),
        maximum_tied=int((peak < 0).sum()),
        marginal_ok=int((body == labels[:, None]).sum()),
        marginal_tied=int((body < 0).sum()),
        min_mass=float(mass.min()),
        mean_mass=float(mass.mean()),
        median_mass=float(np.median(mass)),
        high_mass=int((mass >= 0.5).sum()),
        maximum_mass=float(mass.max()),
        above_one=int((mass > 1 + 1e-5).sum()),
        heading=dict(Counter(str(v) for v in first.ravel())),
        anchors=anchors(values, native),
    )
    return dict(**current, greedy=ids, heading=first), meta, clusters


def card(mode, reader, arm, seed):
    return fit.OUT / "checks" / f"{mode}_{reader}_{arm}_{seed}.json"


def load(mode, reader, arm, seed):
    folder, contract = fit.trial(mode, reader, arm, seed)
    record = load_json(folder / "complete.json")
    assert record["config"] == contract and record["job"].isdecimal()
    return folder, contract, record


def check(mode, reader, arm, seed, read=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    folder, cfg, rec = load(mode, reader, arm, seed)
    job = os.environ["SLURM_JOB_ID"]
    assert job != rec["job"]
    stats = rec["train"]
    _, plan = d.training(cfg["training"], tok)
    assert stats["contract"] == plan and stats["initial"] != stats["final"]
    assert len(stats["losses"]) == plan["steps"] and np.isfinite(stats["losses"]).all()
    panels = {}
    for task in d.SPLITS[mode]:
        _, meta, _ = panel(folder, rec, task, tok)
        panels[task] = meta
        print(task, meta)
    out = dict(
        job=rec["job"],
        source=sha256_file(folder / "complete.json"),
        initial=stats["initial"],
        final=stats["final"],
        config=cfg,
        panels=panels,
        checker=sha256_file(Path(__file__)),
        seconds=rec["seconds"],
        software=rec["software"],
        device=rec["gpu"],
    )
    destination = card(mode, reader, arm, seed)
    if not read and not destination.exists():
        save_json(destination, dict(out, checker_job=job))
    proof = load_json(destination)
    assert proof.pop("checker_job") != rec["job"] and proof == out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=d.SPLITS)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("arm", choices=d.ARMS)
    p.add_argument("seed", type=int, choices=d.SEEDS)
    p.add_argument("--read", action="store_true")
    check(**vars(p.parse_args()))
