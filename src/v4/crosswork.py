"""One model change for two services. Freeze source-only predictions before transfer."""

import argparse
import time
import os
from itertools import product
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file, git_head_sha
from . import RUN, REPORT, ORAL
from .banks import load_panel
from .dual import TASKS, ARMS, SUB
from .report_dual import outcomes, pooled_response
from .forecast import forecast
from .published import panel as sql_panel, public
from .apps_generate import panel as apps_panel

SEEDS = (140401, 140402, 140403)
READERS = ("o37", "qwen3")
ORIG = "gr8"
FIXED = "o37"
MAIN = "ms24"
ALTS = (MAIN, "qwen3", "phi14", "o332")
TARGET = ("public_bird", "spider", "apps")
LOCK = REPORT / "allocation_lock.json"
FOLDER = RUN / "allocation"


def train_path(reader, arm, seed):
    return RUN / "dual" / "main" / f"{reader}_{arm}_{seed}"


def label(reader, arm, seed):
    return f"{reader}_{arm}_{seed}"


def verify_fit(reader, arm, seed):
    folder = train_path(reader, arm, seed)
    path = folder / "complete.json"
    info = load_json(path)
    assert info["args"] == dict(reader=reader, arm=arm, seed=seed, tag="main")
    assert info["stats"]["adapter"] == sha256_file(folder / "adapter/adapter_model.safetensors")
    assert info["sha"] == sha256_file(folder / "scores.json")
    return info, dict(
        stamp=sha256_file(path), adapter=info["stats"]["adapter"], init=info["stats"]["init"]
    )


def load(task, field=None):
    if task in TASKS:
        assert field is None
        return load_panel(task, models=(ORIG, FIXED, *ALTS))
    if task == "apps":
        return apps_panel((ORIG, FIXED, MAIN), field or "pass")
    assert task in TARGET
    return sql_panel(task.removeprefix("public_"), (ORIG, FIXED, MAIN), field or "success")


def recipes(banks, old, choices, replacement):
    """Each value is a pair of percentage-point gains (component in first/last slot)."""
    pair = {}
    xyz = {}
    for t in TASKS:
        p = banks[t]
        x, y, z = (p.ok[k] for k in (ORIG, FIXED, replacement))
        xyz[t] = (x, y, z)
        d = forecast(x, y, z, old[t])
        first = float(1 - choices[t].mean())
        pair[t] = dict(
            conditional=d["pooled"],
            solo=d["solo"],
            coverage=d["oracle_change"],
            half=d["half"],
            position=d["position"],
            by_identity=d["by_identity"],
            preference=(100 * np.array([first, 1.0 - first]) * (z - x).mean()).tolist(),
        )
    pooled = pooled_response(xyz, old)
    for t in TASKS:
        pair[t]["pooled"] = pooled[t].tolist()
    return pair


def freeze():
    assert not LOCK.exists()
    banks = {t: load(t) for t in TASKS}
    base = {t: load_panel(t, models=SUB[t]) for t in TASKS}
    records = {}
    for reader, seed in product(READERS, SEEDS):
        identical = []
        for arm in ARMS:
            verify, link = verify_fit(reader, arm, seed)
            s = verify["stats"]
            identical.append(
                (
                    verify["fit"],
                    verify["eval"],
                    {
                        k: v
                        for k, v in s.items()
                        if k not in ["targets", "last_loss", "adapter", "seconds"]
                    },
                )
            )
            assert identical[0] == identical[-1]
            raw = load_json(train_path(reader, arm, seed) / "scores.json")
            old = {}
            chosen = {}
            for t in TASKS:
                assert verify["eval"][t]["hashes"] == base[t].hashes
                assert all(banks[t].hashes[k] == v for k, v in base[t].hashes.items())
                gr, ch, _ = outcomes(raw[t], base[t], t)
                old[t] = gr[0]
                chosen[t] = ch[0]
            prediction = {m: recipes(banks, old, chosen, m) for m in ALTS}
            records[label(reader, arm, seed)] = dict(provenance=link, forecasts=prediction)
    save_json(
        LOCK,
        dict(
            sources={k: p.hashes for k, p in banks.items()},
            estimates=records,
            protocol=sha256_file(REPORT.parent.parent / "prereg/v4_crosswork.md"),
            engine=sha256_file(__file__),
        ),
    )
    print("source-only predictions", len(records), sha256_file(LOCK))


def training(reader, arm, seed, digest):
    lock = load_json(LOCK)
    assert sha256_file(LOCK) == digest
    key = label(reader, arm, seed)
    info, ref = verify_fit(reader, arm, seed)
    assert lock["estimates"][key]["provenance"] == ref
    return train_path(reader, arm, seed) / "adapter", info, ref


def views(task):
    # Old and one replacement are already scored for each source task.
    if task in TASKS:
        return [c for c in ALTS if c != SUB[task][1]]
    return [ORIG, MAIN]


def messages(t, bank):
    from .paired import stem

    if t in TASKS:
        schema = load_json(ORAL / "e23_c2/sql_schemas.json") if t == "bird" else None
        return [stem(t, r, schema) for r in bank.rows]
    if t == "apps":
        return [stem("lcb", r, None) for r in bank.rows]
    schema = public(t.removeprefix("public_"))["catalog"]
    vals = []
    for v in bank.rows:
        q, _, ev = v["question"].partition("\nEvidence\n")
        vals.append(stem("bird", {**v, "question": q, "evidence": ev}, schema))
    return vals


def run(args):
    from .choice import load_reader, Example, encode, infer
    from .paired import render
    import torch

    key = label(args.reader, args.arm, args.seed)
    root = FOLDER / args.mode / key
    if (root / "complete.json").is_file():
        return
    adapter, _, record = training(args.reader, args.arm, args.seed, args.digest)
    tic = time.monotonic()
    model, tok = load_reader(args.reader, adapter)
    files = {}
    config = dict(args=vars(args), source=record)
    for task in TARGET if args.mode == "transfer" else TASKS:
        p = load(task)
        if task in TASKS:
            assert p.hashes == load_json(LOCK)["sources"][task]
        stem = messages(task, p)
        for changed, slot in product(views(task), range(2)):
            name = f"{task}_{changed}_{slot}"
            out = root / (name + ".json")
            order = [FIXED] * 2
            order[slot] = changed
            entries = []
            for i, r in enumerate(p.rows):
                texts = [p.proposals[m][i] for m in order]
                ids = encode(tok, args.reader, render(stem[i], texts, 0), prefix="")
                valid = tuple(k for k, m in enumerate(order) if p.ok[m][i])
                entries.append(Example(str(r["id"]), ids, 2, valid))
            meta = dict(
                task=task,
                name=name,
                order=order,
                cfg=config,
                bank=p.hashes,
                prompt_digest=hx([hx(x.prompt) for x in entries]),
                longest=max(len(x.prompt) for x in entries),
                tokens=sum(len(x.prompt) for x in entries),
            )
            assert meta["longest"] <= 8192
            if out.is_file():
                assert load_json(out)["meta"] == meta
            else:
                print(name, len(entries), "longest", meta["longest"])
                started = time.monotonic()
                trial = infer(model, tok, entries, bs=24)
                save_json(
                    out,
                    dict(
                        meta=meta,
                        scores=trial,
                        seconds=time.monotonic() - started,
                        device=torch.cuda.get_device_name(),
                        job=os.environ.get("SLURM_JOB_ID"),
                    ),
                )
            files[name] = sha256_file(out)
    save_json(
        root / "complete.json",
        dict(config=config, files=files, seconds=time.monotonic() - tic, head=git_head_sha()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("freeze", "source", "transfer"))
    p.add_argument("reader", choices=READERS, nargs="?")
    p.add_argument("arm", choices=ARMS, nargs="?")
    p.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    p.add_argument("digest", nargs="?")
    a = p.parse_args()
    if a.mode == "freeze":
        freeze()
    else:
        run(a)
