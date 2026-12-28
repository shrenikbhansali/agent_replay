"""Refit the fixed LCB writer and verify transfer on released function tests."""

import argparse
from collections import Counter
import os
import time

from tiebench import (
    load_json,
    model_path,
    sha256_file,
    git_head_sha,
    save_json,
    assert_privacy_clean,
    hx,
)
from . import plus_data as d, plus_generate as solvers, plus_eval
from . import name_run as nr, name_design as names, heading_run as hd
from . import token_design as tc, opposition, crossover
from .math_generate import load_model

ARMS = (*tc.ARMS, "base", "oppF", "oppL", *hd.ARMS)
READERS = tc.READERS
PAIRS = solvers.PAIRS
LIVE = d.LIVE / "writers"
OUT = d.HOME / "writers"
MODE = "python"
PRIMARY = ("solo", "plain0", "plain1")


def design(arm):
    assert arm in ARMS
    if arm in hd.ARMS:
        return hd
    if arm.startswith("opp"):
        return opposition
    return tc


def station(panel, reader, arm, seed):
    assert panel in PAIRS and reader in READERS
    study = design(arm)
    baseline = "sym" if arm == "base" else arm
    assert seed in study.SEEDS and (arm != "base" or seed == tc.SEEDS[0])
    prev, orig = study.station(MODE, reader, baseline, seed)
    assert orig["identity"] and orig["identity"]["config.json"] == sha256_file(
        model_path(reader) / "config.json"
    )
    if arm != "base":
        prior = sha256_file(prev / "checked.json")
    else:
        prior = None
    path = LIVE / f"{panel}_{reader}_{arm}_{seed}"
    cfg = dict(
        protocol=d.PROTOCOL,
        taskset=sha256_file(d.MARK),
        panel=panel,
        reader=reader,
        arm=arm,
        seed=seed,
        identity=orig["identity"],
        ancestor=prior,
        source={
            str(k).split("/")[-1]: sha256_file(k)
            for k in (
                __file__,
                study.__file__,
                tc.tc.__file__,
                nr.__file__,
                names.__file__,
                solvers.__file__,
                crossover.__file__,
            )
        },
        proposals={k: sha256_file(solvers.OUT / (k + ".json")) for k in PAIRS[panel]},
        cap=solvers.CAP,
        limit=8192,
        probe=False,
        batch=36,
        budget=40500,
        merged=arm != "base",
    )
    assert_privacy_clean(cfg)
    return path, cfg, study, prev, orig


def load(panel):
    data = d.public()
    a, b = (solvers.solutions(who) for who in PAIRS[panel])
    assert len(data) == len(a[0]) == len(a[1]) == len(b[0]) == len(b[1])
    pairs = list(zip(a[0], b[0], strict=True))
    ok = [(x["pass_both"], y["pass_both"]) for x, y in zip(a[1], b[1], strict=True)]
    conflict = [i for i, (x, y) in enumerate(ok) if x != y]
    return data, pairs, ok, conflict


def encode_rows(cfg, study, tok):
    from exp1317_e82_lcb_upgrade import _render_unaided

    panel = cfg["panel"]
    data, pairs, _, ix = load(panel)
    # With headings the locked test concerns single-pass conflicts only.
    heading = study is hd
    if panel == "fresh" and not heading:
        ix = list(range(len(data)))
    assert ix and len(set(ix)) == len(ix)
    keys = [data[i]["id"] for i in ix]
    records = {}
    for tag in hd.VIEWS if heading else PRIMARY:
        prompts = []
        for i in ix:
            if heading:
                msg = hd.marked(MODE, data[i], pairs[i], int(tag[-1]), None)
                forced = (
                    None
                    if tag.startswith("free")
                    else hd.grid.HEADS[int(tag.startswith("solution"))]
                )
                entry = hd.encode(tok, cfg["reader"], (msg, forced))
            else:
                msg = (
                    _render_unaided(data[i])
                    if tag == "solo"
                    else names.tag_messages(
                        MODE, data[i], pairs[i], int(tag[-1]), None, None
                    )
                )
                entry = names.encode(tok, cfg["reader"], msg)
            prompts.append(entry)
        new = dict(cfg)
        if tag.startswith("free"):
            new["cap"] += 2
        metadata = dict(
            schedule=hx(keys),
            prompts_digest=hx([hx(t) for t in prompts]),
            n=len(keys),
            cap=new["cap"],
            tokens=sum(map(len, prompts)),
            longest=max(map(len, prompts)),
        )
        assert metadata["longest"] <= new["limit"]
        records[tag] = (keys, prompts, new, metadata)
    return ix, records


def run(panel, reader, arm, seed):
    import torch
    import transformers

    folder, cfg, study, prev, orig = station(panel, reader, arm, seed)
    if (folder / "complete.json").exists():
        assert cfg == load_json(folder / "complete.json")["config"]
        return
    job = os.environ["SLURM_JOB_ID"]
    model, tok = load_model(reader)
    ix, streams = encode_rows(cfg, study, tok)
    stats = None
    if arm != "base":
        model, stats = nr.fit(model, tok, orig, study)
        earlier = load_json(prev / "complete.json")["train"]
        assert (
            stats["initial"] == earlier["initial"]
            and stats["contract"] == earlier["contract"]
        )
        model = model.merge_and_unload()
        assert all(torch.isfinite(p).all() for p in model.parameters())
    model.eval()
    assert model.dtype == torch.bfloat16
    tok.padding_side = "left"
    start = time.monotonic()
    files = {}
    for k, (keys, prompts, params, meta) in streams.items():
        print(k, meta["n"], meta["tokens"])
        answers = crossover.infer(model, tok, keys, prompts, params)
        src = save_json(folder / f"{job}_{k}.json", answers, privacy_check=False)
        files[k] = dict(criteria=meta, raw=src)
    rec = dict(
        config=cfg,
        train=stats,
        head=git_head_sha(),
        job=job,
        ordering=hx(ix),
        views=files,
        infer_seconds=time.monotonic() - start,
        device=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    save_json(folder / "complete.json", rec)
    print("done", folder.name)


def receipt(folder):
    return OUT / "checks" / (folder.name + ".json")


def read(folder, rec, cfg, streams):
    from exp1317_e82_lcb_upgrade import extract_python_code

    code = {}
    caps = {}
    headers = {}
    cost = {}
    assert rec["config"] == cfg and set(rec["views"]) == set(streams)
    for k, (keys, prompts, params, meta) in streams.items():
        info = rec["views"][k]
        assert meta == info["criteria"]
        src = folder / f"{rec['job']}_{k}.json"
        assert sha256_file(src) == info["raw"]
        records = load_json(src)
        assert [v["id"] for v in records] == keys
        assert [v["n_in"] for v in records] == list(map(len, prompts))
        assert all(
            0 < v["n_out"] <= params["cap"]
            and (v["ended"] or v["n_out"] == params["cap"])
            for v in records
        )
        caps[k] = [not v["ended"] for v in records]
        code[k] = []
        headers[k] = []
        for row in records:
            text = row["raw"]
            if k.startswith("free"):
                tag, text = hd.grid.strip(text)
                headers[k].append(tag or "missing")
            code[k].append(extract_python_code(text))
        cost[k] = dict(
            n_out=sum(v["n_out"] for v in records),
            capped=sum(caps[k]),
            empty=sum(not c for c in code[k]),
            heads=dict(Counter(headers[k])),
            **meta,
        )
    return code, caps, headers, cost


def check(panel, reader, arm, seed):
    from transformers import AutoTokenizer

    folder, cfg, study, prev, orig = station(panel, reader, arm, seed)
    path = receipt(folder)
    rec = load_json(folder / "complete.json")
    job = os.environ["SLURM_JOB_ID"]
    assert rec["job"] != job
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    ix, streams = encode_rows(cfg, study, tok)
    assert hx(ix) == rec["ordering"]
    trained = rec["train"]
    if arm == "base":
        assert trained is None
        learned = None
    else:
        _, contract = study.training(orig, tok)
        prior = load_json(prev / "complete.json")["train"]
        assert trained["contract"] == prior["contract"] == contract
        assert trained["initial"] == prior["initial"] != trained["final"]
        assert len(trained["losses"]) == contract["steps"]
        learned = dict(
            initial=trained["initial"],
            final=trained["final"],
            schedule=hx(contract),
            previous_same=trained["final"] == prior["final"],
            train_seconds=trained["training_seconds"],
        )
    codes, caps, headers, cost = read(folder, rec, cfg, streams)
    cases, _ = d.private()
    both = [cases[i] for i in ix]
    plus_eval.smoke()
    scores, count = solvers.execute(codes, both)
    for k, v in scores.items():
        cost[k].update(
            passed=sum(a["pass_both"] for a in v),
            discrepancies=sum(not a["stable"] for a in v),
            replay1=dict(Counter(t["first"] for t in v)),
            replay2=dict(Counter(t["second"] for t in v)),
        )
    evaluated = dict(ix=ix, results=scores, programs=codes, headers=headers, caps=caps)
    digest = save_json(
        folder / "grades.json", evaluated, privacy_check=False, overwrite=True
    )
    proof = dict(
        config=cfg,
        job=rec["job"],
        verifier=job,
        verified=True,
        complete=sha256_file(folder / "complete.json"),
        grades=digest,
        cost=cost,
        unique=count,
        learned=learned,
    )
    save_json(folder / "checked.json", proof, overwrite=True)
    save_json(path, proof, overwrite=True)
    print(
        folder.name,
        "distinct",
        count,
        "replay discrepancies",
        sum(v["discrepancies"] for v in cost.values()),
    )


if __name__ == "__main__":
    z = argparse.ArgumentParser(description=__doc__)
    z.add_argument("op", choices=("run", "check"))
    z.add_argument("panel", choices=PAIRS)
    z.add_argument("reader", choices=READERS)
    z.add_argument("arm", choices=ARMS)
    z.add_argument("seed", type=int)
    args = vars(z.parse_args())
    (run if args.pop("op") == "run" else check)(**args)
