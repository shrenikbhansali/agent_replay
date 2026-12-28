"""Manipulate only the heading frequency of the majority solution."""

import argparse
import os
import sys

from tiebench import sha256_file, load_json, model_path, hx, save_json
from . import RUN, ROOT, REPORT
from . import name_design as names
from . import name_run as nr
from . import minority_data as grid, heading_run as hd

PLAN = "1bf80b5df2a0d13fccb8f85a703700b8b2d265fdb6c248e6938305f0dfc02a9a"
SEEDS = grid.SEEDS
ARMS = grid.ARMS
READERS = ("qwen3", "o37")
SPLITS = names.SPLITS
PAIR = names.PAIR
py = names.py
sample_bank = names.sample_bank
REPORT_KEY = "minority"
WEIGHTED = True
VIEWS = hd.VIEWS
prompts, encode, records, parse = hd.prompts, hd.encode, hd.records, hd.parse


def station(mode, reader, arm, seed):
    assert mode in SPLITS and reader in READERS and arm in ARMS and seed in SEEDS
    assert sha256_file(ROOT / "prereg/v4_minority.md") == PLAN
    model = model_path(reader)
    assert load_json(model / "config.json").get("attention_dropout", 0) == 0
    identity = {
        k: sha256_file(model / k)
        for k in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        )
        if (model / k).exists()
    }
    path = RUN / REPORT_KEY / f"{mode}_{reader}_{arm}_{seed}"
    cfg = dict(
        mode=mode,
        reader=reader,
        arm=arm,
        seed=seed,
        protocol=PLAN,
        identity=identity,
        masks=sha256_file(grid.__file__),
        bank_design=sha256_file(names.__file__),
        parent=sha256_file(hd.__file__),
        heads=sha256_file(hd.grid.__file__),
        probe=False,
        budget=24000,
        batch=32,
        limit=8192,
        cap=226 if mode == "sql" else 642,
    )
    return path, cfg


def enrollment(mode, reader, seed):
    return REPORT / REPORT_KEY / "enrolled" / f"{mode}_{reader}_{seed}.json"


def training(cfg, tok):
    args = cfg["mode"], cfg["reader"], cfg["seed"]
    rows, proof = grid.manifest(records(*args, tok), cfg["arm"])
    file = load_json(enrollment(*args))
    assert file["arms"][cfg["arm"]] == proof and file["identity"] == cfg["identity"]
    assert (
        file["plan"] == PLAN
        and file["design"] == sha256_file(__file__)
        and file["masks"] == cfg["masks"]
        and file["parent"] == cfg["parent"]
        and file["heads"] == cfg["heads"]
    )
    assert proof["longest"] <= cfg["limit"]
    return rows, proof


def enroll(mode, reader, seed):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    _, cfg = station(mode, reader, ARMS[0], seed)
    data = list(records(mode, reader, seed, tok))
    cards = {}
    for arm in ARMS:
        rows, card = grid.manifest(data, arm)
        assert card["longest"] <= cfg["limit"]
        cards[arm] = card
        del rows
    assert len({q["weights"] for q in cards.values()}) == len(ARMS)
    assert len({q["schedule"] for q in cards.values()}) == 1
    assert len({q["fork"] for q in cards.values()}) == 1
    for a in grid.LEVELS:
        assert len({cards[f"P{a}{h}"]["full"] for h in "FL"}) == 1
    for h in "FL":
        assert len({cards[f"P{a}{h}"]["stripped"] for a in grid.LEVELS}) == 1
    assert cards["P9F"]["stripped"] != cards["P9L"]["stripped"]
    held = {}
    for t in SPLITS[mode]:
        group = sample_bank(t)
        p, _, _, ix = group
        heads = {}
        if seed == SEEDS[0]:
            for v, batch in prompts(t, group):
                vals = [encode(tok, reader, msg) for msg in batch]
                assert max(map(len, vals)) + cfg["cap"] <= cfg["limit"]
                heads[v] = dict(
                    maxlen=max(map(len, vals)), digest=hx([hx(z) for z in vals])
                )
        held[t] = dict(n=len(ix), bank=p.hashes, headers=heads)
    output = dict(
        mode=mode,
        reader=reader,
        seed=seed,
        identity=cfg["identity"],
        design=sha256_file(__file__),
        plan=PLAN,
        masks=cfg["masks"],
        parent=cfg["parent"],
        heads=cfg["heads"],
        arms=cards,
        panels=held,
    )
    path = enrollment(mode, reader, seed)
    if path.exists():
        assert load_json(path) == output
    else:
        save_json(path, output)
    print("enrolled", mode, reader, seed, card["counts"], flush=True)


def check(mode, reader, arm, seed):
    folder, cfg = station(mode, reader, arm, seed)
    receipt, data = nr.read(folder, cfg, sys.modules[__name__])
    verify = os.environ["SLURM_JOB_ID"]
    assert verify != receipt["job"] and receipt["program"] == sha256_file(nr.__file__)
    decoded, counts = parse(data)
    panels = load_json(enrollment(mode, reader, SEEDS[0]))["panels"]
    for t, (p, ix, views, timing) in data.items():
        assert panels[t]["bank"] == p.hashes and panels[t]["n"] == len(ix)
        assert set(timing) == set(views) == set(panels[t]["headers"])
        for k in VIEWS:
            assert panels[t]["headers"][k]["digest"] == timing[k]["tokens"]
    solutions, grades, costs, totals, engine = nr.grade_views(
        mode, decoded, sys.modules[__name__]
    )
    proof = dict(
        config=cfg,
        job=receipt["job"],
        verifier=verify,
        manifest=sha256_file(folder / "complete.json"),
        verified=True,
        gpu=receipt["gpu"],
        train={
            k: receipt["train"][k]
            for k in ("contract", "initial", "final", "training_seconds")
        },
        engine=engine,
        tags=counts,
        costs=costs,
        totals=totals,
        grades=save_json(folder / "grades.json", grades, overwrite=True),
        text_hash=save_json(
            folder / "solutions.json", solutions, overwrite=True, privacy_check=False
        ),
    )
    save_json(folder / "checked.json", proof, overwrite=True)
    save_json(
        REPORT / REPORT_KEY / "checks" / (folder.name + ".json"), proof, overwrite=True
    )
    print(folder.name, proof["grades"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("enroll", "run", "check"))
    cli.add_argument("mode", choices=SPLITS)
    cli.add_argument("reader", choices=READERS)
    cli.add_argument("arm", nargs="?", choices=ARMS)
    cli.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    opts = cli.parse_args()
    if opts.action == "enroll":
        for s in SEEDS:
            enroll(opts.mode, opts.reader, s)
    elif opts.action == "check":
        check(opts.mode, opts.reader, opts.arm, opts.seed)
    else:
        nr.run(opts.mode, opts.reader, opts.arm, opts.seed, sys.modules[__name__])
