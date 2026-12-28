"""Pin paired decoding inputs before running the exchange experiment."""

import argparse
from collections import Counter
from statistics import median

from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import ROOT, REPORT, RUN
from . import token_design as t, opposition as o, name_run
from .decode_plan import batches, first, RULES
from . import decode_plan as plan

PROTOCOL = "277c4d2213cae455792aea71ddc031fa3adfe8ffe673a16bdd0f40a458a72b33"
ARMS = ("oppF", "oppL", "forkF", "forkL", "sym", "base")
MODES = t.SPLITS
READERS = t.READERS
SEEDS = t.SEEDS
OUT = REPORT / "decode_exchange"
LIVE = RUN / "decode_exchange"
VIEWS = tuple(a + str(v) for a in RULES for v in range(2))


def station(mode, reader, arm, seed):
    assert arm in ARMS and seed in SEEDS and reader in READERS and mode in MODES
    assert arm != "base" or seed == SEEDS[0]
    assert sha256_file(ROOT / "prereg/v4_decode_exchange.md") == PROTOCOL
    design = o if arm.startswith("opp") else t
    previous, cfg = design.station(mode, reader, "sym" if arm == "base" else arm, seed)
    key = f"{mode}_{reader}_{arm}_{seed}"
    rc = dict(
        mode=mode,
        reader=reader,
        arm=arm,
        seed=seed,
        masks=sha256_file(t.tc.__file__),
        protocol=PROTOCOL,
        identity=cfg["identity"],
        inputs=sha256_file(__file__),
        pairing=sha256_file(plan.__file__),
        procedure=sha256_file(name_run.__file__),
        ancestor=sha256_file(design.__file__),
        budget=34000,
        batch=40,
        limit=cfg["limit"],
        cap=cfg["cap"],
        ordering=list(RULES),
        previous=sha256_file(previous / "checked.json") if arm != "base" else None,
    )
    return LIVE / key, rc, design, previous, cfg


def enrollment(mode, reader):
    return OUT / "enrolled" / f"{mode}_{reader}.json"


def views(task, reader, tok, cfg):
    mode = cfg["mode"]
    assert task in MODES[mode] and reader == cfg["reader"]
    data = t.sample_bank(task)
    p, _, _, ix = data
    entries = list(t.prompts(task, data))[1:]
    assert [k for k, m in entries] == ["plain0", "plain1"]
    encs = [[t.encode(tok, reader, m) for m in mp] for _, mp in entries]
    pairs = [list(q) for q in zip(*encs, strict=True)]
    assert len(ix) == len(pairs) and all(a != b for a, b in pairs)
    length = [max(map(len, pair)) for pair in pairs]
    assert max(length) <= cfg["limit"]
    specs = list(batches(length, cfg["batch"], cfg["budget"]))
    assert sorted(i for spec in specs for i in spec) == list(range(len(ix)))
    ids = [p.rows[i]["id"] for i in ix]
    refs = []
    ks = []
    for i in ix:
        targets = []
        for solver in t.PAIR[mode]:
            text = p.proposals[solver][i]
            if mode == "sql" and not text:
                rep = [tok.eos_token_id]
            else:
                rep = t.names.response(tok, mode, text)
            assert rep[-1] == tok.eos_token_id
            targets.append(rep)
        refs.append(targets)
        ks.append(first(*targets))
    # Positions use only the proposals. Their grades selected the cohort, not the step.
    valid = [k for k in ks if k is not None]
    report = dict(
        n=len(ids),
        groups=len(set(p.cluster[ix].tolist())),
        order=hx(ids),
        schedules=hx(specs),
        proposals=hx([hx(v) for v in refs]),
        positions=hx(ks),
        panel=p.hashes,
        inputs=[hx([hx(seq) for seq in e]) for e in encs],
        identical=ks.count(None),
        stop=tok.eos_token_id,
        counts=dict(Counter("none" if v is None else str(v) for v in ks)),
        longest=max(length),
        steps=len(specs),
        median=median(valid),
        max_position=max(valid),
        exceed=sum(k >= cfg["cap"] for k in valid),
    )
    return report, (p, ix, ids, pairs, refs, ks, specs)


def enroll(mode, reader, check):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    _, cfg, _, _, _ = station(mode, reader, "oppF", SEEDS[0])
    info = {}
    for task in MODES[mode]:
        rep, _ = views(task, reader, tok, cfg)
        info[task] = rep
        print(
            reader, task, rep["n"], rep["median"], rep["max_position"], rep["identical"]
        )
    dest = enrollment(mode, reader)
    payload = dict(source=cfg, records=info)
    if not check:
        save_json(dest, payload)
    assert load_json(dest) == payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    p.add_argument("reader", choices=READERS)
    p.add_argument("--check", action="store_true")
    enroll(**vars(p.parse_args()))
