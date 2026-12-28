"""Fixed four-reply trees for tracing the two supervised decisions."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
import numpy as np

from tiebench import load_json, save_json, sha256_file, hx, model_path
from . import REPORT, RUN, ROOT
from . import heading_run as hd, minority_run as mi, decode_plan as cut

PLAN = "094d65c0530178f04bc3b9a083e45e3a9356e44c0123f29801a6eab7a39b6f1b"
VISIBLE = REPORT / "heading_tree"
LIVE = RUN / "heading_tree"
PAIRS = ("Whole", "P9", "P15", "P12", "At", "Away")
ARMS = tuple(name + k for name in PAIRS for k in "FL")
SIZE = dict(bird=460, spider=305, apps=192)


def design(pair):
    assert pair in PAIRS
    return hd if not pair.startswith("P") else mi


def cfg(mode, reader, arm, seed):
    assert arm in ARMS
    trial = design(arm[:-1])
    assert sha256_file(ROOT / "prereg/v4_decompose_heading.md") == PLAN
    original, base = trial.station(mode, reader, arm, seed)
    reg = trial.enrollment(mode, reader, seed)
    return trial, dict(
        mode=mode,
        reader=reader,
        arm=arm,
        seed=seed,
        base=base,
        source=sha256_file(reg),
        original=original.name,
        protocol=PLAN,
        builders=[sha256_file(f.__file__) for f in (hd, mi, hd.names, cut)],
    )


def card(mode, reader):
    return VISIBLE / "enrolled" / f"{mode}_{reader}.json"


def item(prompts, heading, body):
    assert len(prompts) == len(heading) == len(body) == 2
    assert (
        len(heading[0]) == len(heading[1]) == 2
        and heading[0][0] != heading[1][0]
        and heading[0][1] == heading[1][1]
    )
    j = cut.first(*body)
    assert all(body)
    if j is not None:
        assert body[0][:j] == body[1][:j] and body[0][j] != body[1][j]
    return dict(x=prompts, h=heading, b=body, j=j)


def train(mode, reader, seed, tok):
    usable = []
    keys = []
    seen = Counter()
    for identity, p, q, heads, bodies, kind in hd.records(mode, reader, seed, tok):
        seen[kind] += 1
        if kind != "tie" or bodies[0] == bodies[1]:
            continue
        usable.append(item([p, q], heads, bodies))
        keys.append(identity)
    assert len(usable) > 0 and len(set(keys)) == len(keys)
    return usable, dict(
        n=len(usable), selected=hx(keys), available=dict(seen), seed=seed
    )


def targets(task):
    p, _, _, ix = hd.sample_bank(task)
    who = hd.PAIR["python" if task == "apps" else "sql"]
    a, b = [p.ok[k][ix].astype(bool) for k in who]
    assert np.array_equal(a, ~b)
    return a, np.asarray(p.cluster)[ix]


def held(task, mode, reader, tok):
    assert task in hd.SPLITS[mode]
    g = hd.sample_bank(task)
    p, _, _, ix = g
    key = load_json(hd.enrollment(mode, reader, hd.SEEDS[0]))["panels"][task]
    assert key["bank"] == p.hashes and key["n"] == len(ix) == SIZE[task]
    blocks = {}
    for v, entries in hd.prompts(task, g):
        block = [hd.encode(tok, reader, a) for a in entries]
        assert key["headers"][v]["digest"] == hx([hx(z) for z in block])
        blocks[v] = block
    tasks = []
    heads = [hd.head(tok, tag) for tag in hd.grid.HEADS]
    for j, i in enumerate(ix):
        strings = [p.proposals[who][i] for who in hd.PAIR[mode]]
        body = [
            hd.names.response(tok, mode, s)
            if s or mode == "python"
            else [tok.eos_token_id]
            for s in strings
        ]
        prompts = [blocks["free" + str(front)][j] for front in range(2)]
        for h, f in product(range(2), repeat=2):
            assert prompts[f] + heads[h] == blocks[hd.grid.HEADS[h].lower() + str(f)][j]
        tasks.append(item(prompts, heads, body))
    return tasks, dict(
        n=len(tasks), selected=hx(ix), bank=p.hashes, links=key["headers"]
    )


def trial(rows, meta, tok, reader):
    cap = load_json(model_path(reader) / "config.json")["max_position_embeddings"]
    lengths = []
    for x in rows:
        for v in x["b"]:
            assert v[-1] == tok.eos_token_id
        for f, h, b in product(range(2), repeat=3):
            lengths.append(len(x["x"][f]) + len(x["h"][h]) + len(x["b"][b]))
    assert lengths and min(lengths) > 3 and max(lengths) <= cap
    return dict(
        info=meta,
        digest=hx([hx(x) for x in rows]),
        identical=sum(x["j"] is None for x in rows),
        positions=hx([x["j"] for x in rows]),
        longest=max(lengths),
        tokens=sum(lengths),
        stop=tok.eos_token_id,
        cap=cap,
    )


def build(mode, reader, tok, seed):
    for key in ("train", *hd.SPLITS[mode]):
        z, meta = (
            train(mode, reader, seed, tok)
            if key == "train"
            else held(key, mode, reader, tok)
        )
        yield key, z, trial(z, meta, tok, reader)


def checked(cfg, tok):
    mode, reader, seed = cfg["mode"], cfg["reader"], cfg["seed"]
    fixed = load_json(card(mode, reader))
    assert fixed["protocol"] == PLAN and fixed["program"] == sha256_file(__file__)
    for name, rows, meta in build(mode, reader, tok, seed):
        ref = fixed["train"][str(seed)] if name == "train" else fixed["held"][name]
        assert meta == ref
        yield name, rows


def enroll(mode, reader, check=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    report = dict(
        protocol=PLAN,
        program=sha256_file(__file__),
        mode=mode,
        reader=reader,
        held={},
        train={},
        config={},
    )
    for group in (hd, mi):
        for seed in group.SEEDS:
            _, setup = cfg(mode, reader, "WholeF" if group is hd else "P9F", seed)
            rows, meta = train(mode, reader, seed, tok)
            key = str(seed)
            report["train"][key] = trial(rows, meta, tok, reader)
            report["config"][key] = hx(setup)
    for task in hd.SPLITS[mode]:
        rows, meta = held(task, mode, reader, tok)
        info = trial(rows, meta, tok, reader)
        report["held"][task] = info
        print(
            reader,
            task,
            len(rows),
            info["tokens"],
            info["longest"],
            info["identical"],
            flush=True,
        )
    out = card(mode, reader)
    if not check and not out.exists():
        save_json(out, report)
    assert report == load_json(out)
    print("verified", mode, reader, sha256_file(out))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=hd.SPLITS)
    p.add_argument("reader", choices=hd.READERS)
    p.add_argument("--check", action="store_true")
    enroll(**vars(p.parse_args()))
