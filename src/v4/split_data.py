"""Compile the two loss contexts once per model and recheck all historical inputs."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import random
from tiebench import hx, sha256_file, model_path
from . import NEW
from . import split_power as spec
from . import public_order as reflection
from . import wild_data as w
from . import derivation_data as d
from .recognition_proposals import put
from .recognition_public_panel import save

WORK = NEW / "split-credit"
ARMS = ("logged", "split", "rest", "full")


def marks(options, pick):
    target = options[pick]
    active = list(options)
    out = []
    for j, value in enumerate(target):
        after = [i for i in active if options[i][j] == value]
        if len(after) < len(active):
            out.append(j)
        active = after
        if len(active) == 1:
            break
    assert all(options[i] == target for i in active)
    return out


def release():
    loc = spec.OUT / "power.json"
    receipt = json.loads(loc.read_bytes())
    assert receipt["passes"] and receipt["plan"] == sha256_file(spec.LOCK)
    assert receipt["source"] == sha256_file(spec.__file__)
    return sha256_file(loc)


def build(key):
    from transformers import AutoTokenizer

    os.umask(0o077)
    power = release()
    tok = AutoTokenizer.from_pretrained(model_path(key), local_files_only=True)
    train, test = w.bank.load()
    assert len(train) == 2048 and len(set(r["id"] for r in train)) == 2048
    seed = w.SEEDS[0]
    _, cfg = w.station(key, "Logged", seed)
    ordered = train.copy()
    random.Random(seed).shuffle(ordered)
    reflected, proof = reflection.training(dict(cfg, arm="Reflect"), tok)
    rows = {}
    histogram = Counter()
    print("checked reference rendering", flush=True)
    for r, (alt, y, edit) in zip(ordered, reflected, strict=True):
        p = d.encode(tok, key, r, "original")
        assert edit is None and len(p) == len(alt)
        opts = {
            i: tok.encode(r["candidates"][i], add_special_tokens=False)
            + [tok.eos_token_id]
            for i in r["pass_idxs"]
        }
        assert opts[r["jud_idx"]] == y and (p != alt) == (len(opts) > 1)
        index = marks(opts, r["jud_idx"])
        # Independent pairwise first differences reproduce exactly the split set.
        expected = {
            next(i for i, (a, b) in enumerate(zip(y, other)) if a != b)
            for other in opts.values()
            if other != y
        }
        assert index == sorted(expected) and bool(index) == (p != alt)
        histogram[len(index)] += 1
        rows[r["id"]] = [p, alt if index else None, y, index]
    assert histogram == {0: 1295, 1: 509, 2: 180, 3: 58, 4: 5, 5: 1}
    assert sum(len(a[-1]) for a in rows.values()) == 1068
    assert sum(len(a[-1][1:]) for a in rows.values()) == 315
    print("checked all masks", histogram, flush=True)
    orderings = {}
    contracts = {}
    for sd in w.SEEDS:
        _, cfg = w.station(key, "Logged", sd)
        tmp = train.copy()
        random.Random(sd).shuffle(tmp)
        ids = [r["id"] for r in tmp]
        if sd != seed:
            logged, contract = w.training(cfg, tok)
            assert all(
                p == rows[i][0] and y == rows[i][2] and edit is None
                for i, (p, y, edit) in zip(ids, logged, strict=True)
            )
            assert contract["steps"] == 512
        ref = json.loads(
            (reflection.DIR / "checks" / f"{key}_Reflect_{sd}.json").read_bytes()
        )
        assert ref["config"]["bank"] == cfg["bank"]
        orderings[str(sd)] = ids
        contracts[str(sd)] = dict(
            init=ref["initial"], enrollment=sha256_file(w.enrollment(key, sd))
        )
        print("checked training schedule", sd, flush=True)
    ix = [j for j, r in enumerate(test) if r["k"] > 2]
    assert len(ix) == 139 == len(set(test[i]["problem_hash"] for i in ix))
    enc = []
    for view, _, tokens, card in d.views(cfg, tok, test):
        for sd in w.SEEDS:
            assert card == json.loads(w.enrollment(key, sd).read_bytes())["views"][view]
        if view in ("first", "last"):
            enc.extend(tokens[i] for i in ix)
    assert len(enc) == len(set(map(hx, enc))) == 278
    path = WORK / f"{key}.json"
    put(path, dict(rows=rows, orders=orderings, test=enc))
    receipt = dict(
        key=key,
        source=sha256_file(Path(__file__)),
        power=power,
        input=sha256_file(path),
        previous=proof,
        contracts=contracts,
        tokens=sum(len(v[2]) for v in rows.values()),
        marks=1068,
        later=315,
        holdout=hx([test[i]["id"] for i in ix]),
        prompts=hx(enc),
        cfg=cfg,
    )
    save(spec.OUT / f"inputs-{key}.json", receipt)
    print("checked", key, receipt["tokens"], receipt["holdout"])


def data(key, seed):
    path = WORK / f"{key}.json"
    rec = json.loads((spec.OUT / f"inputs-{key}.json").read_bytes())
    assert seed in w.SEEDS and rec["source"] == sha256_file(Path(__file__))
    assert rec["power"] == release() and rec["input"] == sha256_file(path)
    row = json.loads(path.read_bytes())
    ids = row["orders"][str(seed)]
    assert (
        len(ids) == 2048
        and len(row["test"]) == 278
        and hx(row["test"]) == rec["prompts"]
    )
    assert rec["cfg"] == w.station(key, "Logged", w.SEEDS[-1])[1]
    return [row["rows"][i] for i in ids], row["test"], rec


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("key", choices=spec.KEYS)
    build(ap.parse_args().key)
