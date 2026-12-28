"""Single logged completion with one optional local cross-entropy edit."""

import argparse
from collections import Counter
from itertools import product
import random

from tiebench import hx, load_json, save_json, sha256_file, model_path
from . import ROOT, REPORT, RUN, name_design as names
from . import name_run

PROTOCOL = "169e8497d83443048434009449108f2142babcddcdbdb2f6af1ea3b841168997"
DESIGN = "single_pass"
REPORT_KEY = DESIGN
SPLITS = names.SPLITS
READERS = ("qwen3", "o37")
SEEDS = (152101, 152102, 152103)
ARMS = (
    "F",
    "L",
    "SF",
    "SL",
    "Lottery",
    "RF",
    "RL",
    "DF",
    "DL",
    "NF",
    "NL",
    "MildF",
    "MildL",
)
VIEWS = ("plain0", "plain1")
PAIR = names.PAIR
encode = names.encode
py = names.py
OUT = REPORT / DESIGN
POPULATION = dict(sql=1028, python=220)


def station(mode, reader, arm, seed):
    assert mode in SPLITS and reader in READERS and arm in ARMS and seed in SEEDS
    assert sha256_file(ROOT / "prereg/v4_single_pass.md") == PROTOCOL
    home = model_path(reader)
    assert load_json(home / "config.json").get("attention_dropout", 0) == 0
    keys = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    )
    folder = RUN / DESIGN / f"{mode}_{reader}_{arm}_{seed}"
    return folder, dict(
        mode=mode,
        reader=reader,
        arm=arm,
        seed=seed,
        protocol=PROTOCOL,
        identity={k: sha256_file(home / k) for k in keys if (home / k).is_file()},
        bank_design=sha256_file(names.__file__),
        base=sha256_file(name_run.__file__),
        probe=False,
        budget=24000,
        batch=32,
        limit=8192,
        cap=224 if mode == "sql" else 640,
    )


def select(arm, front, lottery):
    """Index of chosen solver when both responses pass."""
    assert front in (0, 1) and 0 <= lottery < 1 and arm in ARMS
    if arm == "Lottery":
        return front ^ int(lottery >= 0.5)
    if arm.startswith("Mild"):
        return front ^ int(lottery >= (0.6 if arm == "MildF" else 0.4))
    return front ^ int(arm.endswith("L"))


def treatment(arm, tokens, front, lottery):
    """Produce one valid completion plus (target position, other id, mixture numerator)."""
    assert arm in ARMS and len(tokens) == 2 and any(tokens)
    if not all(tokens):
        k = int(not tokens[0])
        return k, None, None
    k = select(arm, front, lottery)
    target, other = tokens[k], tokens[1 - k]
    if target == other:
        return k, None, None
    j = next(i for i, (a, b) in enumerate(zip(target, other)) if a != b)
    assert target[:j] == other[:j]
    if arm[0] in ("S", "R"):
        return k, j, (j, other[j], 1 if arm[0] == "S" else 2)
    if arm[0] in ("D", "N"):
        drop = j + int(arm[0] == "N")
        return k, j, (drop, -1, 0) if drop < len(target) else None
    return k, j, None


def population(cfg, tok):
    mode = cfg["mode"]
    key = "bird" if mode == "sql" else "lcb"
    data = names.load_panel(key, "train", [])
    assert list(data.hashes.values()) == [names.FIT[mode]]
    assert len(data.rows) == (2117 if mode == "sql" else 474)
    catalog = (
        load_json(names.sql.C2_DIR / "sql_schemas.json") if key == "bird" else None
    )
    order = random.Random(f"order:{cfg['seed']}")
    display = random.Random(f"display:{cfg['seed']}")
    choices = random.Random(f"draw:{cfg['seed']}")
    kept = []
    for r in data.rows:
        x, y, a, b = names.item(key, r)
        if not (a or b):
            continue
        if mode == "python":
            assert (r["incumbent_key"], r["anchor_key"]) == PAIR[mode]
        front = display.randrange(2)
        msgs = names.tag_messages(mode, r, (x, y), front, None, catalog)
        prompt = encode(tok, cfg["reader"], msgs)
        targets = [
            names.response(tok, mode, z) if win else None for z, win in ((x, a), (y, b))
        ]
        assert all(
            v is None or v[-1] == tok.eos_token_id and tok.eos_token_id not in v[:-1]
            for v in targets
        )
        kept.append((r["id"], prompt, targets, front, choices.random()))
    order.shuffle(kept)
    assert len({r[0] for r in kept}) == len(kept) == POPULATION[mode]
    return kept


def assemble(cfg, items):
    seen = Counter()
    rows = []
    ids = []
    targets = []
    decisions = []
    for key, p, ts, front, u in items:
        k, fork, change = treatment(cfg["arm"], ts, front, u)
        assert ts[k]
        rows.append((p, ts[k], change))
        ids.append((key, front, hx(p)))
        targets.append(hx(ts[k]))
        decisions.append((k, fork, change))
        seen[
            "singleton" if not all(ts) else "same" if fork is None else "distinct"
        ] += 1
        if fork is not None:
            seen["front"] += int(k == front)
            seen["post"] += len(ts[k]) - fork - 1
        seen["changed"] += int(change is not None)
    n = len(rows)
    assert n % 4 == 0 and n == POPULATION[cfg["mode"]]
    largest = max(len(p) + len(t) for p, t, c in rows)
    assert largest <= cfg["limit"], largest
    contract = dict(
        steps=n // 4,
        n=n,
        longest=largest,
        counts=dict(seen),
        total_context=sum(len(p) for p, t, c in rows),
        total_answers=sum(len(t) for p, t, c in rows),
        prompt_digest=hx(ids),
        target_digest=hx(targets),
        edit_digest=hx(decisions),
        bank=names.FIT[cfg["mode"]],
    )
    return rows, contract


def enrollment(mode, reader, seed):
    return OUT / "enrollment" / f"{mode}_{reader}_{seed}.json"


def training(cfg, tok):
    rows, proof = assemble(cfg, population(cfg, tok))
    stamped = load_json(enrollment(cfg["mode"], cfg["reader"], cfg["seed"]))
    assert (
        stamped["source"] == sha256_file(__file__) and stamped["protocol"] == PROTOCOL
    )
    assert stamped["arms"][cfg["arm"]] == dict(config=cfg, contract=proof)
    return rows, proof


def sample_bank(t):
    p, examples, catalog, _ = names.sample_bank(t)
    assert len(p.rows) == dict(bird=1534, spider=1034, apps=800)[t]
    return p, examples, catalog, list(range(len(p.rows)))


def prompts(t, data):
    p, examples, catalog, ix = data
    mode = "python" if t == "apps" else "sql"
    a, b = PAIR[mode]
    for s, v in enumerate(VIEWS):
        yield (
            v,
            [
                names.tag_messages(
                    mode,
                    examples[i],
                    (p.proposals[a][i], p.proposals[b][i]),
                    s,
                    None,
                    catalog,
                )
                for i in ix
            ],
        )


def enroll(mode, reader):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    assert tok.pad_token_id is not None
    views = {}
    for t in SPLITS[mode]:
        data = sample_bank(t)
        for name, z in prompts(t, data):
            enc = [encode(tok, reader, p) for p in z]
            maxlen = max(map(len, enc))
            assert maxlen <= 8192, (t, name, maxlen)
            views[t + "_" + name] = dict(
                tokens=hx([hx(q) for q in enc]), n=len(z), longest=maxlen
            )
    for seed in SEEDS:
        _, cfg = station(mode, reader, "F", seed)
        entries = population(cfg, tok)
        arms = {}
        for a in ARMS:
            config = dict(cfg, arm=a)
            _, contract = assemble(config, entries)
            arms[a] = dict(config=config, contract=contract)
        assert len({x["contract"]["prompt_digest"] for x in arms.values()}) == 1
        for tag, z in product(("F", "L"), ("S", "R", "D", "N")):
            old, new = (arms[k]["contract"] for k in (tag, z + tag))
            assert all(
                old[k] == new[k]
                for k in ("target_digest", "total_answers", "n", "steps", "longest")
            )
            assert old["counts"]["changed"] == 0
            assert new["counts"]["changed"] <= new["counts"]["distinct"]
            if z != "N":
                assert new["counts"]["changed"] == new["counts"]["distinct"]
        p = arms["F"]["contract"]
        assert (
            p["counts"]["front"] == p["counts"]["distinct"]
            and arms["L"]["contract"]["counts"]["front"] == 0
        )
        result = dict(
            protocol=PROTOCOL, source=sha256_file(__file__), views=views, arms=arms
        )
        dest = enrollment(mode, reader, seed)
        if dest.exists():
            assert load_json(dest) == result
        else:
            save_json(dest, result)
        print(mode, reader, seed, p["n"], p["longest"], p["counts"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=SPLITS)
    cli.add_argument("reader", choices=READERS)
    enroll(**vars(cli.parse_args()))
