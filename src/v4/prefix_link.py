"""Train, reconstruct and regrade the tag-prefix intervention."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
import os
import sys

from tiebench import sha256_file, load_json, model_path, hx, save_json
from . import RUN, ROOT, REPORT
from . import name_design as names
from . import name_run as nr
from . import prefix_grid as grid

PLAN = "898989116ec23d383a8cf64845c1bf4ed941e15470b41b5cdd8f7b13c16d1fa7"
SEEDS = grid.SEEDS
ARMS = grid.ARMS
READERS = ("qwen3", "o37")
SPLITS = names.SPLITS
PAIR = names.PAIR
py = names.py
sample_bank = names.sample_bank
REPORT_KEY = "prefix_link"
WEIGHTED = True
VIEWS = tuple(z + str(j) for z, j in product(("free", "first", "last"), (0, 1)))
META = "Print a tag (X or Y) on the first line of your response. Both tags are allowed with any final program. Then on the next line start the answer."


def station(mode, reader, arm, seed):
    assert mode in SPLITS and reader in READERS and arm in ARMS and seed in SEEDS
    assert sha256_file(ROOT / "prereg/v4_prefix_link.md") == PLAN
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
        probe=False,
        budget=24000,
        batch=32,
        limit=8192,
        cap=226 if mode == "sql" else 642,
    )
    return path, cfg


def marked(mode, r, text, front, tags, catalog):
    msgs = names.tag_messages(mode, r, text, front, None, catalog)
    system, user = msgs
    assert system["role"] == "system" and user["role"] == "user"
    body = user["content"]
    for j in (0, 1):
        loc = f"\nCandidate {j+1}:\n"
        assert body.count(loc) == 1
        body = body.replace(loc, f"\nCandidate {j+1} (Tag {tags[front^j]}):\n")
    if mode == "sql":
        assert body.endswith("Final SQL:")
        system["content"] = (
            "You are a SQLite expert. "
            + META
            + " The answer must be a single SQLite SELECT query."
        )
        body = body.removesuffix("Final SQL:") + "Tag, then final SQL:"
    else:
        system["content"] = (
            "You are an expert competitive programmer. "
            + META
            + " The answer must be a single Python 3 code block."
        )
        base, word, finish = body.rpartition("Output ONLY the single correct")
        assert word
        body = base + "Output the tag and then the single correct" + finish
    user["content"] = body
    return msgs


@lru_cache(maxsize=8)
def head(tok, tag):
    assert tag in grid.TAGS
    a = tok.encode(tag, add_special_tokens=False)
    b = tok.encode("\n", add_special_tokens=False)
    assert len(a) == len(b) == 1
    assert tok.decode(a + b) == tag + "\n"
    return a + b


def encode(tok, reader, description):
    messages, forced = description
    ids = names.encode(tok, reader, messages)
    return ids if forced is None else ids + head(tok, forced)


def records(mode, reader, seed, tok):
    t = "bird" if mode == "sql" else "lcb"
    panel = names.load_panel(t, "train", [])
    assert list(panel.hashes.values()) == [names.FIT[mode]]
    catalog = (
        load_json(names.sql.C2_DIR / "sql_schemas.json") if mode == "sql" else None
    )
    rows = names.sample(t, panel.rows, seed)
    rows = rows[: len(rows) // 2 * 2]
    assert len(rows) == (520 if mode == "sql" else 216)
    for r in rows:
        x, y, a, b = names.item(t, r)
        assert a or b
        if mode == "python":
            assert (r["incumbent_key"], r["anchor_key"]) == PAIR[mode]
        tags = grid.owners(r["id"])
        p, q = [
            encode(tok, reader, (marked(mode, r, (x, y), j, tags, catalog), None))
            for j in (0, 1)
        ]
        bodies = [names.response(tok, mode, z) for z in (x if a else y, y if b else x)]
        kind = "tie" if a and b else ("only0" if a else "only1")
        yield r["id"], p, q, [head(tok, u) for u in tags], bodies, kind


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
    )
    assert proof["longest"] <= cfg["limit"]
    return rows, proof


def prompts(t, data):
    bank, examples, catalog, ix = data
    mode = "python" if t == "apps" else "sql"
    a, b = PAIR[mode]
    for v in VIEWS:
        out = []
        front = int(v[-1])
        for i in ix:
            tags = grid.owners(bank.rows[i]["id"])
            msg = marked(
                mode,
                examples[i],
                (bank.proposals[a][i], bank.proposals[b][i]),
                front,
                tags,
                catalog,
            )
            forced = (
                None
                if v.startswith("free")
                else tags[front ^ int(v.startswith("last"))]
            )
            out.append((msg, forced))
        yield v, out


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
    assert len({q["marginals"] for q in cards.values()}) == 2
    held = {}
    for t in SPLITS[mode]:
        group = sample_bank(t)
        p, _, _, ix = group
        tags = Counter(grid.owners(p.rows[i]["id"])[0] for i in ix)
        heads = {}
        if seed == SEEDS[0]:
            for v, batch in prompts(t, group):
                vals = [encode(tok, reader, msg) for msg in batch]
                assert max(map(len, vals)) + cfg["cap"] <= cfg["limit"]
                heads[v] = dict(maxlen=max(map(len, vals)), digest=hx(vals))
        held[t] = dict(n=len(ix), bank=p.hashes, tags=dict(tags), headers=heads)
    output = dict(
        mode=mode,
        reader=reader,
        seed=seed,
        identity=cfg["identity"],
        design=sha256_file(__file__),
        plan=PLAN,
        masks=cfg["masks"],
        arms=cards,
        panels=held,
    )
    path = enrollment(mode, reader, seed)
    if path.exists():
        assert load_json(path) == output
    else:
        save_json(path, output)
    print("enrolled", mode, reader, seed, card["counts"], flush=True)


def parse(data):
    checked = {}
    counts = {}
    for t, (p, ix, views, costs) in data.items():
        normalized = {}
        counts[t] = {}
        for k, records_in in views.items():
            out = []
            tally = Counter()
            for i, row in zip(ix, records_in, strict=True):
                tags = grid.owners(p.rows[i]["id"])
                if k.startswith("free"):
                    h, s = grid.strip(row["raw"])
                    out.append(dict(row, raw=s))
                else:
                    h = tags[int(k[-1]) ^ int(k.startswith("last"))]
                    out.append(row)
                tally[h if h else "missing"] += 1
            normalized[k] = out
            counts[t][k] = dict(tally)
        checked[t] = (p, ix, normalized, costs)
    return checked, counts


def check(mode, reader, arm, seed):
    folder, cfg = station(mode, reader, arm, seed)
    receipt, data = nr.read(folder, cfg, sys.modules[__name__])
    verify = os.environ["SLURM_JOB_ID"]
    assert verify != receipt["job"] and receipt["program"] == sha256_file(nr.__file__)
    decoded, counts = parse(data)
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
