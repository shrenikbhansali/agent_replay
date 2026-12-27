"""Token-weight intervention on the anonymous versions of the source-name panels."""

import argparse
from itertools import islice
from tiebench import sha256_file, load_json, model_path
from . import RUN, ROOT
from . import name_design as names
from . import token_credit as tc

SPLITS = names.SPLITS
VIEWS = ("solo", "plain0", "plain1")
SEEDS = tc.SEEDS
ARMS = tc.ARMS
PAIR = names.PAIR
READERS = ("qwen3", "o37")
py = names.py
sample_bank = names.sample_bank
encode = names.encode
REPORT_KEY = "token"
WEIGHTED = True


def station(mode, reader, arm, seed):
    assert mode in SPLITS and reader in READERS and arm in ARMS and seed in SEEDS
    assert sha256_file(ROOT / "prereg/v4_token_credit.md") == tc.PROTOCOL
    m = model_path(reader)
    identity = {
        k: sha256_file(m / k)
        for k in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        if (m / k).exists()
    }
    assert load_json(m / "config.json").get("attention_dropout", 0) == 0
    folder = RUN / REPORT_KEY / f"{mode}_{reader}_{arm}_{seed}"
    return folder, dict(
        mode=mode,
        reader=reader,
        arm=arm,
        seed=seed,
        protocol=tc.PROTOCOL,
        identity=identity,
        masks=sha256_file(tc.__file__),
        bank_design=sha256_file(names.__file__),
        probe=False,
        budget=24000,
        batch=32,
        limit=8192,
        cap=(224 if mode == "sql" else 640),
    )


def training(cfg, tok):
    mode = cfg["mode"]
    t = "bird" if mode == "sql" else "lcb"
    data = names.load_panel(t, "train", [])
    assert list(data.hashes.values()) == [names.FIT[mode]]
    path = names.sql.C2_DIR / "sql_schemas.json"
    catalog = load_json(path) if t == "bird" else None
    rows = names.sample(t, data.rows, cfg["seed"])
    rows = rows[: len(rows) // 2 * 2]
    assert len(rows) == (520 if t == "bird" else 216)

    def records():
        for r in rows:
            x, y, a, b = names.item(t, r)
            assert a or b
            if t == "lcb":
                assert (r["incumbent_key"], r["anchor_key"]) == PAIR[mode]
            msgs = [names.tag_messages(mode, r, (x, y), i, None, catalog) for i in (0, 1)]
            p, q = [encode(tok, cfg["reader"], msg) for msg in msgs]
            ta, tb = [names.response(tok, mode, z) for z in (x if a else y, y if b else x)]
            kind = "tie" if a and b else ("only0" if a else "only1")
            yield r["id"], p, q, ta, tb, kind

    groups, proof = tc.design(records())
    train = tc.assemble(groups, cfg["arm"])
    assert proof["longest"] <= cfg["limit"] and proof["n"] == len(train)
    proof.update(bank=names.FIT[mode], schema=sha256_file(path) if catalog else None)
    return train, proof


def prompts(t, data):
    for v, msg in islice(names.prompts(t, data), len(VIEWS)):
        assert v in VIEWS
        yield v, msg


if __name__ == "__main__":
    import sys
    from . import name_run as engine

    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "check"))
    parser.add_argument("mode", choices=SPLITS)
    parser.add_argument("reader", choices=READERS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = vars(parser.parse_args())
    fn = engine.run if args.pop("phase") == "run" else engine.check
    fn(**args, design=sys.modules[__name__])
