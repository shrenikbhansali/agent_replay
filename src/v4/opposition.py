"""Conflict between a decision at an ambiguous prefix and the entire continuation."""

import argparse
from itertools import product
import sys

from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import REPORT, ROOT, RUN
from . import token_design as t

REPORT_KEY = "opposition"
PLAN = "6c39955b7f38b226ccf59bbe110f24853416ae5bfc0c156eaaf58819b3105105"
ENROLL = REPORT / REPORT_KEY / "enrollment.json"
ARMS = ("oppF", "oppL", "allF", "allL", "forkF", "forkL")
SEEDS = t.SEEDS
PRIMARY = t.READERS
LARGER = ("q314", "o332", "ms24")
READERS = (*PRIMARY, *LARGER)
VIEWS = t.VIEWS
SPLITS = t.SPLITS
PAIR = t.PAIR
WEIGHTED = True
py = t.py
encode = t.encode
sample_bank = t.sample_bank
prompts = t.prompts


def station(mode, reader, arm, seed):
    assert reader in READERS and arm in ARMS and seed in SEEDS and mode in SPLITS
    assert sha256_file(ROOT / "prereg/v4_opposition.md") == PLAN
    assert sha256_file(ROOT / "prereg/v4_token_credit.md") == t.tc.PROTOCOL
    if reader in PRIMARY and not arm.startswith("opp"):
        return t.station(mode, reader, arm, seed)
    checkpoint = model_path(reader)
    config = load_json(checkpoint / "config.json")
    assert config["attention_dropout"] == 0
    assert config["model_type"] in ("qwen3", "olmo3", "mistral")
    assert float(config.get("logits_scaling", 1)) == 1.0
    identity = {
        k: sha256_file(checkpoint / k)
        for k in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        )
        if (checkpoint / k).is_file()
    }
    if reader in PRIMARY:
        _, ref = t.station(mode, reader, "allF", seed)
        assert identity == ref["identity"]
        batch, budget = ref["batch"], ref["budget"]
    else:
        batch, budget = dict(q314=(16, 16000), ms24=(12, 14000), o332=(8, 12000))[
            reader
        ]
    return RUN / REPORT_KEY / f"{mode}_{reader}_{arm}_{seed}", dict(
        mode=mode,
        reader=reader,
        arm=arm,
        seed=seed,
        identity=identity,
        protocol=PLAN,
        probe=False,
        masks=sha256_file(t.tc.__file__),
        bank_design=sha256_file(t.names.__file__),
        ancestor=sha256_file(t.__file__),
        limit=8192,
        cap=224 if mode == "sql" else 640,
        batch=batch,
        budget=budget,
    )


def opposing(rows, proof):
    """Start from allF. Keep the first decision, flip every later target weight."""
    masks = []
    n = 0
    fork = later = total = 0
    assert len(rows) == proof["n"] == 8 * proof["steps"]
    for idx in range(0, len(rows), 4):
        cells = rows[idx : idx + 4]
        (p, a, _), (q, c, _), (r, b, _), (s, d, _) = cells
        assert a == c and b == d and p == r and q == s and p != q
        j = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), None)
        if j is None:
            assert a == b
        else:
            n += 1
        weights = []
        for h, (_, ans, old) in enumerate(cells):
            assert len(old) == len(ans)
            v = 2 * int(h in (0, 3))
            if j is not None:
                assert old == [1] * j + [v] * (len(old) - j)
                w = [1] * j + [v] + [2 - v] * (len(old) - j - 1)
                fork += 1
                later += len(old) - j - 1
            else:
                assert old == [1] * len(old)
                w = old.copy()
            weights.append(w)
            total += len(w)
        for u, v in ((0, 1), (2, 3)):
            assert all(x + y == 2 for x, y in zip(weights[u], weights[v], strict=True))
        assert sum(map(sum, weights)) == sum(map(len, weights))
        masks.extend(weights)
    assert n == proof["counts"]["tie"] and total == proof["total_answers"]
    assert (fork, later) == (proof["touched"]["fork"], proof["touched"]["tail"])
    assert fork and later
    return masks


def assemble(rows, proof, arm):
    assert arm in ARMS
    pos = opposing(rows, proof)
    weights = {}
    for name in ARMS:
        assign = []
        for (_, _, old), w in zip(rows, pos, strict=True):
            if name.startswith("opp"):
                mask = w
            elif name.startswith("fork"):
                mask = [x if x == y else 1 for x, y in zip(old, w, strict=True)]
            else:
                mask = old
            assign.append(mask if name[-1] == "F" else [2 - x for x in mask])
        weights[name] = assign
    info = {
        k: hx([hx(v[i : i + 4]) for i in range(0, len(v), 4)])
        for k, v in weights.items()
    }
    assert len(set(info.values())) == len(ARMS)
    for name in ARMS[2:]:
        assert info[name] == proof["assignments"][name]
    contract = dict(proof)
    contract["opposition"] = info
    train = [(p, t, w) for (p, t, _), w in zip(rows, weights[arm], strict=True)]
    return train, contract


def prepare(cfg, tok):
    rows, proof = t.training(dict(cfg, arm="allF"), tok)
    if cfg["reader"] in PRIMARY:
        slug = f'{cfg["mode"]}_{cfg["reader"]}_{cfg["seed"]}'
        previous = load_json(REPORT / "token/enrollment.json")[slug]
        assert proof == previous["contract"]
        for name in (
            "identity",
            "budget",
            "batch",
            "cap",
            "limit",
            "masks",
            "bank_design",
        ):
            assert cfg[name] == previous["identifiers"][name]
    return assemble(rows, proof, cfg["arm"])


def training(cfg, tok):
    train, contract = prepare(cfg, tok)
    slug = f'{cfg["mode"]}_{cfg["reader"]}_{cfg["seed"]}'
    record = load_json(ENROLL)[slug]
    assert cfg == dict(record["identifiers"], arm=cfg["arm"])
    assert contract == record["contract"]
    return train, contract


def enroll():
    from transformers import AutoTokenizer

    log = {}
    for reader in READERS:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path(reader), local_files_only=True
        )
        for mode, seed in product(SPLITS, SEEDS):
            _, cfg = station(mode, reader, "oppF", seed)
            _, contract = prepare(cfg, tokenizer)
            slug = f"{mode}_{reader}_{seed}"
            tally = contract["touched"]
            print(
                slug,
                tally["fork"],
                tally["tail"],
                f'{tally["tail"]/tally["fork"]:.1f}',
                flush=True,
            )
            log[slug] = dict(identifiers=cfg, contract=contract)
    if ENROLL.exists():
        assert load_json(ENROLL) == log
    else:
        print(save_json(ENROLL, log))


if __name__ == "__main__":
    if sys.argv[1:] == ["enroll"]:
        enroll()
    else:
        from . import name_run as engine

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("phase", choices=["run", "check"])
        parser.add_argument("mode", choices=SPLITS)
        parser.add_argument("reader", choices=READERS)
        parser.add_argument("arm", choices=ARMS)
        parser.add_argument("seed", type=int, choices=SEEDS)
        args = vars(parser.parse_args())
        assert args["reader"] in LARGER or args["arm"].startswith("opp")
        func = engine.run if args.pop("phase") == "run" else engine.check
        func(**args, design=sys.modules[__name__])
