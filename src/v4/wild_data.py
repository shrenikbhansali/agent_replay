"""First nonunanimous token treatments for the eligible release sample."""

import argparse
from collections import Counter
import random
from statistics import mean, median
from tiebench import hx, sha256_file, model_path, load_json, save_json
from . import wild_bank as bank
from . import derivation_data as d
from . import RUN, ROOT

RAW = RUN / "wild"
SEEDS = (162101, 162102, 162103)


def enrollment(reader, seed):
    return bank.DIR / "enrolled" / f"{reader}_{seed}.json"


def station(reader, arm, seed):
    assert reader in d.READERS and seed in SEEDS
    assert arm in d.ARMS or (arm == "base" and seed == SEEDS[0])
    assert load_json(bank.META)["spec"] == bank.protocol()
    home = model_path(reader)
    assert load_json(home / "config.json").get("attention_dropout", 0) == 0
    files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    )
    code = (
        "single_pass",
        "crossover",
        "wild_data",
        "derivation_data",
        "math_data",
        "math_generate",
    )
    cfg = dict(
        reader=reader,
        arm=arm,
        seed=seed,
        probe=False,
        limit=8192,
        cap=1536,
        budget=63500,
        batch=32,
        protocol=bank.LOCK,
        bank=sha256_file(bank.META),
        guide=hx(d.GUIDE),
        identity={k: sha256_file(home / k) for k in files if (home / k).exists()},
        sources={k: sha256_file(ROOT / "src/v4" / (k + ".py")) for k in code},
    )
    return RAW / f"{reader}_{arm}_{seed}", cfg


def signed(tokens, ix):
    """Signed rank averaged over all indices indistinguishable at this token."""
    n = len(tokens)
    assert 0 <= ix < n and n > 1
    return mean(1 - 2 * i / (n - 1) for i, x in enumerate(tokens) if x == tokens[ix])


def prepare(cfg, tok):
    seed, reader = cfg["seed"], cfg["reader"]
    rows, test = bank.load()
    random.Random(seed).shuffle(rows)
    stats = Counter()
    ranks, uniform, positions = [], [], []
    assigned = {a: [] for a in d.ARMS}
    edits = {a: [] for a in d.ARMS}
    training_rows, proof, lengths = [], [], []
    for r in rows:
        p = d.encode(tok, reader, r, "original")
        good, winner = r["pass_idxs"], r["jud_idx"]
        choice = random.Random(
            int(hx(["choice-derivation", seed, r["id"]]), 16)
        ).choice(good)
        options = {
            i: tok.encode(r["candidates"][i], add_special_tokens=False)
            + [tok.eos_token_id]
            for i in good
        }
        assert all(
            len(v) > 1 and tok.eos_token_id not in v[:-1] for v in options.values()
        )
        j, updates = d.change(options, good, winner, choice)
        y = options[winner]
        assert len(p) + len(y) <= cfg["limit"]
        training_rows.append((p, y, updates.get(cfg["arm"])))
        proof.append([r["id"], hx(p), hx(y), hx(options), good, winner, choice])
        lengths.append([len(p), len(y)])
        if len(good) > 1:
            stats["tie"] += 1
            stats["first"] += int(winner == good[0])
            stats["last"] += int(winner == good[-1])
            stats["redrawn_index"] += int(winner != choice)
            uniform.append(1 / len(good))
            ranks.append(1 - 2 * good.index(winner) / (len(good) - 1))
        for arm, edit in updates.items():
            stats[arm] += int(edit is not None)
            edits[arm].append(edit)
        if j is not None:
            positions.append(j)
            tokens = [options[i][j] for i in good]
            stats["distinct_extremes"] += int(tokens[0] != tokens[-1])
            stats["earliest_shared"] += int(tokens.count(tokens[0]) > 1)
            for arm, ix in zip(
                d.ARMS,
                (0, len(good) - 1, good.index(winner), good.index(choice)),
                strict=True,
            ):
                assigned[arm].append(signed(tokens, ix))
    n = len(rows)
    assert n % 4 == 0 and len(positions) > 0 and len(ranks) == stats["tie"]
    assert stats["Logged"] == 0 and stats["Draw"] <= stats["redrawn_index"]
    receipt = dict(
        configuration=hx(dict(cfg, arm="Logged")),
        n=n,
        steps=n // 4,
        inputs=hx(proof),
        seed=seed,
        reader=reader,
        assignment={a: hx(x) for a, x in edits.items()},
        changes=dict(stats),
        roots=len(positions),
        first_token=positions.count(0),
        median=median(positions),
        expected_first=mean(uniform),
        teacher_first=stats["first"] / len(ranks),
        mean_rank=mean(ranks),
        signed={a: dict(active=mean(v), whole=sum(v) / n) for a, v in assigned.items()},
        longest=max(map(sum, lengths)),
        total_context=sum(z[0] for z in lengths),
        total_answers=sum(z[1] for z in lengths),
        max_answer=max(z[1] for z in lengths),
    )
    return training_rows, test, receipt


def training(cfg, tok):
    rows, _, proof = prepare(cfg, tok)
    assert proof == load_json(enrollment(cfg["reader"], cfg["seed"]))["train"]
    return rows, proof


def enroll(reader, check):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    for seed in SEEDS:
        _, cfg = station(reader, "Logged", seed)
        rows, test, train = prepare(cfg, tok)
        report = dict(
            train=train, views={v: k for v, _, _, k in d.views(cfg, tok, test)}
        )
        path = enrollment(reader, seed)
        if not check:
            save_json(path, report)
        assert report == load_json(path)
        print(
            reader,
            seed,
            len(rows),
            train["changes"],
            train["signed"],
            train["longest"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("--check", action="store_true")
    enroll(**vars(p.parse_args()))
