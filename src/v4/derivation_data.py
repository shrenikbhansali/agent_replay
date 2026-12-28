"""Free mathematical derivations from a teacher's logged GenSelect choice.

All manipulations operate on the supervision of a single next-token prediction.
The writer's actual teacher-forced strings and their order never change.
"""

from collections import Counter
import argparse
import random
from statistics import median

from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import ORAL, REPORT, ROOT, RUN
from .math_data import numeric, boxed, normalize

PROTOCOL = "6876ec1f91356e03014654f232da32ce2382d17f13aa2864c7901aa450474bb1"
BANK = ORAL / "e16_genselect_perm"
OUT = REPORT / "derivations"
RAW = RUN / "derivations"
READERS = ("qwen3", "o37")
SEEDS = (154401, 154402, 154403)
ARMS = ("Early", "Late", "Logged", "Draw")
VIEWS = ("first", "last", "original")
GUIDE = (
    r"Write one solution to the mathematics problem below. Use the proposed "
    r"solutions if helpful. Give just the derivation and put the final answer "
    r"inside \boxed{}. Do not refer to the solution numbers."
)


def station(reader, arm, seed):
    assert reader in READERS and seed in SEEDS
    assert arm in ARMS or (arm == "base" and seed == SEEDS[0])
    assert sha256_file(ROOT / "prereg/v4_derivations.md") == PROTOCOL
    home = model_path(reader)
    assert load_json(home / "config.json").get("attention_dropout", 0) == 0
    files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    )
    modules = (
        "exp1302b_genselect_audit.py",
        "v4/single_pass.py",
        "v4/crossover.py",
        "v4/derivation_data.py",
        "v4/math_data.py",
        "v4/math_generate.py",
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
        protocol=PROTOCOL,
        guide=hx(GUIDE),
        identity={k: sha256_file(home / k) for k in files if (home / k).exists()},
        sources={k: sha256_file(ROOT / "src" / k) for k in modules},
    )
    return RAW / f"{reader}_{arm}_{seed}", cfg


def valid_row(row):
    from exp1302b_genselect_audit import answers_match, extract_last_boxed

    cs = row["candidates"]
    assert 3 <= row["k"] == len(cs) <= 6
    boxes = [extract_last_boxed(c) for c in cs]
    assert boxes == row["cand_boxed"]
    good = [i for i, b in enumerate(boxes) if answers_match(b, row["gold"])]
    assert good == row["pass_idxs"] and row["jud_idx"] in good
    assert (len(good) > 1) == row["is_tie"]
    return True


def strict_eval(row):
    nums = [numeric(boxed(x)) for x in row["candidates"]]
    g = numeric(row["gold"])
    return (
        g is not None
        and None not in nums
        and [i for i, x in enumerate(nums) if x == g] == row["pass_idxs"]
    )


def load():
    m = load_json(BANK / "manifest.json")
    for key in ("train", "test_uniq", "test_ties"):
        assert sha256_file(BANK / (key + ".json")) == m[key + "_sha256"]
    train = load_json(BANK / "train.json")
    test = load_json(BANK / "test_uniq.json")
    assert len(train) == 2000 and len(test) == 400
    assert len({x["id"] for x in train + test}) == 2400
    assert len({x["problem_hash"] for x in train}) == 1980
    assert len({x["problem_hash"] for x in test}) == len(test)
    assert not ({x["problem_hash"] for x in test} & {x["problem_hash"] for x in train})
    assert all(valid_row(r) for r in train + test)
    assert all(not r["is_tie"] for r in test)
    ban = {normalize(x["stem"]) for x in test}
    keep = [r for r in train if normalize(r["stem"]) not in ban]
    counts = dict(
        bank=sha256_file(BANK / "manifest.json"),
        train_before=len(train),
        excluded=len(train) - len(keep),
        test=len(test),
        test_hashes=len(ban),
        exact_rational=sum(map(strict_eval, test)),
        test_length=dict(sorted(Counter(str(r["k"]) for r in test).items())),
        valid_index=dict(sorted(Counter(str(r["jud_idx"]) for r in test).items())),
    )
    return keep, test, counts


def change(seqs, ids, target, rand):
    """Return labels for all treatments, including ties with repeated first tokens."""
    assert (
        ids == sorted(set(ids))
        and target in ids
        and rand in ids
        and all(seqs[i] for i in ids)
    )
    j = next(
        (k for k, z in enumerate(zip(*(seqs[i] for i in ids))) if len(set(z)) > 1), None
    )
    if j is None:
        assert all(seqs[i] == seqs[target] for i in ids)
        return j, {a: None for a in ARMS}
    assert len(ids) >= 2 and all(seqs[i][:j] == seqs[target][:j] for i in ids)
    edits = {}
    for k, v in zip(ARMS, (ids[0], ids[-1], target, rand), strict=True):
        y = seqs[v][j]
        edits[k] = (j, y, 2) if y != seqs[target][j] else None
    assert edits["Logged"] is None
    return j, edits


def display(r, view):
    seq = list(range(r["k"]))
    if view != "original":
        assert not r["is_tie"] and view in VIEWS
        (i,) = r["pass_idxs"]
        seq.remove(i)
        seq.insert(0 if view == "first" else len(seq), i)
    return seq


def prompt(r, view):
    content = f"{GUIDE}\n\nProblem:\n{r['stem']}"
    for k, i in enumerate(display(r, view)):
        content += f"\n\nSolution {k}:\n{r['candidates'][i]}"
    return [{"role": "user", "content": content}]


def encode(tok, reader, r, view):
    opts = dict(enable_thinking=False) if reader == "qwen3" else {}
    ids = tok.apply_chat_template(
        prompt(r, view), tokenize=True, add_generation_prompt=True, **opts
    )
    assert 0 < len(ids) <= 8192
    return ids


def prepare(cfg, tok):
    reader = cfg["reader"]
    seed = cfg["seed"]
    rows, test, meta = load()
    random.Random(seed).shuffle(rows)
    retained = len(rows) // 4 * 4
    meta["extra_removed"] = len(rows) - retained
    rows = rows[:retained]
    records, indices, lengths, labels = [], [], [], []
    edits = {k: [] for k in ARMS}
    counts = Counter()
    for row in rows:
        p = encode(tok, reader, row, "original")
        win = row["jud_idx"]
        good = row["pass_idxs"]
        rand = random.Random(
            int(hx(["choice-derivation", seed, row["id"]]), 16)
        ).choice(good)
        options = {
            i: tok.encode(row["candidates"][i], add_special_tokens=False)
            + [tok.eos_token_id]
            for i in good
        }
        assert all(
            tok.eos_token_id not in v[:-1] and len(v) > 1 for v in options.values()
        )
        j, versions = change(options, good, win, rand)
        y = options[win]
        assert len(p) + len(y) <= cfg["limit"]
        records.append((p, y, versions.get(cfg["arm"])))
        labels.append((row["id"], hx(p), hx(y), hx(options), win, good, rand))
        lengths.append((len(p), len(y)))
        for name, f in versions.items():
            edits[name].append(f)
            counts[name] += int(f is not None)
        if j is not None:
            indices.append(j)
            counts["distinct_extremes"] += int(
                options[good[0]][j] != options[good[-1]][j]
            )
            counts["more_than_two"] += int(len(good) > 2)
            counts["same_box"] += int(len({row["cand_boxed"][i] for i in good}) == 1)
            counts["starts"] += int(j == 0)
            counts["teacher_first"] += int(win == good[0])
            counts["teacher_last"] += int(win == good[-1])
    assert len(indices) and len(records) == retained
    proof = dict(
        **meta,
        seed=seed,
        reader=reader,
        n=len(records),
        steps=len(records) // 4,
        problems=len({r["problem_hash"] for r in rows}),
        inputs=hx(labels),
        ties=sum(r["is_tie"] for r in rows),
        roots=len(indices),
        root_median=median(indices),
        changes=dict(counts),
        total_context=sum(t[0] for t in lengths),
        total_answers=sum(t[1] for t in lengths),
        longest=max(map(sum, lengths)),
        max_answer=max(t[1] for t in lengths),
        assignment={a: hx(v) for a, v in edits.items()},
        seed_config=hx(dict(cfg, arm="Logged")),
    )
    return records, test, proof


def views(cfg, tok, sample):
    for view in VIEWS:
        seq = [encode(tok, cfg["reader"], r, view) for r in sample]
        ids = [r["id"] for r in sample]
        yield (
            view,
            ids,
            seq,
            dict(
                order=hx(ids),
                inputs=hx([hx(s) for s in seq]),
                longest=max(map(len, seq)),
                n=len(seq),
                total=sum(map(len, seq)),
            ),
        )


def enrollment(reader, seed):
    return OUT / "enrolled" / f"{reader}_{seed}.json"


def training(cfg, tok):
    rows, _, proof = prepare(cfg, tok)
    assert proof == load_json(enrollment(cfg["reader"], cfg["seed"]))["train"]
    return rows, proof


def enroll(reader, check=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    for seed in SEEDS:
        _, cfg = station(reader, "Logged", seed)
        records, test, proof = prepare(cfg, tok)
        inputs = {v: t for v, _, _, t in views(cfg, tok, test)}
        row = dict(train=proof, views=inputs)
        path = enrollment(reader, seed)
        if not check:
            save_json(path, row)
        assert row == load_json(path)
        print(
            reader,
            seed,
            len(records),
            proof["roots"],
            proof["changes"],
            proof["total_answers"],
            proof["longest"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=READERS)
    p.add_argument("--check", action="store_true")
    enroll(**vars(p.parse_args()))
