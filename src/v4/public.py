"""Credit versus order on the public GenSelect bank. Development only."""

import argparse
import random
import time

import torch
from tiebench import hx, git_head_sha, load_json, save_json, sha256_file
from exp1318_e16_genselect_perm import _render_genselect_prompt
from . import ORAL, RUN
from .choice import Example, encode, load_reader, train, infer

BANK = ORAL / "e16_genselect_perm"
ARMS = ("original", "ties", "unique", "both", "uniform", "set", "base", "first", "last", "drop")


def permutation(r, seed):
    rng = random.Random(int(hx([seed, r["id"], "gs4-display"])[:16], 16))
    p = list(range(r["k"]))
    rng.shuffle(p)
    return p


def build(tok, reader, r, order, policy="original"):
    valid = tuple(i for i, j in enumerate(order) if j in r["pass_idxs"])
    selected = order.index(r["jud_idx"])
    assert selected in valid and sorted(order) == list(range(r["k"]))
    if policy == "first":
        selected = min(valid)
    if policy == "last":
        selected = max(valid)
    credit = tuple(float(i == selected) for i in range(len(order)))
    if policy == "uniform":
        credit = tuple((1.0 / len(valid)) if i in valid else 0.0 for i in range(len(order)))
    if policy == "set":
        credit = ()
    msgs = _render_genselect_prompt(r["stem"], [r["candidates"][j] for j in order], direct=True)
    return Example(r["id"], encode(tok, reader, msgs), len(order), valid, credit)


def data(tok, reader, arm, seed):
    manifest = load_json(BANK / "manifest.json")
    for f in ("train", "test_uniq", "test_ties"):
        assert manifest[f + "_sha256"] == sha256_file(BANK / (f + ".json"))
    rows = load_json(BANK / "train.json")
    unique = load_json(BANK / "test_uniq.json")
    ties = load_json(BANK / "test_ties.json")
    assert not {r["problem_hash"] for r in rows} & {r["problem_hash"] for r in unique + ties}
    random.Random(seed).shuffle(rows)
    train_examples = []
    allowed = []
    if arm != "base":
        for row in rows:
            assert row["is_tie"] == (len(row["pass_idxs"]) > 1)
            original = list(range(row["k"]))
            shuffled = permutation(row, seed)
            use_shuffle = (
                arm == "both"
                or (row["is_tie"] and arm == "ties")
                or (not row["is_tie"] and arm == "unique")
            )
            # Exclude long prompts in both views identically, before assignment.
            v = build(tok, reader, row, original, arm)
            w = build(tok, reader, row, shuffled, arm)
            if max(len(v.prompt), len(w.prompt)) > 3840:
                continue
            if arm == "drop" and row["is_tie"]:
                continue
            train_examples.append(w if use_shuffle else v)
            allowed.append(row["problem_hash"])
        keep = len(train_examples) // 8 * 8
        train_examples = train_examples[:keep]
        allowed = allowed[:keep]
    meta = dict(
        bank=sha256_file(BANK / "manifest.json"),
        kept=hx(allowed),
        n_clusters=len(set(allowed)),
        n_ties=sum(len(r.valid) > 1 for r in train_examples),
    )

    def make(rows, kind):
        examples = []
        for row in rows:
            order = list(range(row["k"]))
            if kind in ("wf", "wl"):
                assert len(row["pass_idxs"]) == 1
                gold = row["pass_idxs"][0]
                order.remove(gold)
                order.insert(0 if kind == "wf" else len(order), gold)
            examples.append(build(tok, reader, row, order))
        return examples

    tests = {key: make(unique, key) for key in ("released", "wf", "wl")}
    tests["tied"] = make(ties, "released")
    meta["longest"] = max(len(t.prompt) for g in tests.values() for t in g)
    assert meta["longest"] <= 8192
    return train_examples, tests, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reader")
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--seed", type=int, default=140101)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--tag", default="pilot")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    start = time.monotonic()
    directory = RUN / "gs" / args.tag / f"{args.reader}_{args.arm}_{args.seed}"
    assert not (directory / "complete.json").exists()
    print("init", args)
    cache = directory / "training.json"
    if cache.exists():
        receipt = load_json(cache)
        assert receipt["args"] == vars(args)
        assert receipt["stats"]["adapter"] == sha256_file(
            directory / "adapter/adapter_model.safetensors"
        )
        model, tok = load_reader(args.reader, directory / "adapter")
    else:
        model, tok = load_reader(args.reader)
    examples, tests, meta = data(tok, args.reader, args.arm, args.seed)
    print("prepared", meta)
    if args.smoke:
        examples = examples[:16]
        tests = {k: v[:12] for k, v in tests.items()}
    stats = {}
    if cache.exists():
        assert receipt["meta"] == meta and receipt["stats"]["order"] == hx([r.uid for r in examples])
        assert receipt["stats"]["prompt_digest"] == hx([hx(r.prompt) for r in examples])
        assert receipt["stats"]["targets"] == hx([r.credit for r in examples])
        stats = receipt["stats"]
    elif args.arm != "base":
        model, stats = train(model, tok, examples, args.seed, lr=args.lr, adapter=directory / "adapter")
        save_json(cache, dict(args=vars(args), meta=meta, stats=stats, head=git_head_sha()))
    scores = {}
    for key, rows in tests.items():
        print(args.arm, key)
        scores[key] = infer(model, tok, rows)
    digest = save_json(directory / "scores.json", scores, overwrite=True)
    save_json(
        directory / "complete.json",
        dict(
            args=vars(args),
            stats=stats,
            meta=meta,
            sha=digest,
            head=git_head_sha(),
            device=torch.cuda.get_device_name(),
            seconds=time.monotonic() - start,
        ),
    )
    print("complete", digest)


if __name__ == "__main__":
    main()
