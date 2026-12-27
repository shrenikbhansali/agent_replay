"""Factorial intervention on numeric ID and physical position in a shared selector."""

import argparse
from collections import Counter
from types import SimpleNamespace
from itertools import product
import os
import time
from tiebench import git_head_sha, hx, load_json, save_json, sha256_file
from . import ORAL, RUN
from .banks import load_panel
from .dual import TASKS, ARMS, TRAIN, SUB, prepare as original_training
from .crosswork import verify_fit, train_path, READERS, SEEDS

ORIGINAL = tuple("old" + a for a in ARMS)
CROSSED = ("posA", "posB", "idA", "idB", "neutral")
CONDITIONS = (*ORIGINAL, *CROSSED, "base")
DIRECTORY = RUN / "bindings"


def root(args):
    return DIRECTORY / f"{args.reader}_{args.policy}_{args.seed}"


def mapping(swapped):
    assert swapped in [0, 1]
    return (swapped, 1 - swapped)


def target(policy, task, passing, swapped):
    """A probability of emitting ID 0. Passing is expressed in displayed positions."""
    if len(passing) == 1:
        return float(passing[0] == swapped)
    assert set(passing) == {0, 1}
    if policy == "neutral":
        return 0.5
    assert policy in CROSSED
    position = int((policy[-1] == "B") ^ (task == "lcb"))
    preferred = position if policy.startswith("id") else mapping(swapped)[position]
    return float(preferred == 0)


def prepare(args, tok):
    from .choice import encode, Example
    from .paired import stem, render

    originals, info = original_training(
        tok, SimpleNamespace(reader=args.reader, arm="equal", seed=args.seed)
    )
    old, ref = verify_fit(args.reader, "equal", args.seed)
    assert info == old["fit"]
    assert hx([hx(r.prompt) for r in originals]) == old["stats"]["prompt_digest"]
    assert hx([r.uid for r in originals]) == old["stats"]["order"]
    schema = load_json(ORAL / "e23_c2/sql_schemas.json")
    bank = {t: load_panel(t, "train", TRAIN) for t in TASKS}
    ix = {t: {str(r["id"]): i for i, r in enumerate(p.rows)} for t, p in bank.items()}
    rows = []
    weights = Counter()
    check = []
    digit_grids = []
    for r in originals:
        t, key = r.uid.split("-", 1)
        uid, first = key.rsplit("-", 1)
        i = ix[t][uid]
        p = bank[t]
        pair = TRAIN if first == TRAIN[0] else TRAIN[::-1]
        assert first == pair[0]
        correct = tuple(j for j, m in enumerate(pair) if p.ok[m][i])
        assert correct == r.valid and len(correct) >= 1
        proposal = [p.proposals[m][i] for m in pair]
        prompt = stem(t, p.rows[i], schema)
        for rev in (0, 1):
            ids = encode(tok, args.reader, render(prompt, proposal, 0, labels=mapping(rev)), prefix="")
            if not rev:
                assert r.prompt == ids
            assert len(ids) <= 3584
            credit = target(args.policy, t, correct, rev)
            labels = tuple(sorted(mapping(rev)[z] for z in correct))
            rows.append(Example(f"{r.uid}-label{rev}", ids, 2, labels, (credit, 1 - credit)))
            for position, m in enumerate(pair):
                weights[t, uid, m] += (credit, 1 - credit)[mapping(rev)[position]]
        if len(rows) % 4 == 0:
            observed = [weights[t, uid, m] for m in TRAIN]
            expected = [4.0 * float(p.ok[m][i]) / len(correct) for m in TRAIN]
            assert observed == expected
            if args.policy.startswith("pos") or args.policy == "neutral":
                assert sum(x.credit[0] for x in rows[-4:]) == 2
            check.append((t, uid, observed))
        if len(rows) % 16 == 0:
            counts = sum(x.credit[0] for x in rows[-16:])
            assert counts == 8
            digit_grids.append(counts)
    assert len(rows) == 1600 and len(check) == 400 and len(digit_grids) == 100
    bill = dict(original=ref, fit=info, credit_by_identity=hx(check), digit_grid=hx(digit_grids))
    return rows, bill


def config(args):
    base = root(args)
    if args.policy in ORIGINAL:
        a = args.policy[3:]
        full, ref = verify_fit(args.reader, a, args.seed)
        return train_path(args.reader, a, args.seed) / "adapter", dict(parent=ref, fit=full["fit"])
    if args.policy == "base":
        assert args.seed == SEEDS[0]
        return None, {}
    if (base / "training.json").exists():
        obj = load_json(base / "training.json")
        assert obj["args"] == vars(args)
        assert sha256_file(base / "adapter/adapter_model.safetensors") == obj["stats"]["adapter"]
        return base / "adapter", obj
    return None, None


def cases(p, task, name, slot, rev, args, tok, schema):
    from .choice import encode, Example
    from .paired import stem, render

    order = [SUB[task][2]] * 2
    order[slot] = name
    batch = []
    for i, row in enumerate(p.rows):
        prompt = stem(task, row, schema)
        texts = [p.proposals[m][i] for m in order]
        ids = encode(tok, args.reader, render(prompt, texts, 0, labels=mapping(rev)), prefix="")
        assert len(ids) <= 8192
        valid = tuple(sorted(mapping(rev)[j] for j, m in enumerate(order) if p.ok[m][i]))
        batch.append(Example(str(row["id"]), ids, 2, valid))
    return batch


def run(args):
    from .choice import load_reader, train, infer
    import torch

    out = root(args)
    if (out / "complete.json").exists():
        return
    adapter, record = config(args)
    start = time.monotonic()
    model, tok = load_reader(args.reader, adapter)
    if record is None:
        assert args.policy in CROSSED
        rows, bill = prepare(args, tok)
        model, stats = train(model, tok, rows, args.seed, batch=16, adapter=out / "adapter")
        assert stats["steps"] == 100 and stats["init"] == bill["original"]["init"]
        record = dict(args=vars(args), stats=stats, matched=bill, job=os.environ["SLURM_JOB_ID"])
        save_json(out / "training.json", record)
    study = dict(args=vars(args), training=record)
    files = {}
    schema = load_json(ORAL / "e23_c2/sql_schemas.json")
    for task in TASKS:
        p = load_panel(task, models=SUB[task])
        for name, slot, rev in product(
            SUB[task][:2], range(2), [1] if args.policy in ORIGINAL else [0, 1]
        ):
            key = f"{task}_{name}_{slot}_{rev}"
            rows = cases(p, task, name, slot, rev, args, tok, schema)
            dst = out / (key + ".json")
            meta = dict(
                key=key,
                bank=p.hashes,
                study=study,
                prompt_digest=hx([hx(r.prompt) for r in rows]),
                tokens=sum(len(r.prompt) for r in rows),
            )
            if dst.exists():
                assert load_json(dst)["meta"] == meta
            else:
                print(key, meta["tokens"])
                tic = time.monotonic()
                trial = infer(model, tok, rows, bs=24)
                save_json(
                    dst,
                    dict(
                        scores=trial,
                        meta=meta,
                        seconds=time.monotonic() - tic,
                        job=os.environ["SLURM_JOB_ID"],
                        device=torch.cuda.get_device_name(),
                    ),
                )
            files[key] = sha256_file(dst)
    save_json(
        out / "complete.json",
        dict(study=study, files=files, seconds=time.monotonic() - start, head=git_head_sha()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=READERS)
    p.add_argument("policy", choices=CONDITIONS)
    p.add_argument("--seed", default=SEEDS[0], type=int, choices=SEEDS)
    run(p.parse_args())
