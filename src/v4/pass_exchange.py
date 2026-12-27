"""Move or replace a selected solution within a public list of answer matches.

Original and SwapBoth have the same index on every example, Original and
Move credit the same solution, and Original and Change use identical prompts.
"""

import argparse
import time
from collections import Counter

from tiebench import hx, load_json, save_json, sha256_file, git_head_sha
from . import RUN, ORAL, ROOT

PLAN = ROOT / "prereg/v4_pass_exchange.md"
PRE = "16339cb2f25b1503a7d58eb23a6c66063f337f056e71c50176f4a1bd73326bc2"
SEEDS = (140102, 140103, 140104)
BANK = ORAL / "e16_genselect_perm"
CELLS = {"original": (0, 0), "move": (1, 0), "change": (0, 1), "swapboth": (1, 1)}
NEW = tuple(CELLS)[1:]


def alternative(r):
    w = r["jud_idx"]
    pool = r["pass_idxs"]
    assert w in pool and len(set(pool)) == len(pool) and all(0 <= i < r["k"] for i in pool)
    if len(pool) == 1:
        return w
    text = lambda i: " ".join(r["candidates"][i].split())
    options = {}
    for i in sorted(pool):
        if text(i) != text(w):
            options.setdefault(text(i), i)
    assert options
    return options[min(options, key=lambda s: hx(["accepted-exchange", r["id"], s]))]


def assignment(r, cell):
    u = r["jud_idx"]
    v = alternative(r)
    swap, change = CELLS[cell]
    ids = list(range(r["k"]))
    if swap:
        ids[u], ids[v] = ids[v], ids[u]
    target = ids.index(v if change else u)
    assert target in r["pass_idxs"] and target == (v if change != swap else u)
    assert sorted(ids[i] for i in r["pass_idxs"]) == sorted(r["pass_idxs"])
    return ids, target


def options(rows):
    """Descriptive release statistics. No model scores enter the selection."""
    tally = Counter()
    manifest = []
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        pool = r["pass_idxs"]
        u = r["jud_idx"]
        v = alternative(r)
        manifest.append((r["id"], u, v))
        tally["all"] += 1
        if len(pool) == 1:
            assert u == v
            continue
        assert u != v
        tally["ties"] += 1
        tally["teacher_earliest"] += int(u == min(pool))
        tally["alternate_earliest"] += int(v == min(pool))
        tally["teacher_first"] += int(u == 0)
        tally["alternate_first"] += int(v == 0)
        tally["teacher_before_alt"] += int(u < v)
        tally["alt_is_shorter"] += int(len(r["candidates"][v]) < len(r["candidates"][u]))
        tally["duplicate_alternative"] += int(
            len(set(" ".join(r["candidates"][i].split()) for i in pool)) < len(pool)
        )
    return dict(counts=dict(tally), paired=hx(manifest))


def build_design(tok, reader, seed, arm):
    from .public import data, build

    assert sha256_file(PLAN) == PRE and seed in SEEDS and arm in CELLS
    examples, tests, meta = data(tok, reader, "original", seed)
    rows = load_json(BANK / "train.json")
    index = {r["id"]: r for r in rows}
    assert len(index) == len(rows)
    retained = [index[x.uid] for x in examples]
    stats = options(retained)
    assert stats["counts"]["ties"] == meta["n_ties"]
    chosen = []
    codes = {k: [] for k in CELLS}
    input_codes = {0: [], 1: []}
    maxlen = 0
    for orig, r in zip(examples, retained, strict=True):
        n = len(r["pass_idxs"])
        shift, _ = assignment(r, "move")
        # The new prompt can only exchange two passing solutions.
        other = build(tok, reader, r, shift) if n > 1 else orig
        assert orig.valid == other.valid and orig.uid == other.uid and orig.k == other.k
        if n > 1:
            assert orig.prompt != other.prompt
        prompts = [orig, other]
        for i, e in enumerate(prompts):
            input_codes[i].append(hx(e.prompt))
            maxlen = max(maxlen, len(e.prompt))
        for k, (move, change) in CELLS.items():
            u, v = r["jud_idx"], alternative(r)
            target = v if move != change else u
            assert (shift if move else list(range(r["k"])))[target] == (v if change else u)
            credit = tuple(float(j == target) for j in range(r["k"]))
            assert target in orig.valid
            if not change:
                assert prompts[move].credit == credit
            if n == 1:
                assert credit == orig.credit and move in (0, 1)
            codes[k].append(credit)
            if k == arm:
                e = prompts[move]
                chosen.append(type(e)(e.uid, e.prompt, e.k, e.valid, credit))
    assert maxlen <= 4096 and len(chosen) == len(examples)
    assert codes["original"] == codes["swapboth"]
    assert codes["move"] == codes["change"] and codes["original"] != codes["change"]
    proof = dict(
        plan=PRE,
        reader=reader,
        seed=seed,
        meta=meta,
        assignment=stats,
        order=hx([v.uid for v in examples]),
        valid=hx([v.valid for v in examples]),
        displays=[hx(input_codes[i]) for i in (0, 1)],
        longest=maxlen,
        credits={k: hx(v) for k, v in codes.items()},
    )
    return chosen, tests, meta, proof


def compare(proof, arm, summary):
    meta, stats = summary["meta"], summary["stats"]
    assert proof["plan"] == PRE == sha256_file(PLAN)
    assert summary["args"]["reader"] == proof["reader"] and summary["args"]["arm"] == arm
    assert proof["seed"] == stats["seed"] == summary["args"]["seed"]
    assert (
        proof["meta"] == meta and proof["order"] == stats["order"] and proof["valid"] == stats["valid"]
    )
    assert proof["displays"][CELLS[arm][0]] == stats["prompt_digest"]
    assert proof["credits"][arm] == stats["targets"]
    assert stats["init"] and stats["n"] == proof["assignment"]["counts"]["all"]


def run(reader, arm, seed):
    import torch
    from .choice import load_reader, train, infer

    start = time.monotonic()
    folder = RUN / "gs" / "pilot" / f"{reader}_{arm}_{seed}"
    finish = folder / "complete.json"
    if finish.exists():
        old = load_json(finish)
        compare(old["pairing"], arm, old)
        return
    meta_path = folder / "training.json"
    options = dict(reader=reader, arm=arm, seed=seed, lr=5e-5, tag="pilot", smoke=False)
    adapter = folder / "adapter"
    if meta_path.exists():
        fit = load_json(meta_path)
        assert fit["args"] == options and fit["stats"]["adapter"] == sha256_file(
            adapter / "adapter_model.safetensors"
        )
        model, tok = load_reader(reader, adapter)
    else:
        model, tok = load_reader(reader)
    rows, tests, meta, proof = build_design(tok, reader, seed, arm)
    print("exchange", options, proof["assignment"], proof["longest"])
    if not meta_path.exists():
        model, stats = train(model, tok, rows, seed, lr=5e-5, adapter=adapter)
        fit = dict(args=options, meta=meta, stats=stats, head=git_head_sha(), pairing=proof)
        save_json(meta_path, fit)
    assert fit["pairing"] == proof
    compare(proof, arm, fit)
    result = {}
    for k, v in tests.items():
        print("testing", k)
        result[k] = infer(model, tok, v)
    code = save_json(folder / "scores.json", result, overwrite=True)
    save_json(
        finish,
        dict(
            **fit,
            sha=code,
            training_sha=sha256_file(meta_path),
            device=torch.cuda.get_device_name(),
            seconds=time.monotonic() - start,
        ),
    )
    print("complete", code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=("qwen3", "o37"))
    p.add_argument("arm", choices=NEW)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    run(**vars(p.parse_args()))
