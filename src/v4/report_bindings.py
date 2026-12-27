"""Distinguish a naming cue from a list-position cue by ID permutations."""

from types import SimpleNamespace
import argparse
from collections import defaultdict
from itertools import product
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import REPORT
from .bindings import CONDITIONS, CROSSED, ORIGINAL, READERS, SEEDS, root, config, SUB, TASKS
from .crosswork import verify_fit, train_path, ORIG, FIXED
from .allocation_eval import choices, metrics, conditional_masks, paired_estimates
from .banks import load_panel

OUT = REPORT / "bindings"


def canonical(items, reverse):
    order = []
    for r in items:
        d = {**r}
        assert d["k"] == 2
        if reverse:
            d["probs"] = d["probs"][::-1]
            d["pick"] = 1 - d["pick"]
            d["passed"] = sorted(1 - v for v in d["passed"])
        order.append(d)
    return order


def read_one(reader, policy, seed, banks):
    args = SimpleNamespace(reader=reader, policy=policy, seed=seed)
    folder = root(args)
    manifest = load_json(folder / "complete.json")
    _, receipt = config(args)
    expected = dict(args=vars(args), training=receipt)
    assert manifest["study"] == expected
    fit = None
    if policy in CROSSED:
        st = receipt["stats"]
        fit = (
            receipt["matched"],
            {k: v for k, v in st.items() if k not in ("adapter", "last_loss", "seconds", "targets")},
        )
        assert st["init"] == receipt["matched"]["original"]["init"]
        assert st["n"] == 1600 and st["steps"] == 100 and st["batch"] == 16
    if policy in ORIGINAL:
        arm = policy[3:]
        old, ref = verify_fit(reader, arm, seed)
        raw = load_json(train_path(reader, arm, seed) / "scores.json")
        assert receipt["parent"] == ref
    count = 0
    out = {}
    proof = {}
    work = {}
    for t, p in banks.items():
        for rev in range(2):
            dat = {}
            for m, slot in product(SUB[t][:2], range(2)):
                short = f"{m}_{slot}"
                key = f"{t}_{short}_{rev}"
                if not rev and policy in ORIGINAL:
                    assert p.hashes == old["eval"][t]["hashes"]
                    rows = raw[t][short]
                    proof[key] = old["eval"][t][short]["prompt_digest"]
                else:
                    file = folder / (key + ".json")
                    assert sha256_file(file) == manifest["files"][key]
                    saved = load_json(file)
                    meta = saved["meta"]
                    assert meta["study"] == expected and meta["key"] == key and meta["bank"] == p.hashes
                    proof[key] = meta["prompt_digest"]
                    work[key] = (meta["tokens"], saved["seconds"], saved["job"])
                    rows = saved["scores"]
                    count += 1
                dat[m, slot] = choices(canonical(rows, rev), p, m, slot)
            report, _, used = metrics(p, dat, SUB[t][1])
            out[t, rev] = (report, used)
    assert len(manifest["files"]) == count
    link = dict(manifest=sha256_file(folder / "complete.json"), views=hx(proof), work=work)
    return out, proof, fit, link


def summarize(reader, policies, seeds, draws):
    banks = {t: load_panel(t, models=SUB[t]) for t in TASKS}
    proof = None
    matrix = {t: defaultdict(list) for t in TASKS}
    metadata = {}
    names = (
        "old_random",
        "old_first",
        "old_second",
        "old_first_choice",
        "old_conflict_gap",
        "old_conflict_acc",
        "old_consistency",
        "new_random",
        "new_first",
        "new_second",
        "gain_first",
        "gain_second",
        "gain_random",
        "gain_mask_first",
        "gain_mask_second",
        "gain_mask_random",
    )
    for seed in seeds:
        shared = None
        for policy in policies:
            keyseed = SEEDS[0] if policy == "base" else seed
            data, prompts, training, link = read_one(reader, policy, keyseed, banks)
            metadata[f"{policy}_{keyseed}"] = link
            if proof is None:
                proof = prompts
            assert proof == prompts
            if training:
                if shared is None:
                    shared = training
                assert shared == training
            for t in TASKS:
                for i, rev in enumerate(("normal", "swapped")):
                    for name in names:
                        matrix[t][policy + "_" + rev, name].append(data[t, i][0][name])
                regular = data[t, 0][1]
                flipped = data[t, 1][1]
                same = (regular == flipped).mean(0)
                matrix[t][policy + "_both", "same_candidate"].append(same)
                matrix[t][policy + "_both", "same_digit"].append(1 - same)
    masks = {}
    for t, p in banks.items():
        d = matrix[t]
        for k in list(d):
            d[k] = np.array(d[k], float)
        for family, a, b in [("old", "oldA", "oldB"), ("pos", "posA", "posB"), ("id", "idA", "idB")]:
            if a not in policies or b not in policies:
                continue
            for name in names:
                for rev in ("normal", "swapped"):
                    d[f"{family}_contrast_{rev}", name] = d[f"{a}_{rev}", name] - d[f"{b}_{rev}", name]
                f = d[f"{family}_contrast_normal", name]
                r = d[f"{family}_contrast_swapped", name]
                d[f"{family}_invariant", name] = (f + r) / 2
                d[f"{family}_dependent", name] = (f - r) / 2
        masks[t] = conditional_masks(
            p.ok[ORIG], p.ok[FIXED], p.ok[SUB[t][1]], [*names, "same_candidate", "same_digit"]
        )
    stats = paired_estimates(matrix, banks, masks, seeds, draws)
    for k, v in stats["overall"].items():
        if k.endswith(("invariant", "dependent", "normal", "swapped")):
            print(
                k,
                *[
                    round(v[z]["point"], 2)
                    for z in ("old_random", "decision_first", "decision_second", "decision_mask_first")
                ],
            )
    return dict(
        reader=reader, policies=policies, seeds=seeds, inputs=metadata, stats=stats, draws=draws
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=READERS)
    p.add_argument("--policies", default=",".join(CONDITIONS))
    p.add_argument("--seeds", default=str(SEEDS[0]))
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args()
    names = a.policies.split(",")
    seeds = list(map(int, a.seeds.split(",")))
    result = summarize(a.reader, names, seeds, a.draws)
    extra = "all" if tuple(names) == CONDITIONS else "-".join(names)
    save_json(OUT / f"{a.reader}_{extra}_{len(seeds)}s.json", result, overwrite=True)
