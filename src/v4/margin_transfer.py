"""Evaluate the frozen source shifts on new selector comparisons.

No calibration on target for format or transfer. Joint has a new training
setup with no measured source reader. Its intercept contrast is estimated
on the original pair in its own two services.
"""

import argparse
import numpy as np

from tiebench import sha256_file, load_json, save_json
from .report_margin import analysis, AB, OUT, PLAN
from .margin import bank
from . import report_parity, allocation_eval, crosswork


def load_offsets(study, reader, seed):
    f = OUT / f"{study}_{reader}_{seed}.json"
    saved = load_json(f)
    assert saved["plan"] == sha256_file(PLAN) and saved["reader"] == reader and saved["seed"] == seed
    return {k: z["source"] for k, z in saved["cells"].items()}, saved["proof"], sha256_file(f)


def extract(paths, hashes, name, panel, order):
    raw = {}
    picks = {}
    for arm in AB:

        def series(m, s):
            key = name(m, s)
            folder = paths[arm]
            f = folder / (key + ".json")
            assert sha256_file(f) == hashes[arm][key]
            return load_json(f)["scores"]

        records = [[series(m, s) for s in (0, 1)] for m in (order[0], order[2])]
        values = lambda k: np.array([[[r[k] for r in v] for v in w] for w in records])
        raw[arm], picks[arm] = values("probs"), values("pick")
    return bank(panel, order, raw, picks)


def sql(mode, task, reader, seed):
    banks = report_parity.input_banks()
    layout = report_parity.setups(mode, task)
    proof = {}
    paths = {}
    hashes = {}
    for a in AB:
        _, render, contract, link = report_parity.read_one(mode, task, reader, a, seed, banks)
        paths[a] = report_parity.location(mode, task, reader, a, seed)
        hashes[a] = load_json(paths[a] / "complete.json")["files"]
        if a == "A":
            same = (render, contract)
        assert same == (render, contract)
        proof[a] = link["done"]
    prior = None
    if mode == "format":
        prior, links, proof["previous"] = load_offsets("bird", reader, seed)
        for a in AB:
            _, ref = report_parity.reused(reader, a, seed)
            assert links[a]["sha"] == ref["stamp"]
    groups = {}
    for t, c, x, z, _ in layout:
        label = str(c) if mode == "format" else t
        groups[label] = extract(
            paths, hashes, lambda m, s: f"{t}_{m}_{s}_{c}", banks[t], (x, report_parity.RIGHT, z)
        )
    assert len(groups) == 2
    return analysis(groups, prior), proof


def transfer(reader, seed):
    prior, links, source = load_offsets("dual", reader, seed)
    banks, _, proof = allocation_eval.panel(reader, AB, [seed], "transfer")
    proof["previous"] = source
    paths = {a: crosswork.FOLDER / "transfer" / crosswork.label(reader, a, seed) for a in AB}
    hashes = {a: load_json(paths[a] / "complete.json")["files"] for a in AB}
    for a in AB:
        _, reference = crosswork.verify_fit(reader, a, seed)
        assert reference == links[a]
    panels = {}
    for t, p in banks.items():
        panels[t] = extract(
            paths,
            hashes,
            lambda m, s: f"{t}_{m}_{s}",
            p,
            (crosswork.ORIG, crosswork.FIXED, crosswork.MAIN),
        )
    # A favors first on SQL and last on code, regardless of which SQL
    # dataset is used. The frozen shifts follow this mapping.
    result = {}
    for t in ("public_bird", "spider"):
        report = analysis(
            {t: panels[t], "apps": panels["apps"]}, {t: prior["bird"], "apps": prior["lcb"]}
        )
        if "apps" in result:
            assert report["apps"] == result["apps"]
        result.update(report)
    return result, proof


def run(mode, task, reader, seed):
    if mode == "transfer":
        assert task == "both"
        cells, proof = transfer(reader, seed)
    else:
        cells, proof = sql(mode, task, reader, seed)
    save_json(
        OUT / f"{mode}_{task}_{reader}_{seed}.json",
        dict(
            plan=sha256_file(PLAN),
            cells=cells,
            proof=proof,
            reader=reader,
            seed=seed,
            task=task,
            calibration="own old pair" if mode == "joint" else "source only",
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("format", "joint", "transfer"))
    p.add_argument("task", choices=("bird", "spider", "both"))
    p.add_argument("reader", choices=("qwen3", "o37"))
    p.add_argument("seed", type=int)
    run(**vars(p.parse_args()))
