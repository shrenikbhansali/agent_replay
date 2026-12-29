"""Verify the signed wrong-value contrasts and prepare a de-identified grade array."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import trace_correction as cor, trace_numbers as nums, trace_data as d
from .order_inputs import digest


def export(reader, phase, check):
    report = cor.TARGET / f"{reader}_{phase}.json"
    rec = load_json(report)
    assert rec["program"] == sha256_file(cor.__file__) and rec["protocol"] == cor.LOCK
    full, checks, seeds = cor.r.collect(reader, phase)
    assert rec["sources"] == checks and rec["seeds"] == list(seeds)
    items = cor.cohorts()
    namespace = tuple(full["gsm"])
    data = defaultdict(dict)
    for arm in namespace:
        ys = [
            cor.values(reader, arm, s, items, full)
            for s in (seeds if arm != "base" else seeds[:1])
        ]
        for t in cor.TASKS:
            data[t][arm] = np.stack(
                [p[t] for p in ys] if arm != "base" else [ys[0][t]] * len(seeds)
            )
    source = load_json(nums.OUTPUT)
    assert source["measured"] == sha256_file(nums.PACK)
    result = {}
    with np.load(nums.PACK, allow_pickle=False) as f:
        assert digest(dict(f)) == source["digest"]
        for j, t in enumerate(cor.TASKS):
            compare = cor.evaluation(
                items[t],
                data[t],
                namespace,
                152621 + 10 * j + d.READERS.index(reader) * 100,
            )
            assert compare == rec["panels"][t]
            assert compare["ids"] == hx([a[0] for a in items[t]])
            x = np.asarray([a[-1] for a in items[t]], "u1")
            for flag, label in (
                ("ceiling", "executable"),
                ("unseen", "both_bad_unseen"),
                ("distinct", "distinct"),
            ):
                assert np.array_equal(
                    x[:, cor.FLAGS.index(flag)], f[t][:, nums.FLAGS.index(label)]
                )
            distinct = x[:, cor.FLAGS.index("distinct")].astype(bool)
            # Retain matched numerical grades on every row, and flags for choosing
            # each of two specific wrong answers only on the distinct subset.
            matrix = np.stack([data[t][arm] for arm in namespace]).astype("u1")
            assert (
                np.isin(matrix, [0, 1]).all()
                and (matrix[:, :, distinct].sum(-1) <= 1).all()
            )
            matrix[:, :, ~distinct, :, 1:] = 0
            result[t] = matrix
            result[t + "_pop"] = x
    name = f"{reader}_{phase}"
    archive = d.RAW / "correction" / (name + ".npz")
    if not archive.exists() and not check:
        archive.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archive, **result)
    with np.load(archive, allow_pickle=False) as f:
        assert digest(dict(f)) == digest(result)
    receipt = cor.TARGET / "release" / (name + ".json")
    info = dict(
        program=sha256_file(__file__),
        source=sha256_file(report),
        numeric=sha256_file(nums.OUTPUT),
        arms=list(namespace),
        flags=list(cor.FLAGS),
        archive=sha256_file(archive),
        digest=digest(result),
    )
    if not receipt.exists() and not check:
        save_json(receipt, info)
    assert load_json(receipt) == info
    print(name, {k: v.shape for k, v in result.items()}, hx(info))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("reader", choices=d.READERS)
    cli.add_argument("phase", choices=("extra", "all"))
    cli.add_argument("--check", action="store_true")
    export(**vars(cli.parse_args()))
