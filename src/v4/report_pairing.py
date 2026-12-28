"""Verify and analyze the balanced pairings on two random training halves."""

import argparse
from collections import Counter
import os
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import pairing_fit as f, pairing_stats as st

d = f.d


def verify_assignment(task, grade, split):
    key = load_json(d.KEYS)[task]
    n = 2 * len(split["split"])
    ids = sorted(
        range(n),
        key=lambda i: (
            *[grade[i, j] - grade[i, j + 1] for j in range(3)],
            *grade[i],
            hx([key["sorting"], i]),
        ),
    )
    aligned = []
    for i, j in zip(ids[::2], ids[1::2], strict=True):
        aligned.append((i, j) if int(hx([key["arm"], i, j]), 16) % 2 else (j, i))
    assert np.array_equal(split["split"], np.array(aligned, int))
    membership = {q: 1 - 2 * k for row in aligned for k, q in enumerate(row)}
    for name in ("assigned", "exact_gaps"):
        block, coin = split["panels"][name]
        if not len(block):
            continue
        assert np.array_equal(
            [membership[i] for i in block.ravel()], d.planes(block, coin).ravel()
        )
    for a, b in aligned:
        assert (
            membership[a] != membership[b]
            and grade[a, 1] > grade[a, 2]
            and grade[b, 1] > grade[b, 2]
        )


def verify_order(task, seed, arm, pair, layout, split, a):
    key = load_json(d.KEYS)[task]
    active = split["split"][:, d.ARMS.index(arm)]
    seen = set()
    steps = np.array_split(np.arange(len(layout)), 2)
    for epoch, idx in enumerate(steps, 1):
        order = sorted(
            range(len(active)),
            key=lambda i: hx([key["order"], "pairing", seed, epoch, i]),
        )
        used = []
        for j, pos in enumerate(idx):
            covered = sum(layout[pos], [])
            assert sorted(covered) == sorted(order[d.BATCH * j : d.BATCH * (j + 1)])
            for k in covered:
                i = active[k]
                assert np.array_equal(pair[k], 4 * i + a["read"][i, 1:3])
                used.append(int(i))
                seen.update(map(int, pair[k]))
        assert Counter(used) == Counter(active.tolist())
    assert len(seen) == 2 * len(active)
    return seen


def check_values(scores, ref, panels, val):
    """Recompute the test accuracies one matching at a time from score signs."""
    both = scores[:, :, 1] - ref
    for k, (blocks, coin) in panels.items():
        if not len(blocks):
            assert val[k] == {"n": 0}
            continue
        for direction in (1, -1):
            tests = []
            for (q, r), bit in zip(blocks, coin, strict=True):
                if bit * direction < 0:
                    q, r = r, q
                tests.extend([(q, 0, 2), (q, 1, 3), (r, 0, 1), (r, 2, 3)])
            assert len(tests) == blocks.size * 2
            row, first, last = np.array(tests).T
            a = both[:, :, row, first]
            b = both[:, :, row, last]
            res = (a > b).astype(float) * 100 + (a == b) * 50.0
            for j, name in enumerate(("X", "Y")):
                key = name + ("1" if direction == 1 else "2")
                item = val[k]["summaries"][key]
                np.testing.assert_allclose(
                    res[:, j].mean(1), item["per_seed"], atol=1e-10, rtol=0
                )


def report(task, reader, n, check):
    a, extra, assignment, (ref, metadata, sig) = f.base(task, reader)
    verify_assignment(task, extra["grade"], assignment)
    jobs = {metadata["device"]["job"]}
    inputs = dict(
        reference=dict(
            receipt=sig, device=metadata["device"], evaluation=metadata["eval"]
        )
    )
    index = a["read"] + 4 * np.arange(len(a["read"]))[:, None]
    length = (np.diff(a["offset"]) - a["q"])[index]
    runs = []
    code = {}
    seeds = d.SEEDS[:n]
    for seed in seeds:
        pair = []
        seen = set()
        for arm in d.ARMS:
            setting, edges, steps = f.cfg(task, reader, arm, seed, a, assignment, sig)
            ids = verify_order(task, seed, arm, edges, steps, assignment, a)
            assert not ids.intersection(seen)
            seen.update(ids)
            x, z, receipt = f.read(f.folder(task, reader, arm, seed), setting, len(ref))
            fit = z["fit"]
            assert code.setdefault(seed, (fit["initial"], setting["steps"])) == (
                fit["initial"],
                setting["steps"],
            )
            assert all(
                t["layout"] == metadata["eval"]["layout"] for t in fit["measures"]
            )
            assert fit["initial"]["digest"] != fit["measures"][-1]["weights"]["digest"]
            jobs.add(z["device"]["job"])
            pair.append(x[:, index])
            inputs[f"{arm}_{seed}"] = dict(
                digest=receipt,
                device=z["device"],
                initial=fit["initial"],
                seconds=fit["seconds"],
                epochs=fit["measures"],
                losses=[fit["loss"][0], fit["loss"][-1]],
                steps=setting["updates"],
                assignment=setting["membership"],
            )
        assert len(seen) == 4 * len(assignment["split"])
        runs.append(np.stack(pair))
    assert os.environ.get("SLURM_JOB_ID") not in jobs
    scores = np.stack(runs)
    views = st.analyze(scores, ref[index], length, assignment["panels"], task)
    check_values(scores, ref[index], assignment["panels"], views["gain"]["two"])
    for phase in ("one", "two"):
        for k, y in views["gain"][phase].items():
            if not y["n"]:
                continue
            print(
                task,
                reader,
                n,
                phase,
                k,
                y["n"],
                [
                    (key, round(y["summaries"][key]["point"], 4))
                    for key in ("D1", "D2", "swing", "BC_advantage", "AD_advantage")
                ],
                flush=True,
            )
    result = dict(
        protocol=d.PRE,
        task=task,
        reader=reader,
        seeds=list(seeds),
        preliminary=n < 3,
        design=sha256_file(d.path(task)),
        cohort=sha256_file(f.b.lock(task)),
        inputs=inputs,
        draws=st.DRAWS,
        records=views,
        receipt_checks=True,
        methods=[
            sha256_file(k) for k in (__file__, d.__file__, f.__file__, st.__file__)
        ],
    )
    path = d.OUT / task / f"{reader}_{n}.json"
    if check or path.exists():
        assert load_json(path) == result
    else:
        print(save_json(path, result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=d.TASKS)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("--n", type=int, choices=(1, 3), default=3)
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
