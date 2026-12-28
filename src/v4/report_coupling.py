"""Verify, aggregate, and jointly test the four randomized pairing studies."""

import argparse
import os
import itertools
import numpy as np

from tiebench import save_json, load_json, sha256_file
from . import coupling_fit as f, coupling_stats as st

b = f.b


def coords(a):
    pos = 4 * np.arange(len(a["read"]))[:, None] + a["read"]
    assert np.array_equal(np.sort(pos.ravel()), np.arange(len(a["q"])))
    return pos


def independent(raw, ref, a, draw):
    """Direct count without the product statistic, also checking reversed order."""
    wins = []
    for t, flag in enumerate(draw["assigned"]):
        z = slice(4 * t, 4 * t + 4)
        for model, is_m in zip(raw, [bool(flag), not bool(flag)], strict=True):
            aa, bb, cc, dd = (model[z] - ref[z])[a["read"][t]]
            s = (aa > bb, cc > dd)
            if aa == bb or cc == dd:
                wins.append(0.5)
            else:
                wins.append(float((s[0] == s[1]) == is_m))
    return 100.0 * np.mean(wins)


def path(task, reader, n):
    return f.OUT / task / f"{reader}_{n}.json"


def persist(target, data, check):
    if check or target.exists():
        assert load_json(target) == data
    else:
        print(save_json(target, data))


def compile_one(task, reader, n, check=False):
    rows = []
    designs = []
    sources = {}
    correct = []
    for seed in b.SEEDS[:n]:
        a, ref, d, order, cfg = f.setup(task, reader, seed)
        vals, meta, digest = f.read(f.folder(task, reader, seed), cfg, len(ref))
        assert os.environ.get("SLURM_JOB_ID") != meta["device"]["job"]
        base = f.f.folder(task, reader)
        orig = load_json(base / "complete.json")
        assert all(
            v["eval"]["layout"] == orig["eval"]["layout"]
            for v in meta["fit"]["arms"].values()
        )
        first = d["steps"][0]
        assert sorted(first.tolist()) == sorted(sum(order[0], []))
        source = meta["fit"]
        sources[str(seed)] = dict(
            receipt=digest,
            device=meta["device"],
            shared=source["shared"],
            initial=source["initial"],
            fork=source["fork"],
            seconds=source["seconds"],
            updates=cfg["updates"],
            schedule=cfg["training"],
            layout=cfg["physical"],
            sides={
                k: dict(
                    final=g["final"],
                    second=g["steps"][0],
                    last=g["steps"][-1],
                    eval=g["eval"],
                )
                for k, g in source["arms"].items()
            },
        )
        correct.append(independent(vals, ref, a, d))
        designs.append(d)
        rows.append(vals[:, coords(a)])
    pos = coords(a)
    length = (np.diff(a["offset"]) - a["q"])[pos]
    report = st.analyze(np.stack(rows), ref[pos], length, designs)
    primary = report["gain"]
    np.testing.assert_allclose(
        primary["recovery"]["recover"]["by_seed"], correct, atol=1.0e-10, rtol=0.0
    )
    print(task, reader, n, primary["intervals"]["recover"], primary["test"], flush=True)
    output = dict(
        protocol=f.PRE,
        task=task,
        reader=reader,
        seeds=list(b.SEEDS[:n]),
        cohort=cfg["cohort"],
        ref=cfg["ref"],
        train=len(d["assigned"]),
        held=len(a["read"]) - len(d["assigned"]),
        inputs=sources,
        preview=n < 3,
        verified=True,
        outcomes=report,
        programs=[
            sha256_file(x)
            for x in (
                __file__,
                st.__file__,
                f.__file__,
                st.fs.__file__,
                st.fs.sr.__file__,
            )
        ],
    )
    persist(path(task, reader, n), output, check)


def family(check):
    table = []
    for task, reader in itertools.product(b.TASKS, b.READERS):
        target = path(task, reader, 3)
        x = load_json(target)
        assert x["protocol"] == f.PRE and x["verified"] and not x["preview"]
        assert (
            x["seeds"] == list(b.SEEDS) and x["reader"] == reader and x["task"] == task
        )
        p = x["outcomes"]["gain"]
        table.append(
            dict(
                task=task,
                reader=reader,
                p=p["test"]["p"],
                recover=p["intervals"]["recover"],
                report=sha256_file(target),
            )
        )
    for d, v in zip(table, st.holm([v["p"] for v in table]), strict=True):
        d["holm"] = v
        d["positive"] = v < 0.05 and min(d["recover"]["by_seed"]) > 50.0
    result = dict(
        protocol=f.PRE, replicated=all(d["positive"] for d in table), contrasts=table
    )
    print(result)
    persist(f.OUT / "family.json", result, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=(*b.TASKS, "family"))
    p.add_argument("reader", choices=b.READERS, nargs="?")
    p.add_argument("--n", choices=(1, 3), type=int, default=3)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.task == "family":
        assert args.n == 3 and args.reader is None
        family(args.check)
    else:
        assert args.reader in b.READERS
        compile_one(args.task, args.reader, args.n, args.check)
