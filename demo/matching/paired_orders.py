"""Re-solve the two calibrated six-judge ranking problems from option totals.

The program needs no individual solutions, responses, or inference. With
--cache it also checks the option order against the full public data. Each
newly found file is tested with exact integers before being counted.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

import audit_joint as au
from audit_gpqa import prepare, require
from find_joint import find, problem
import ppe


def read(folder, name):
    h = json.loads((folder / "panels.json").read_bytes())[name]
    file = folder / (name + ".npz")
    require(sha256(file.read_bytes()).hexdigest() == h["sha"], "table digest")
    with np.load(file, allow_pickle=False) as rec:
        vals, n, old = (rec[j] for j in ("options", "sizes", "index"))
        require(
            all(x.dtype.kind in "iu" and x.dtype.itemsize <= 4 for x in (vals, n, old)),
            "small integer arrays",
        )
        vals, n, old = (x.astype(np.int64) for x in (vals, n, old))
    m = 13 if name.startswith("original") else 6
    require(n.shape == old.shape == (512,) and min(n) >= 1 and max(n) <= 120, "sizes")
    require((old >= 0).all() and (old < n).all(), "released options")
    require(
        vals.shape == (sum(n), m)
        and 0 <= vals.min()
        and vals.max() <= (5 if m == 13 else 20),
        "credits",
    )
    require(len(h["names"]) == m and len(set(h["names"])) == m, "model names")
    offset = n.cumsum() - n
    require(vals[offset + old].sum(0).tolist() == h["reference"], "baseline")
    return vals, n, old, h["names"]


def panel(folder, task, doc):
    a, n, old, names = read(folder, "original_" + task)
    b, m, ref, judges = read(folder, "joint_" + task)
    require(doc["references"] == names and judges == doc["judges"], "model order")
    require(
        np.array_equal(n, m) and np.array_equal(old, ref),
        "different starts or released options",
    )
    table = np.split(np.column_stack((b, a)), n.cumsum()[:-1])
    original = np.stack([x[j] for x, j in zip(table, old, strict=True)])
    require(
        np.array_equal(au.blocks(original), np.asarray(doc["baseline"])[:, :19]),
        "released groups",
    )
    for case in doc["cases"].values():
        dual = case["bound"]
        require(
            au.support(table, original, dual) == dual["maxima"],
            "maximization over all aligned options",
        )
    return table, original, old


def compare(cache, task, table, sel, credits=None):
    data, meta = ppe.load(cache, task)
    rows = prepare(data)
    h = sha256()
    for i, ((good, bad, side, z), t, o) in enumerate(
        zip(rows, table, sel, strict=True)
    ):
        order = sorted(z)
        require(order.index(bad) == o and len(order) == len(t), "option indexing")
        require(
            np.array_equal(np.stack([z[v] for v in order]), t[:, 6:]),
            "scalar option alignment",
        )
        h.update(
            json.dumps(
                [
                    i,
                    list(map(int, good)),
                    list(map(int, bad)),
                    list(map(int, side)),
                    [list(map(int, v)) for v in order],
                ],
                separators=(",", ":"),
            ).encode()
        )
    if credits is not None:
        fresh, _ = au.tables(data, credits)
        require(
            all(
                np.array_equal(x[:, :19], v) for x, v in zip(fresh, table, strict=True)
            ),
            "joint option alignment",
        )
    return h.hexdigest(), meta["models"][:13]


def process(inp):
    t, old, prep, target, rule, proof, seconds = inp
    r = find(t, old, prep, target, rule, proof, seconds)
    require(
        r["result"] == "found",
        "No feasible certificate found before timeout. Increase --seconds.",
    )
    return r


# Avoid copying the tables on each task. Each worker receives a batch of orders.
def batch(group):
    t, old, target, rule, w, jobs, seconds = group
    prep = problem(t, old)
    return {
        i: process(
            (
                t,
                old,
                prep,
                target,
                rule,
                dict(order=au.ORDERS[i].tolist(), gaps=w[i][:5], controls=w[i][5:]),
                seconds,
            )
        )
        for i in jobs
    }


def one(
    folder,
    location,
    task,
    cache=None,
    grids=None,
    all_orders=False,
    workers=1,
    seconds=60,
    reference=None,
):
    doc = json.loads((location / (task + "_records.json")).read_bytes())
    au.verify(task, doc)
    table, old, sel = panel(folder, task, doc)
    data = {"alternatives": sum(map(len, table)), "source": {}, "rules": {}}
    if cache is not None:
        native = np.load(grids / (task + ".npy"), allow_pickle=False) if grids else None
        digest, names = compare(cache, task, table, sel, native)
        require(names == doc["references"], "reference order")
        if reference:
            require(digest == reference[task], "legal option fingerprint")
        data["source"]["key"] = digest
        data["source"]["credits"] = grids is not None
    w = json.loads((location / "multipliers.json").read_bytes())[task]
    for rule, target in au.TARGETS[task].items():
        i = au.ORDERS.tolist().index(doc["cases"][rule]["bound"]["order"])
        require(len(w[rule]) == 720, "one vector per order")
        jobs = list(range(720)) if all_orders else [i]
        if len(jobs) == 1:
            z = batch((table, old, target, rule, w[rule], jobs, seconds))
        else:
            n = min(720, 4 * workers)
            plan = [
                (table, old, target, rule, w[rule], jobs[offset::n], seconds)
                for offset in range(n)
            ]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                z = {k: v for r in pool.map(batch, plan) for k, v in r.items()}
        require(sorted(z) == jobs, "order coverage")
        lo = min(
            (c["gaps"][0] if rule == "lead" else min(c["gaps"])) for c in z.values()
        )
        hi = min(c["upper"] for c in z.values())
        require(lo == target == hi, "extremal guarantee")
        data["rules"][rule] = dict(orders=len(z), lower=lo, upper=hi, limiting_index=i)
        print(task, rule, data["rules"][rule], flush=True)
    return data


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions.")
    parser = ArgumentParser(description=__doc__)
    home = Path(__file__).resolve().parent
    parser.add_argument("--root", type=Path, default=home)
    parser.add_argument("--records", type=Path, default=home)
    parser.add_argument(
        "--cache", type=Path, help="Unmodified public PPE data with local cache."
    )
    parser.add_argument(
        "--grids", type=Path, help="Optional local replay grids. Requires --cache."
    )
    parser.add_argument(
        "--tasks", nargs="+", choices=list(au.TARGETS), default=list(au.TARGETS)
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Check all 720 orders per task and objective.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.grids and not args.cache:
        parser.error("Need --cache with --grids")
    if args.cache:
        ppe.cache(args.cache, tuple(args.tasks), download=False)
    fingerprints = args.root / "option_keys.json"
    keys = json.loads(fingerprints.read_text()) if fingerprints.exists() else None
    z = {
        task: one(
            args.root,
            args.records,
            task,
            args.cache,
            args.grids,
            args.all,
            args.workers,
            args.seconds,
            keys,
        )
        for task in args.tasks
    }
    if args.save:
        if not args.check and not args.save.exists():
            with args.save.open("x") as f:
                f.write(json.dumps(z, indent=1, sort_keys=True) + "\n")
        require(json.loads(args.save.read_bytes()) == z, "result")
        print("verified", args.save.name)
