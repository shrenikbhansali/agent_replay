"""Apply the moment certificate to the two PPE rosters and the answer-order grids."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import limited_draw as ld


def public(work):
    root, key, header = work
    data = root / (key + ".npz")
    assert sha256(data.read_bytes()).hexdigest() == header["sha"]
    with np.load(data, allow_pickle=False) as f:
        rows = np.split(f["options"].astype(np.int64), np.cumsum(f["sizes"])[:-1])
        totals = sum(v[i] for v, i in zip(rows, f["index"], strict=True)).tolist()
        assert totals == header["reference"]
    a, b = header["order"][:2]
    assert sorted(totals, reverse=True)[:2] == [totals[a], totals[b]]
    expect = header["expectation"]
    assert sorted(expect, reverse=True)[:2] == [expect[a], expect[b]]
    ans = ld.panel(rows, a, b, independently=key == "original_gpqa")
    if key == "original_gpqa":
        focal = ans["rivals"][str(b)]
        assert focal["mean"] == "-424409/7560"
        assert focal["variance"] == "8425230967/57153600"
        assert focal["independent"][1] == 1408435208
        assert sum(z["independent"][1] for z in ans["rivals"].values()) <= 1520000000
    return key, ans


def orders(work):
    import binary_report
    from fractions import Fraction as Q

    root, tag, u, w = work
    m = 6 if tag.endswith("_six") else 10
    meta = tag + "_" + u + "_" + w
    rows, _, _ = binary_report.select(
        binary_report.read(root / (tag + ".npz"), m), u, w
    )
    mean = [sum(Q(int(v[:, j].sum()), len(v)) for v in rows) for j in range(m)]
    a, b = sorted(range(m), key=lambda j: -mean[j])[:2]
    return meta, ld.panel(rows, a, b)


def evaluate(args):
    if args.orders is None:
        hdr = json.loads((args.root / "panels.json").read_text())
        workload = [
            (args.root, key, h)
            for key, h in hdr.items()
            if key.startswith(("original_", "joint_")) and "_rmb_" not in key
        ]
        assert len(workload) == 10
        fn = public
    else:
        import binary_report

        workload = [(args.root, args.orders, u, w) for u, w in binary_report.settings()]
        fn = orders
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(pool.map(fn, workload))
    summary = (
        results["original_gpqa"]
        if fn == public
        else results[args.orders + "_all_whole"]
    )
    for field in ("orders", "runner_upper", "strict_any", "weak_any"):
        print(field, summary[field])
    if args.save:
        if not args.save.exists() and not args.check:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            with args.save.open("x") as dest:
                json.dump(results, dest, indent=2, sort_keys=True)
                dest.write("\n")
        assert json.loads(args.save.read_text()) == results
        print("verified", args.save.name)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--orders")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--save", type=Path)
    p.add_argument("--check", action="store_true")
    evaluate(p.parse_args())
