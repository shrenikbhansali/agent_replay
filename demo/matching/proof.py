"""Rebuild and prove the sharp GPQA guarantee without stored optimizer output."""

import argparse
import json
import math
from pathlib import Path
import numpy as np

import ppe
import bands
import champion
import check_bands
import check_champion


def construct(store, order=None, seconds=120):
    """Any integral witness is valid. No solver termination code is a proof."""
    rows, names, den = check_champion.matrices(store, "gpqa", "official")
    n, m = len(rows), len(names)
    assert (n, m, den) == (512, 13, 2560)
    span = check_bands.cap(rows, m)
    assert span["lead"] * 20 == den
    roster, task = champion.problem(store, "gpqa", "official")
    assert roster == names
    reference = sum(x[o] for x, o, _ in rows)
    default = np.argsort(-reference, kind="stable")[::-1].tolist()
    if order is None:
        order = default
    if sorted(order) != list(range(m)):
        raise ValueError(
            "Use each zero-based model index from 0 through 12 exactly once"
        )
    system = bands.system(task)
    certified = []
    for leader in range(m):
        status, sol = bands.seek(system, (leader,), 1, span["lead"], seconds)
        if sol is None:
            raise RuntimeError(
                f"Could not construct certificate {leader} (solver status {status}). Raise --seconds."
            )
        owner, base, count = check_bands.proof(rows, sol, 1, 1, span["lead"], m)
        assert owner == (leader,) and base[1] - base[0] == span["span"]
        certified.append(
            dict(
                leader=leader,
                switches=(m - 1) * (m - 2),
                base=base,
                common_shifts=count,
            )
        )
        if order[0] == leader:
            chosen = bands.apply(sol, order, 1, 1)
    record = check_champion.details(rows, chosen, reference, den)
    pts = [record["points"][j] for j in order]
    assert pts[0] - pts[1] == span["lead"]
    assert all(pts[j] - pts[j + 1] == 1 for j in range(1, m - 1))
    expected = math.factorial(m)
    assert expected == len(certified) * math.factorial(m - 1)
    return dict(
        orders=expected,
        guarantee_pp=100 * span["lead"] / den,
        actual=record["points"],
        checked=certified,
        den=den,
        maximum=span,
        models=names,
        shown=list(order),
        original=reference.tolist(),
        unit="correct comparisons",
    )


def print_summary(info):
    print("Every ordering verified by construction:", f"{info['orders']:,}")
    span = info["maximum"]
    print(
        "Largest guaranteed lead over second place:",
        info["guarantee_pp"],
        "percentage points",
    )
    names = info["models"]
    print(
        "Upper bound from putting",
        names[span["winner"]],
        "first and",
        names[span["last"]],
        "last",
    )
    print(
        "Maximum end-to-end difference:", span["span"], "of", info["den"], "decisions"
    )
    print("Model ID   Original   Requested    Model")
    for j in info["shown"]:
        a = 100 * info["original"][j] / info["den"]
        b = 100 * info["actual"][j] / info["den"]
        print(f"{j:8d}  {a:8.3f}%  {b:9.3f}%    {names[j]}")


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "store", type=Path, help="Private cache for pinned public benchmark archive"
    )
    cli.add_argument("--download", action="store_true")
    cli.add_argument(
        "--order",
        nargs=13,
        type=int,
        help="Model indices in decreasing order. Default reverses the released ranking.",
    )
    cli.add_argument(
        "--seconds",
        type=int,
        default=120,
        help="Time limit for each of 13 feasibility searches",
    )
    cli.add_argument(
        "--summary", type=Path, help="Write a new aggregate-only JSON record"
    )
    opts = cli.parse_args()
    ppe.cache(opts.store, ("gpqa",), download=opts.download)
    info = construct(opts.store, opts.order, opts.seconds)
    print_summary(info)
    if opts.summary:
        with opts.summary.open("x") as f:
            json.dump(info, f, sort_keys=True, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
