"""Numerical comparisons for the two vertex bounds. Uniform option laws."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from rounding import best


def public(work):
    root, name, entry = work
    payload = root / (name + ".npz")
    assert sha256(payload.read_bytes()).hexdigest() == entry["sha"]
    with np.load(payload, allow_pickle=False) as f:
        rows = np.split(f["options"].astype(np.int64), np.cumsum(f["sizes"])[:-1])
    out = {}
    for b in range(len(entry["names"])):
        case = best(rows, b)
        positive = str(b) in entry["rules"]
        if Q(case["ordered"]["lower"]) > Q(1, 2) or case["grade"]["ordered"]:
            assert positive, (name, b, case)
        if Q(case["upper"]) <= Q(1, 2):
            assert not positive
        out[str(b)] = case
    return name, out


def answer(work):
    import binary_report

    root, tag, subset, support = work
    m = 6 if tag.endswith("_six") else 10
    rows, _, _ = binary_report.select(
        binary_report.read(root / (tag + ".npz"), m), subset, support
    )
    t = [sum(Q(int(v[:, j].sum()), len(v)) for v in rows) for j in range(m)]
    order = sorted(range(m), key=lambda j: -t[j])
    b = order[1]
    return tag + "_" + subset + "_" + support, best(rows, b)


def execute(args):
    if args.answers:
        import binary_report

        ins = [(args.root, args.answers, a, b) for a, b in binary_report.settings()]
        fn = answer
    else:
        header = json.loads((args.root / "panels.json").read_text())
        ins = [
            (args.root, k, r)
            for k, r in header.items()
            if k not in ["repeat_gpqa", "instruction_gpqa"]
        ]
        assert len(ins) == 21
        fn = public
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        out = dict(ex.map(fn, ins))
    if not args.answers:
        all_rows = [e for w in out.values() for e in w.values()]
        for key in ("simple", "ordered"):
            print(
                key, len(all_rows), sum(Q(e[key]["lower"]) > Q(1, 2) for e in all_rows)
            )
        for i, e in out["original_gpqa"].items():
            print(
                i,
                *[
                    round(float(Q(k)) * 100, 3)
                    for k in [e["simple"]["lower"], e["ordered"]["lower"], e["upper"]]
                ],
            )
    if args.save:
        if not args.check and not args.save.exists():
            args.save.parent.mkdir(parents=True, exist_ok=True)
            with args.save.open("x") as f:
                f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
        assert json.loads(args.save.read_bytes()) == out
        print("confirmed", args.save.name)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required.")
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--answers")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--save", type=Path)
    p.add_argument("--check", action="store_true")
    execute(p.parse_args())
