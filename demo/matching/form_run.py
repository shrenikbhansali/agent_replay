"""Analyze a fixed number of uniformly sampled alternatives per question."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
from forms import describe_bank


def study(work):
    start = time.monotonic()
    label, root, tag, group, sizes = work
    if type(group) == dict:
        path = root / (tag + ".npz")
        assert sha256(path.read_bytes()).hexdigest() == group["sha"]
        with np.load(path, allow_pickle=False) as f:
            rows = np.split(f["options"].astype(np.int64), np.cumsum(f["sizes"])[:-1])
        a, b = group["order"][:2]
        den = group["denominator"]
        ks = [1, (den + 99) // 100]
    else:
        import binary_report as br

        m = 6 if tag.endswith("_six") else 10
        scores = br.read(root / (tag + ".npz"), m)
        rows, _, _ = br.select(scores, *group)
        avg = [sum(Q(int(x[:, j].sum()), len(x)) for x in rows) for j in range(m)]
        a, b = sorted(range(m), key=lambda j: -avg[j])[:2]
        ks = [1, (len(rows) + 99) // 100]
    info = describe_bank(rows, a, b, ks, sizes=sizes)
    c = info["experiments"][0]["tests"][0]
    print(
        label,
        len(rows),
        c["all"],
        c.get("forms_majority"),
        round(time.monotonic() - start, 2),
        flush=True,
    )
    return label, info


def execute(a):
    if a.order:
        import binary_report as br

        work = [
            (a.order + "_" + s + "_" + r, a.root, a.order, (s, r), a.sizes)
            for s, r in br.settings()
        ]
    else:
        meta = json.loads((a.root / "panels.json").read_bytes())
        work = [
            (key, a.root, key, entry, a.sizes)
            for key, entry in meta.items()
            if key.startswith(("original_", "joint_")) and "_rmb_" not in key
        ]
        assert len(work) == 10
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        z = dict(ex.map(study, work))
    if a.save:
        if not a.check and not a.save.exists():
            a.save.parent.mkdir(parents=True, exist_ok=True)
            with a.save.open("x") as f:
                f.write(json.dumps(z, indent=1, sort_keys=True) + "\n")
        assert json.loads(a.save.read_bytes()) == z
        print("verified", a.save.name)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use assertions.")
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--sizes", type=int, nargs="+", default=[3, 2, 6, 12, 24])
    p.add_argument("--order")
    p.add_argument("--check", action="store_true")
    execute(p.parse_args())
