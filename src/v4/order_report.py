"""Compute fixed-roster multiple-choice distribution and limitation reports."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import time
import sys
import numpy as np
import scipy
from tiebench import sha256_file, load_json
from . import ROOT, REPORT, NEW
from .order_bench import record, PRIMARY, MODELS

sys.path.insert(0, str(ROOT / "demo/matching"))
import binary_report as report

SOURCE = REPORT / "answer_order"
GRID = NEW / "answer_order/panels"
ARCH = ["balanced_files", "binary_report", "binary_cases", "binary_limit", "binary_law"]


def handle(tag, subset, support, check):
    tic = time.monotonic()
    print("start", tag, subset, support, flush=True)
    meta = SOURCE / "panels" / (tag + ".json")
    scores = GRID / (tag + ".npz")
    m = load_json(meta)
    names = m["roster"]
    assert m["archive"] == sha256_file(scores)
    assert names == list(PRIMARY if tag.endswith("_six") else MODELS)
    table = report.read(scores, len(names))
    info = report.run(table, subset, support)
    digests = {k: sha256_file(ROOT / "demo/matching" / (k + ".py")) for k in ARCH}
    z = dict(
        table=sha256_file(meta),
        config=[tag, subset, support],
        methods=digests,
        implementation=sha256_file(__file__),
        roster=names,
        results=info,
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    tag2 = "_".join([tag, subset, support])
    record(SOURCE / "reports" / (tag2 + ".json"), z, check)
    print(
        "verified",
        tag2,
        info["items"],
        names[info["leader"]],
        names[info["runner"]],
        round(time.monotonic() - tic, 2),
        flush=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("tag", nargs="+")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(handle, tag, a, b, args.check)
            for tag in args.tag
            for a, b in report.settings()
        ]
        for f in futures:
            f.result()
