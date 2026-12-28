"""Compute both directions on the exact intersection of eligible questions."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np

from tiebench import sha256_file, load_json
from . import ROOT, REPORT, NEW
from .order_bench import record, PRIMARY, MODELS
from . import regrade_pin

sys.path.insert(0, str(ROOT / "demo/matching"))
import binary_report as report
import answer_transfer as method

PAIR = ["answer_order", "answer_retest"]
ARCH = ["answer_transfer", "binary_report", "binary_law", "score_columns"]


def handle(tag, subset, support, check):
    assert sha256_file(regrade_pin.PLAN) == regrade_pin.STUDY
    names = list(PRIMARY if tag.endswith("_six") else MODELS)
    tables, hashes = [], []
    for experiment in PAIR:
        meta = REPORT / experiment / "panels" / (tag + ".json")
        scores = NEW / experiment / "panels" / (tag + ".npz")
        m = load_json(meta)
        assert m["archive"] == sha256_file(scores)
        assert m["roster"] == names
        tables.append(report.read(scores, len(names)))
        hashes.append(sha256_file(meta))
    info = method.run(*tables, subset, support)
    code = {k: sha256_file(ROOT / "demo/matching" / (k + ".py")) for k in ARCH}
    z = dict(
        decision=regrade_pin.STUDY,
        tables=hashes,
        config=[tag, subset, support],
        methods=code,
        routine=sha256_file(__file__),
        roster=names,
        results=info,
        numpy=np.__version__,
    )
    tag2 = "_".join([tag, subset, support])
    record(REPORT / PAIR[1] / "transfer" / (tag2 + ".json"), z, check)
    line = info["forward"]
    print(
        "verified",
        tag2,
        line["summary"]["n"],
        names[line["frozen"]["runner"]],
        [line[x]["tests"]["1"]["coin"] for x in ("initial", "frozen", "refit")],
        line["frozen"]["tests"]["1"]["majority"],
        flush=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("tag", nargs="+")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(handle, tag, a, b, args.check)
            for tag in args.tag
            for a, b in report.settings()
        ]
        for job in jobs:
            job.result()
