"""Compare preregistered ordering rules on previously scored unrestricted development writers."""

import argparse
import json
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import REPORT
from .report_cross_development import assemble, MODELS, READERS
from .cross_metrics import sampler
from .shared_order import PLAN, compare


def report(task, reader, draws=10000):
    meta, p, panels = assemble(task, reader)
    path = REPORT / "cross_development" / f"{task}_{reader}.json"
    prev = load_json(path)
    for k in ("inputs", "bank", "receipts"):
        assert prev[k] == json.loads(json.dumps(meta[k]))
    result = {}
    stats = sampler(p.cluster, draws)
    for line, (pair, writers, sample, labels, support, _) in panels.items():
        d = compare(pair, support, labels, writers, sample)
        cell = {k: stats(z) for k, z in d.items()}
        z = cell["policy_vs_common"]
        print(
            task,
            reader,
            line,
            *[round(cell[k]["point"], 2) for k in ("mixed", "common", "personal", "policy", "direct")],
            "delta",
            round(z["point"], 2),
            np.round(z["ci95"], 2).tolist(),
            "flags",
            round(cell["check_only_vs_common"]["point"], 2),
            "identity",
            round(cell["unscreened_vs_common"]["point"], 2),
            flush=True,
        )
        result[line] = dict(pair=list(pair), stats=cell)
    out = dict(
        task=task,
        reader=reader,
        draws=draws,
        seeds=meta["seeds"],
        n=meta["n"],
        protocol=sha256_file(PLAN),
        development=sha256_file(path),
        results=result,
    )
    save_json(REPORT / "shared_order" / f"{task}_{reader}.json", out, overwrite=True)


if __name__ == "__main__":
    u = argparse.ArgumentParser()
    u.add_argument("task", choices=MODELS)
    u.add_argument("reader", choices=READERS)
    report(**vars(u.parse_args()))
