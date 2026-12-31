"""Classify program behavior separately from the single-table syntax contract."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
import numpy as np
from tiebench import sha256_file
from . import recombine as r, recombine_report as report, python_eval as runner
from .award_data import read, store

LOCK = r.ROOT / "prereg/v4_recombine_sensitivity.md"


def behavior(text):
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    _, result = runner.run(text, "f", [[i] for i in range(12)])
    if all(ok and type(v) is int for ok, v in result) and len(result) == 12:
        return [v for ok, v in result]
    return None


def stats(x):
    z = x.reshape(-1, 4)
    return dict(
        trials=len(z),
        mixed_correct=int((z[:, 1] == "12").sum() + (z[:, 2] == "21").sum()),
        both=int(((z[:, 1] == "12") & (z[:, 2] == "21")).sum()),
        whole_correct=int((z[:, 0] == "11").sum() + (z[:, 3] == "22").sum()),
        wrong_copy=int(np.isin(z[:, 1:3], ["11", "22"]).sum()),
        specific_error=int((z[:, 2] == "12").sum()),
        invalid=int((z == "invalid").sum()),
    )


def main(k, part):
    os.umask(0o077)
    assert k in r.KEYS and part in ("core", "controls")
    arms = ("base", "live-0", "live-1") if part == "core" else r.tb.ARMS[2:]
    tasks = r.tasks("pilot")
    results = {}
    for arm in arms:
        seed = 0 if arm == "base" else r.tb.SEEDS[0]
        old, receipt = report.check("pilot", k, arm, seed, tasks)
        path = r.locate("pilot", k, arm, seed)
        outputs = [
            a
            for i in range(0, len(tasks), 192)
            for a in read(path / f"{i}.json")["answers"]
        ]
        unique = sorted({x["raw"] for x in outputs})
        with ThreadPoolExecutor(4) as pool:
            values = dict(zip(unique, pool.map(behavior, unique), strict=True))
        new = []
        for a, (_, options) in zip(outputs, tasks, strict=True):
            v = values[a["raw"]]
            new.append(
                "invalid"
                if v is None
                else r.ASSIGN[options.index(v)]
                if v in options
                else "other"
            )
        all_inputs = np.array(new).reshape(old.shape)
        ended = np.array([x["ended"] for x in outputs]).reshape(old.shape)
        normal = np.where(ended, all_inputs, "invalid")
        # Keep discrepancies visible even on conventionally parsed outputs.
        mismatches = int(((old != "invalid") & (old != normal)).sum())
        results[arm] = dict(
            receipt=receipt,
            unique=len(unique),
            mismatches=mismatches,
            strict=stats(old),
            terminated=stats(normal),
            including_cap=stats(all_inputs),
        )
        print(k, arm, results[arm], flush=True)
    store(
        r.HOME / f"sensitivity-{k}-{part}.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            results=results,
            script=sha256_file(Path(__file__)),
            plan=sha256_file(LOCK),
            runner=sha256_file(runner.__file__),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
