"""Stress-test each alternative proposer on development prompts before loading any larger bank."""

from pathlib import Path
import os
import sys
from tiebench import sha256_file
from . import ROOT
from .award_data import OUT, load, store
from .plus_generate import runtime


def run(key):
    from . import award_collect as c, recognition_infer as inf, math_generate as mg

    inf.setup()
    model, tok = mg.load_model(key)
    lens = []
    finished = 0
    for domain in ("math", "code"):
        prompts = sorted(
            (inf.render(tok, key, c.solve(domain, r)) for r in load(domain)),
            key=len,
            reverse=True,
        )[:8]
        rows = inf.propose(
            model,
            tok,
            prompts,
            [
                inf.seed(domain, "award-shift-smoke", 0, j, "draw", key)
                for j in range(8)
            ],
            96,
        )
        lens.extend(x["n"] for x in rows)
        finished += sum(x["stop"] is not None for x in rows)
    assert len(lens) == 16 and min(lens) > 0
    report = dict(
        key=key,
        n=len(lens),
        finished=finished,
        source=sha256_file(Path(__file__)),
        job=os.environ["SLURM_JOB_ID"],
        model=sha256_file(ROOT / f"env/{key}.json"),
        passed=True,
    )
    store(OUT / "mixed" / f"smoke-{key}.json", report)
    print(report)


if __name__ == "__main__":
    with runtime(sys.argv[1]):
        run(sys.argv[1])
