"""New evaluation run from a fully fitted GenSelect pilot whose evaluation timed out.

Never mix old incomplete scores into a new evaluation or recreate a missing
initialization hash. After the pilot, use the cached training metadata instead.
"""

import os
import re
import sys
from tiebench import hx, sha256_file, save_json, git_head_sha
from . import RUN
from .choice import load_reader, infer
from .public import data
from .recover import settings


def rescore(job):
    log, cfg = settings(job)
    assert "DUE TO TIME LIMIT" in log and cfg.tag == "pilot" and cfg.seed == 140101 and not cfg.smoke
    location = RUN / "gs" / cfg.tag / f"{cfg.reader}_{cfg.arm}_{cfg.seed}"
    assert not any(
        (location / f).exists()
        for f in ["complete.json", "scores.json", "training.json", "recovered.json"]
    )
    adapter = location / "adapter"
    sha = sha256_file(adapter / "adapter_model.safetensors")
    model, tok = load_reader(cfg.reader, adapter)
    rows, tests, meta = data(tok, cfg.reader, cfg.arm, cfg.seed)
    steps = len(rows) // 8
    assert len(rows) % 8 == 0 and str(meta) in log and f"fit {steps} {steps} mean loss" in log
    assert cfg.arm + " released" in log
    stats = dict(
        steps=steps,
        lr=cfg.lr,
        seed=cfg.seed,
        batch=8,
        micro=2,
        rank=16,
        n=len(rows),
        order=hx([v.uid for v in rows]),
        prompt_digest=hx([hx(v.prompt) for v in rows]),
        targets=hx([v.credit for v in rows]),
        valid=hx([v.valid for v in rows]),
        tokens=sum(len(v.prompt) for v in rows),
        adapter=sha,
    )
    scores = {k: infer(model, tok, r) for k, r in tests.items()}
    assert sha == sha256_file(adapter / "adapter_model.safetensors")
    old = re.findall(r"^infer (\d+) s [\d.]+ accuracy ([\d.]+)", log, re.M)
    differences = {}
    for k, (n, acc) in zip(tests, old):
        assert int(n) == len(scores[k])
        now = 100 * sum(v["correct"] for v in scores[k]) / int(n)
        differences[k] = round(now - float(acc), 6)
    digest = save_json(location / "scores.json", scores)
    save_json(
        location / "recovered.json",
        dict(
            args=vars(cfg),
            stats=stats,
            meta=meta,
            sha=digest,
            recovered_from=job,
            rescored_by=os.environ.get("SLURM_JOB_ID"),
            rescore_head=git_head_sha(),
            prior_change=differences,
            head_at_start=re.search(r"commit ([a-f0-9]{40})", log).group(1),
        ),
    )
    print("full rescore", digest, "difference versus earlier logged views", differences)


if __name__ == "__main__":
    rescore(sys.argv[1])
