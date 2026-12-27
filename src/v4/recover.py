"""Check only pilots interrupted *after* scoring by the v4 reserved metadata key.

The raw scores and adapters were saved atomically before the metadata error.
Record separate reconstructed metadata. Never manufacture an initialization
hash, time, or an original completion marker.
"""

import argparse
import ast
import re

from transformers import AutoTokenizer
from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import ROOT, RUN
from . import paired, public


def settings(job):
    files = list((ROOT / "logs/v4").glob(f"*-{job}.log"))
    assert len(files) == 1
    log = files[0].read_text(errors="replace")
    hit = re.search(r"(?:init )?Namespace\(([^\n]*)\)", log)
    tree = ast.parse("dict(" + hit.group(1) + ")", mode="eval")
    cfg = argparse.Namespace(**{k.arg: ast.literal_eval(k.value) for k in tree.body.keywords})
    return log, cfg


def recover(job):
    log, cfg = settings(job)
    assert "ValueError: Privacy violation: forbidden raw key '$.stats.prompts' has string len=64" in log
    tok = AutoTokenizer.from_pretrained(model_path(cfg.reader), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if hasattr(cfg, "task"):
        out = RUN / "pair" / cfg.tag / f"{cfg.task}_{cfg.reader}_{cfg.arm}_{cfg.seed}"
        rows, hashes, bill = paired.prepare(cfg.task, tok, cfg)
        assert str(bill) in log
        a, b, c = paired.TRANSFER[cfg.task]
        p = paired.load_panel(cfg.task, models=[a, b, c])
        names = [f"{ver}_{s}_{z}" for ver in ("old", "new") for s in range(2) for z in range(2)]
        nmax = int(re.findall(r"^(?:old|new)_\d_\d \w+ (\d+)$", log, re.M)[-1])
        meta = dict(hashes=p.hashes, longest=nmax, triplet=[a, b, c])
        extra = dict(bill=bill, train=hashes, meta=meta)
        steps = len(rows) * cfg.epochs // 8
    else:
        out = RUN / "gs" / cfg.tag / f"{cfg.reader}_{cfg.arm}_{cfg.seed}"
        rows, tests, meta = public.data(tok, cfg.reader, cfg.arm, cfg.seed)
        assert str(meta) in log and not cfg.smoke
        names = list(tests)
        steps = len(rows) // 8
        extra = dict(meta=meta)
    assert not (out / "complete.json").exists()
    assert f"fit {steps} {steps} mean loss" in log
    scores = load_json(out / "scores.json")
    assert set(names) == set(scores)
    reported = re.findall(r"^infer (\d+) s [\d.]+ accuracy ([\d.]+)", log, re.M)
    assert len(reported) == len(names)
    for key, (n, acc) in zip(names, reported, strict=True):
        s = scores[key]
        assert (
            len(s) == int(n)
            and abs(float(acc) - 100 * sum(i["correct"] for i in s) / len(s)) <= 0.00501
        )
    stats = dict(
        steps=steps,
        lr=cfg.lr,
        seed=cfg.seed,
        batch=8,
        micro=2,
        rank=16,
        n=len(rows),
        order=hx([r.uid for r in rows]),
        prompt_digest=hx([hx(r.prompt) for r in rows]),
        targets=hx([r.credit for r in rows]),
        valid=hx([r.valid for r in rows]),
        tokens=sum(len(r.prompt) for r in rows),
        adapter=sha256_file(out / "adapter/adapter_model.safetensors"),
    )
    receipt = dict(
        args=vars(cfg),
        stats=stats,
        sha=sha256_file(out / "scores.json"),
        recovered_from=job,
        head_at_start=re.search(r"commit ([a-f0-9]{40})", log).group(1),
        **extra,
    )
    if (out / "recovered.json").exists():
        assert hx(load_json(out / "recovered.json")) == hx(receipt)
    else:
        save_json(out / "recovered.json", receipt)
    print(job, out.name, "verified against training log and all view counts")


if __name__ == "__main__":
    import sys

    for job in sys.argv[1:]:
        recover(job)
