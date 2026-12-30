"""Crossed choices over historical APPS programs. No test cases or labels."""

import argparse
import os
import json
from pathlib import Path
from tiebench import sha256_file, hx
from . import NEW, RUN
from . import recognition_public_choice as c
from .recognition_score import TEACHERS

PARTS = 4
HOME = RUN / "recognition-2/dev/apps-reuse"
WORK = NEW / "recognition-2/worker/apps-reuse"


def panel():
    manifest = json.loads((WORK / "manifest.json").read_bytes())
    assert sha256_file(WORK / "panel.json") == manifest["panel"]
    rows = json.loads((WORK / "panel.json").read_bytes())
    assert len(rows) == manifest["selected"] and all(
        set(r) == {"id", "q", "solutions"} for r in rows
    )
    return rows


def tasks(shard):
    assert shard in range(PARTS)
    rows = []
    for r in panel()[shard::PARTS]:
        u = r["id"]
        x = r["solutions"]
        for i in range(4):
            j = i % 2
            m = c.inf.teacher(r["q"], x[j], x[1 - j], i >= 2)
            m[0]["content"] = m[0]["content"].replace(
                "give the correct final answer?", "pass all tests?", 1
            )
            rows.append(([u, i], m))
    return sorted(rows, key=lambda y: len(y[1][0]["content"]))


def config(key, shard, rows):
    return dict(
        source=sha256_file(Path(__file__)),
        inference=sha256_file(c.inf.__file__),
        estimator=sha256_file(c.__file__),
        model=sha256_file(c.s.ROOT / f"env/{key}.json"),
        items=hx(rows),
        panel=sha256_file(WORK / "manifest.json"),
        key=key,
        shard=shard,
        parts=PARTS,
        batch=c.BATCH[key],
    )


def run(key, shard):
    c.inf.setup()
    rows = tasks(shard)
    cfg = config(key, shard, rows)
    path = HOME / key / f"{shard}.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        assert old["cfg"] == cfg and hx(old["scores"]) == old["digest"]
        return
    model, tok = c.inf.load_model(key)
    texts = [c.inf.render(tok, key, m) for _, m in rows]
    assert all(m[0]["content"] in t for t, (_, m) in zip(texts, rows, strict=True))
    b = cfg["batch"]
    result = []
    for i in range(0, len(rows), b):
        data = c.evaluate(model, tok, texts[i : i + b])
        result.extend(
            [[u, j, *v] for ((u, j), _), v in zip(rows[i : i + b], data, strict=True)]
        )
        if (i // b) % 50 == 0:
            print("completed", len(result), "/", len(rows), flush=True)
    c.put(
        path,
        dict(
            cfg=cfg,
            scores=result,
            digest=hx(result),
            job=os.environ["SLURM_JOB_ID"],
            gpu=c.inf.torch.cuda.get_device_name(),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=TEACHERS)
    ap.add_argument("shard", type=int, choices=range(PARTS))
    run(**vars(ap.parse_args()))
