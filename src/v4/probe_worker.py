"""Ordinary-numbered rescoring on fresh historical GenSelect groups. No labels."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tiebench import hx, sha256_file
from . import ROOT, NEW, RUN
from . import recognition_public_choice as old
from .recognition_proposals import put

WORK = NEW / "pairing-probe/worker"
HOME = RUN / "pairing-probe"
PARTS = 4
KEYS = ("q314", "o37", "o332", "qwen3")


def panel():
    m = json.loads((WORK / "manifest.json").read_bytes())
    assert m["panel"] == sha256_file(WORK / "panel.json")
    assert m["plan"] == sha256_file(ROOT / "prereg/v4_pairing_probe.md")
    rows = json.loads((WORK / "panel.json").read_bytes())
    assert len(rows) == len({r["id"] for r in rows}) == 1024
    assert all(
        set(r) == {"id", "q", "solutions"} and len(r["solutions"]) == 2 for r in rows
    )
    return rows


def tasks(shard):
    assert shard in range(PARTS)
    out = []
    for r in panel()[shard::PARTS]:
        x = r["solutions"]
        for j in (0, 1):
            out.append(([r["id"], j], old.inf.teacher(r["q"], x[j], x[1 - j])))
    return sorted(out, key=lambda t: len(t[1][0]["content"]))


def config(key, shard, rows):
    assert key in KEYS
    return dict(
        source=sha256_file(Path(__file__)),
        scoring=sha256_file(old.__file__),
        inference=sha256_file(old.inf.__file__),
        model=sha256_file(ROOT / f"env/{key}.json"),
        items=hx(rows),
        manifest=sha256_file(WORK / "manifest.json"),
        key=key,
        shard=shard,
        parts=PARTS,
        batch=old.BATCH[key],
    )


def run(key, shard):
    old.inf.setup()
    rows = tasks(shard)
    cfg = config(key, shard, rows)
    path = HOME / key / f"{shard}.json"
    if path.exists():
        prev = json.loads(path.read_bytes())
        assert prev["cfg"] == cfg and prev["digest"] == hx(prev["scores"])
        return
    model, tok = old.inf.load_model(key)
    prompts = [old.inf.render(tok, key, m) for _, m in rows]
    assert all(m[0]["content"] in t for t, (_, m) in zip(prompts, rows, strict=True))
    batch = cfg["batch"]
    scores = []
    for i in range(0, len(rows), batch):
        texts = prompts[i : i + batch]
        v = old.evaluate(model, tok, texts)
        if i == 0:
            ll = old.inf.score(model, tok, texts)
            assert (
                max(abs(a[0] - (b[0] - b[1])) for a, b in zip(v, ll, strict=True))
                < 0.001
            )
        scores.extend(
            [
                [u, j, a[0]]
                for ((u, j), _), a in zip(rows[i : i + batch], v, strict=True)
            ]
        )
        if i // batch % 50 == 0:
            print("completed", len(scores), "/", len(rows))
    assert len(scores) == 512
    put(
        path,
        dict(
            cfg=cfg,
            scores=scores,
            digest=hx(scores),
            job=os.environ["SLURM_JOB_ID"],
            gpu=old.torch.cuda.get_device_name(),
        ),
    )
    print("complete", len(scores))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("key", choices=KEYS)
    parser.add_argument("shard", type=int, choices=range(PARTS))
    run(**vars(parser.parse_args()))
