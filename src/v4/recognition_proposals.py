"""One disjoint shard of a D0 MATH proposal draw. No labels or protected inputs."""

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from tiebench import hx, sha256_file
from . import NEW, RUN, ROOT
from . import recognition_infer as infer
from .math_generate import make_inputs, load_model

WORK = NEW / "recognition-2/worker/math"
HOME = RUN / "recognition-2/dev/math"
CAP = 512
BATCH = {"gr8": 32, "phi14": 20}


def put(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    buf = (json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n").encode()
    if file.exists():
        if file.read_bytes() != buf:
            raise ValueError(f"changed result for {file.name}")
        return
    with NamedTemporaryFile(dir=file.parent, delete=False) as stream:
        stream.write(buf)
        name = Path(stream.name)
    try:
        os.link(name, file)
    finally:
        name.unlink()


def tasks(panel, bank, proposer):
    if bank not in (1, 2) or proposer not in BATCH or panel not in ("train", "eval"):
        raise ValueError("development banks only")
    manifest = json.loads((WORK / "manifest.json").read_bytes())
    parts = ["train"] if panel == "train" else ["calibration", "evaluation"]
    result = []
    for part in parts:
        p = WORK / f"{part}.json"
        assert sha256_file(p) == manifest["panels"][part]["sha256"]
        for row in json.loads(p.read_bytes()):
            assert set(row) == {"id", "question", "subject"}
            for draw in range(1 if panel == "train" else 2):
                u = infer.seed(
                    "math", "dev", bank, row["id"], "proposal", proposer, draw
                )
                result.append(dict(**row, panel=part, draw=draw, seed=u))
    assert len({x["seed"] for x in result}) == len(result)
    return result


def shardfile(bank, proposer, panel, shard):
    return HOME / f"bank{bank}" / proposer / panel / f"{shard}.json"


def run(panel, bank, proposer, shard):
    import torch

    infer.setup()
    start = time.monotonic()
    result = shardfile(bank, proposer, panel, shard)
    if shard not in range(4):
        raise ValueError("invalid shard")
    rows = tasks(panel, bank, proposer)[shard::4]
    cfg = dict(
        panel=panel,
        bank=bank,
        model=proposer,
        shard=shard,
        cap=CAP,
        batch=BATCH[proposer],
        requested=hx(rows),
        source=sha256_file(Path(__file__)),
        inference=sha256_file(infer.__file__),
        checkpoint=sha256_file(ROOT / f"env/{proposer}.json"),
        prompt=sha256_file(ROOT / "src/v4/math_generate.py"),
        manifest=sha256_file(WORK / "manifest.json"),
    )
    if result.is_file():
        saved = json.loads(result.read_bytes())
        assert saved["cfg"] == cfg and len(saved["draws"]) == len(rows)
        return
    model, tok = load_model(proposer)
    prompts = [infer.render(tok, proposer, make_inputs(r)) for r in rows]
    blocks = []
    for i in range(0, len(rows), cfg["batch"]):
        part = rows[i : i + cfg["batch"]]
        texts = prompts[i : i + len(part)]
        sub = result.parent / f"parts-{shard}" / f"{i}.json"
        sig = hx([cfg, hx(texts), i])
        if not sub.exists():
            draws = infer.propose(model, tok, texts, [x["seed"] for x in part], CAP)
            out = [
                dict(id=x["id"], panel=x["panel"], draw=x["draw"], seed=x["seed"], **d)
                for x, d in zip(part, draws, strict=True)
            ]
            put(sub, dict(sig=sig, rows=out, job=os.environ["SLURM_JOB_ID"]))
        block = json.loads(sub.read_bytes())
        assert block["sig"] == sig and len(block["rows"]) == len(part)
        blocks.extend(block["rows"])
        print(
            "completed",
            len(blocks),
            "/",
            len(rows),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    assert len({(r["id"], r["draw"]) for r in blocks}) == len(rows)
    summary = dict(
        job=os.environ["SLURM_JOB_ID"],
        gpu=torch.cuda.get_device_name(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic() - start,
        draws=len(rows),
        tokens=sum(b["n"] for b in blocks),
        capped=sum(b["stop"] is None for b in blocks),
        digest=hx(blocks),
    )
    put(result, dict(cfg=cfg, draws=blocks, summary=summary))
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=["train", "eval"])
    p.add_argument("bank", type=int)
    p.add_argument("proposer", choices=list(BATCH))
    p.add_argument("shard", type=int)
    run(**vars(p.parse_args()))
