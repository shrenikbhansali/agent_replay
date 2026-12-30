"""Independent nested length study on a fixed slice of development training questions."""

import argparse
import json
import os
from pathlib import Path
from tiebench import hx, sha256_file
from . import recognition_proposals as p
from . import recognition_infer as inf

HOME = p.HOME / "length"
CUTS = (512, 1024, 1536)


def tasks(key, shard):
    if key not in p.BATCH or shard not in range(4):
        raise ValueError("length shard")
    cases = p.tasks("train", 1, key)[:256][shard::4]
    return [
        dict(
            row,
            draw=j,
            seed=inf.seed("math", "length", 1, row["id"], "proposal", key, j),
        )
        for row in cases
        for j in range(2)
    ]


def config(key, shard, rows):
    return dict(
        key=key,
        shard=shard,
        cuts=list(CUTS),
        batch=p.BATCH[key],
        rows=hx(rows),
        source=sha256_file(Path(__file__)),
        inference=sha256_file(inf.__file__),
        proposals=sha256_file(p.__file__),
        checkpoint=sha256_file(p.ROOT / f"env/{key}.json"),
        prompt=sha256_file(p.ROOT / "src/v4/math_generate.py"),
        manifest=sha256_file(p.WORK / "manifest.json"),
    )


def encode(tok, tokens, stops):
    end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
    assert end < len(tokens) or len(tokens) == max(CUTS)
    return dict(
        n=end,
        digest=hx(tokens[:end]),
        prefixes=[
            tok.decode(
                tokens[: min(end, cap)],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for cap in CUTS
        ],
    )


@inf.torch.inference_mode()
def sample(model, tok, texts, seeds):
    cap = max(CUTS)
    inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        model.device
    )
    width = inputs["input_ids"].shape[1]
    assert width + cap <= 8192 and len(texts) == len(set(seeds))
    stops = model.generation_config.eos_token_id
    stop_ids = set(stops if isinstance(stops, list) else [stops]) | {tok.eos_token_id}
    stop_ids.discard(None)
    ids = model.generate(
        **inputs,
        max_new_tokens=cap,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        logits_processor=inf.LogitsProcessorList(
            [inf.Nucleus(seeds, width, cap, model.device)]
        ),
        repetition_penalty=1.0,
        eos_token_id=sorted(stop_ids),
        pad_token_id=tok.pad_token_id,
    )[:, width:].tolist()
    return [encode(tok, row, stop_ids) for row in ids]


def run(key, shard):
    inf.setup()
    rows = tasks(key, shard)
    cfg = config(key, shard, rows)
    path = HOME / key / f"{shard}.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        assert old["cfg"] == cfg and hx(old["rows"]) == old["digest"]
        return
    model, tok = p.load_model(key)
    out = []
    for i in range(0, len(rows), cfg["batch"]):
        batch = rows[i : i + cfg["batch"]]
        prompts = [inf.render(tok, key, p.make_inputs(r)) for r in batch]
        sig = hx([cfg, prompts, i])
        part = path.parent / f"parts-{shard}" / f"{i}.json"
        if not part.exists():
            draws = sample(model, tok, prompts, [r["seed"] for r in batch])
            p.put(part, dict(sig=sig, draws=draws, job=os.environ["SLURM_JOB_ID"]))
        block = json.loads(part.read_bytes())
        assert block["sig"] == sig
        for r, d in zip(batch, block["draws"], strict=True):
            out.append(dict(id=r["id"], draw=r["draw"], seed=r["seed"], **d))
        print("completed", len(out), "/", len(rows), flush=True)
    p.put(
        path,
        dict(
            cfg=cfg,
            rows=out,
            digest=hx(out),
            gpu=inf.torch.cuda.get_device_name(),
            job=os.environ["SLURM_JOB_ID"],
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("shard", type=int)
    run(**vars(ap.parse_args()))
