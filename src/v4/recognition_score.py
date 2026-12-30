"""D0 scoring with no access to gold answers. Read only verified proposal banks."""

import argparse
from collections import defaultdict
import json
import os
import time
from pathlib import Path
from tiebench import hx, sha256_file

from . import recognition_infer as inf
from . import recognition_proposals as p

BATCH = {"ms24": 6, "o332": 4, "q314": 8, "qwen3": 10, "o37": 10}
TEACHERS = ("ms24", "o332", "q314")
READERS = ("qwen3", "o37")


def verified(bank, panel, key):
    expected = p.tasks(panel, bank, key)
    result = {}
    for shard in range(4):
        path = p.shardfile(bank, key, panel, shard)
        saved = json.loads(path.read_bytes())
        cfg = saved["cfg"]
        subset = expected[shard::4]
        assert (cfg["panel"], cfg["bank"], cfg["model"], cfg["shard"]) == (
            panel,
            bank,
            key,
            shard,
        )
        assert cfg["inference"] == sha256_file(inf.__file__) and cfg[
            "source"
        ] == sha256_file(p.__file__)
        assert (
            cfg["requested"] == hx(subset)
            and hx(saved["draws"]) == saved["summary"]["digest"]
        )
        for row, req in zip(saved["draws"], subset, strict=True):
            assert all(row[k] == req[k] for k in ("id", "draw", "seed", "panel"))
            assert 0 <= row["n"] <= p.CAP and (row["n"] == p.CAP) == (
                row["stop"] is None
            )
            result[row["id"], row["draw"]] = row
    assert len(result) == len(expected)
    return result


def questions(panel):
    return [r for r in p.tasks(panel, 1, "gr8") if r["draw"] == 0]


def coin(bank, uid, stream):
    return inf.seed("math", "dev", bank, uid, stream) % 2


def teacher_items(bank):
    props = [verified(bank, "train", k) for k in p.BATCH]
    qs = questions("train")
    cross = {
        r["id"]
        for r in sorted(
            qs, key=lambda r: inf.seed("math", "dev", bank, r["id"], "audit")
        )[:256]
    }
    for r in qs:
        u = r["id"]
        x = [s[u, 0]["text"] for s in props]
        first = coin(bank, u, "acquisition")
        for mode in range(4 if u in cross else 2):
            left = first ^ (mode % 2)
            yield (u, mode), inf.teacher(r["question"], x[left], x[1 - left], mode >= 2)


def base_items(bank):
    qs = questions("eval")
    for gen in p.BATCH:
        props = verified(bank, "eval", gen)
        for r in qs:
            for n in (0, 1):
                x = props[r["id"], n]["text"]
                for mode in range(4):
                    yield (
                        (r["id"], gen, n, mode),
                        inf.recognize(r["question"], x, mode % 2, mode >= 2),
                    )


def scorefile(bank, key, ix, parts):
    return p.HOME / f"bank{bank}" / "scores" / f"{key}-{ix}-of-{parts}.json"


def run(bank, key, ix):
    import torch

    inf.setup()
    t = time.monotonic()
    kind = "teacher" if key in TEACHERS else "base"
    parts = 2 if kind == "teacher" else 4
    assert 0 <= ix < parts and bank in (1, 2)
    result = scorefile(bank, key, ix, parts)
    rows = list(teacher_items(bank) if kind == "teacher" else base_items(bank))
    assert len(rows) == (2560 if kind == "teacher" else 10240)
    # Keep paired views together on the same GPU. Split by question, never by label.
    owner = {
        r["id"]: j % parts
        for j, r in enumerate(questions("train" if kind == "teacher" else "eval"))
    }
    subset = [row for row in rows if owner[row[0][0]] == ix]
    # Sort within shard for padding. Model inputs are unchanged across treatment arms.
    subset.sort(key=lambda x: len(x[1][0]["content"]))
    cfg = dict(
        code=sha256_file(Path(__file__)),
        inference=sha256_file(inf.__file__),
        items=hx(subset),
        bank=bank,
        model=key,
        ix=ix,
        parts=parts,
        batch=BATCH[key],
    )
    if result.exists():
        s = json.loads(result.read_bytes())
        assert s["cfg"] == cfg and s["digest"] == hx(s["scores"])
        return
    model, tok = inf.load_model(key)
    prompts = [inf.render(tok, key, m) for _, m in subset]
    pairs = []
    for i in range(0, len(subset), BATCH[key]):
        strings = prompts[i : i + BATCH[key]]
        scores = inf.score(model, tok, strings)
        for (ident, _), ll in zip(subset[i : i + BATCH[key]], scores, strict=True):
            pairs.append([ident, ll.tolist()])
        if i % (BATCH[key] * 40) == 0:
            print("scored", len(pairs), "of", len(subset), flush=True)
    summary = dict(
        job=os.environ["SLURM_JOB_ID"],
        gpu=torch.cuda.get_device_name(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic() - t,
        n=len(pairs),
    )
    p.put(result, dict(cfg=cfg, summary=summary, digest=hx(pairs), scores=pairs))
    print(summary, flush=True)


def read(bank, key):
    parts = 2 if key in TEACHERS else 4
    out = defaultdict(dict)
    for ix in range(parts):
        s = json.loads(scorefile(bank, key, ix, parts).read_bytes())
        cfg = s["cfg"]
        assert (cfg["bank"], cfg["model"], cfg["ix"], cfg["parts"]) == (
            bank,
            key,
            ix,
            parts,
        )
        assert cfg["code"] == sha256_file(Path(__file__)) and cfg[
            "inference"
        ] == sha256_file(inf.__file__)
        assert s["digest"] == hx(s["scores"])
        for ident, ll in s["scores"]:
            key0 = tuple(ident[:-1])
            assert ident[-1] not in out[key0]
            out[key0][ident[-1]] = ll[0] - ll[1]
    assert sum(map(len, out.values())) == (2560 if parts == 2 else 10240)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=int, choices=[1, 2])
    parser.add_argument("key", choices=BATCH)
    parser.add_argument("ix", type=int)
    run(**vars(parser.parse_args()))
