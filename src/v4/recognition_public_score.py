"""Controlled question substitutions on a disjoint public development sample. No labels."""

import argparse
import json
import os
from pathlib import Path
from tiebench import sha256_file, hx
from . import NEW, RUN, ROOT
from . import recognition_infer as inf
from .recognition_proposals import put

WORK = NEW / "recognition-2/worker/public"
HOME = RUN / "recognition-2/dev/public"
PARTS = 4
KEYS = ("qwen3", "o37")
BATCH = 10


def panel():
    manifest = json.loads((WORK / "manifest.json").read_bytes())
    assert manifest["panel"] == sha256_file(WORK / "panel.json")
    data = json.loads((WORK / "panel.json").read_bytes())
    assert len(data) == manifest["selected"] and all(
        set(r) == {"id", "q", "solutions", "values"} for r in data
    )
    return data


def match(rows):
    ordered = sorted(rows, key=lambda r: (len(r["q"]), r["id"]))
    pairs = []
    for i in range(0, len(rows) - 1, 2):
        peers = ordered[i:] if len(rows) - i == 3 else ordered[i : i + 2]
        pairs.append([r["id"] for r in peers])
    assert sum(map(len, pairs)) == len(rows)
    return pairs


def tasks(shard):
    assert shard in range(PARTS)
    data = panel()
    byid = {r["id"]: r["q"] for r in data}
    peer = {u: vs[(i + 1) % len(vs)] for vs in match(data) for i, u in enumerate(vs)}
    assert all(byid[u] != byid[v] for u, v in peer.items())
    cases = []
    for row in data[shard::PARTS]:
        u = row["id"]
        q = row["q"]
        full = row["solutions"]
        boxed = [r"\boxed{" + v + "}" for v in row["values"]]
        for i, (problem, answers) in enumerate(
            [(q, full), (byid[peer[u]], full), (q, boxed), (byid[peer[u]], boxed)]
        ):
            for a, text in enumerate(answers):
                for rev in (0, 1):
                    cases.append(
                        ([u, 4 * i + 2 * a + rev], inf.recognize(problem, text, rev))
                    )
        for rev in (0, 1):
            cases.append(([u, 16 + rev], inf.teacher(q, full[rev], full[1 - rev])))
    return sorted(cases, key=lambda r: len(r[1][0]["content"]))


def config(key, shard, cases):
    assert key in KEYS
    return dict(
        key=key,
        shard=shard,
        parts=PARTS,
        batch=BATCH,
        cases=hx(cases),
        source=sha256_file(Path(__file__)),
        inference=sha256_file(inf.__file__),
        model=sha256_file(ROOT / f"env/{key}.json"),
        manifest=sha256_file(WORK / "manifest.json"),
    )


def run(key, shard):
    inf.setup()
    cases = tasks(shard)
    cfg = config(key, shard, cases)
    path = HOME / key / f"{shard}.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        assert old["cfg"] == cfg and old["digest"] == hx(old["scores"])
        return
    model, tok = inf.load_model(key)
    texts = [inf.render(tok, key, m) for _, m in cases]
    assert all(m[0]["content"] in t for t, (_, m) in zip(texts, cases, strict=True))
    scores = []
    for i in range(0, len(texts), BATCH):
        block = texts[i : i + BATCH]
        ll = inf.score(model, tok, block)
        scores.extend(
            [
                [u, j, float(v[0] - v[1])]
                for ((u, j), _), v in zip(cases[i : i + BATCH], ll, strict=True)
            ]
        )
        if i % 250 == 0:
            print("completed", len(scores), "/", len(texts), flush=True)
    put(
        path,
        dict(
            cfg=cfg,
            scores=scores,
            digest=hx(scores),
            gpu=inf.torch.cuda.get_device_name(),
            job=os.environ["SLURM_JOB_ID"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=KEYS)
    parser.add_argument("shard", type=int)
    run(**vars(parser.parse_args()))
