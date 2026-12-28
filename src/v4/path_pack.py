"""Cache only local, immutable numeric encodings. Recreate independently on CPU."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import gzip
import json
import os
from tiebench import hx, sha256_file, load_json, save_json, model_path
from . import path_values as p, equation_generate as gen, weight_design, crossover
from . import invoice_run, name_design, mode_engine, token_credit, math_generate


def sources(reader, part):
    assert part in ("train", "test") and reader in p.READERS
    assert sha256_file(p.PLAN) == p.LOCK
    models = p.PROPOSERS if part == "test" else p.PROPOSERS[:1]
    digest = {}
    for m in models:
        f = p.g.b.OUT / "census" / f"{m}_{part}.json"
        z = load_json(f)
        for name, path in z["checks"].items():
            assert path == sha256_file(f.parents[1] / "grade" / f"{name}_{part}.json")
            assert load_json(f.parents[1] / "grade" / f"{name}_{part}.json")[
                "source"
            ] == sha256_file(p.g.b.PRIVATE / f"{name}_{part}" / "complete.json")
        digest[m] = sha256_file(f)
    tok = model_path(reader)
    return dict(
        reader=reader,
        part=part,
        studies=digest,
        plan=p.LOCK,
        enrollment=sha256_file(gen.TAB),
        model={
            k: sha256_file(tok / k)
            for k in (
                "tokenizer.json",
                "tokenizer_config.json",
                "config.json",
                "chat_template.jinja",
            )
            if (tok / k).is_file()
        },
        implementation=sha256_file(__file__),
        code={
            Path(m.__file__).stem: sha256_file(m.__file__)
            for m in (
                p,
                p.g,
                p.g.expr,
                p.g.b,
                gen,
                weight_design,
                crossover,
                invoice_run,
                name_design,
                mode_engine,
                token_credit,
                math_generate,
            )
        },
    )


def paths(reader, part):
    k = reader + "_" + part
    return p.HIDDEN / "pack" / (k + ".gz"), p.OUT / "pack" / (k + ".json")


def decode(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + str(os.getpid()) + ".gz")
    with gzip.open(tmp, "wt", compresslevel=2) as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    assert not path.exists()
    tmp.replace(path)


def pack(reader, part, check=False):
    local, public = paths(reader, part)
    pin = sources(reader, part)
    if part == "train":
        toks = p.tokenizers(p.READERS)
        grid, counts = p.census(toks)
        rows, changes = p.encode_grid(reader, toks[reader], grid)
        metadata = dict(
            counts=counts,
            active=hx([i for i, _, _, _, change in grid if change]),
            changes=changes,
            strata=hx([(i, task) for i, task, _, _, _ in grid]),
            seeds={str(s): p.build(rows, s, "sym")[1] for s in p.SEEDS},
        )
        assert metadata["seeds"][str(p.SEEDS[0])]["longest"] < 2048
    else:
        tok = p.tokenizers([reader])[reader]
        rows = list(p.heldout_ids(reader, tok))
        desc = Counter(
            k.split(":")[-1] if not k.startswith("solo:") else "solo"
            for k, x, t in rows
        )
        assert desc["solo"] == 8029 and desc["choose0"] == desc["choose1"] == 16058
        assert desc["only0"] == desc["only1"] == desc["exec0"] == desc["exec1"]
        assert sum(bool(t) for k, x, t in rows) == 4 * desc["only0"]
        metadata = dict(
            n=len(rows),
            categories=dict(desc),
            prompts=sum(len(x) for k, x, t in rows),
            longest=max(len(x) for k, x, t in rows),
            paths=sum(len(t) for k, x, t in rows),
            too_long=sum(not a for k, x, t in rows for a in t),
        )
    if not check and not local.exists():
        write(local, rows)
    assert all(x == y for x, y in zip(decode(local), rows, strict=True))
    proof = dict(pin=pin, local=sha256_file(local), summary=metadata)
    if not check and not public.exists():
        save_json(public, proof)
    assert load_json(public) == proof
    print("checked", reader, part, str(metadata)[:420], flush=True)


def read(reader, part):
    local, public = paths(reader, part)
    proof = load_json(public)
    assert proof["pin"] == sources(reader, part) and proof["local"] == sha256_file(
        local
    )
    if part == "train":
        other = load_json(paths(p.READERS[1 - p.READERS.index(reader)], part)[1])
        for k in ("active", "strata", "counts"):
            assert proof["summary"][k] == other["summary"][k]
    return list(decode(local)), proof["summary"]


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=p.READERS)
    a.add_argument("part", choices=["train", "test"])
    a.add_argument("--check", action="store_true")
    pack(**vars(a.parse_args()))
