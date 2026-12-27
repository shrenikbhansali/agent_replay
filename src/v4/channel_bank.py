"""Shared token arrays and audits for both source-credit treatments."""

import argparse
import os
import time

import numpy as np

from tiebench import hx, load_json, save_json, sha256_file, model_path
from . import RUN
from . import channel_data as cd
from . import uf_bank as b
from . import uf_design as d
from . import uf_score as us

DATA = "a8c58a01d2443d48edae3f149b646749c243b16f73ba417e0efdfebf66343cf3"
HOME = RUN / "channels"


def config(reader):
    assert sha256_file(cd.LOCK) == DATA and load_json(cd.LOCK)["lock"] == cd.verify()
    return dict(sources=DATA, tokenizer=b.configuration(reader), packer=sha256_file(__file__))


def prepare(reader):
    from transformers import AutoTokenizer

    cfg = config(reader)
    start = time.monotonic()
    folder = HOME / reader / "data"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        load(reader)
        return
    tok = AutoTokenizer.from_pretrained(model_path(reader), use_fast=True, local_files_only=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert pad is not None
    chunks, q, clip, offset = [], [], [], [0]

    def encode(docs):
        for j in range(0, len(docs), 512):
            p, cuts = us.tokenize(tok, docs[j : j + 512], reader)
            b.add_batch(chunks, q, clip, offset, p, cuts)

    arrays = {}
    sizes = {}
    for task in cd.TASKS:
        meta = cd.read(task, "records")
        docs = cd.read(task, "docs")
        train = []
        ids = np.full((cd.N, 3), -1, np.int64)
        for j, (x, z) in enumerate(zip(meta, docs, strict=True)):
            assert x["document"] == hx([z["q"], *z["a"]]) and len(z["a"]) == (
                3 if x["kind"] == "low" else 2
            )
            for k, a in enumerate(z["a"]):
                ids[j, k] = len(q) + len(train)
                train.append(dict(q=z["q"], a=a))
        encode(train)
        sizes[task] = len(train)
        arrays[task] = ids
        print(task, sizes[task], time.monotonic() - start, flush=True)
        del docs, train, meta
    for t in d.TASKS:
        pos = len(q)
        docs = b.test_docs(t)
        encode(docs)
        sizes[t] = len(docs)
        if t in cd.e.FRAMES:
            idx = np.array([z["which"] for z in cd.e.load_frame(t, "pairs")], np.int64)
        else:
            idx = np.arange(len(docs), dtype=np.int64).reshape(-1, 2)
        arrays[t] = idx + pos
        print(t, sizes[t], time.monotonic() - start, flush=True)
    arrays.update(
        tokens=np.concatenate(chunks),
        q=np.array(q, np.int32),
        clip=np.array(clip, bool),
        offset=np.array(offset, np.int64),
    )
    reports = describe(arrays, sizes)
    cfg2 = dict(
        config=cfg,
        sizes=sizes,
        pad=int(pad),
        reports=reports,
        digest={k: b.sha_array(x) for k, x in arrays.items()},
        job=os.environ["SLURM_JOB_ID"],
        seconds=time.monotonic() - start,
    )
    np.savez(folder / "pack.npz", **arrays)
    print(save_json(folder / "complete.json", cfg2), flush=True)


def describe(arr, sizes):
    length = np.diff(arr["offset"])
    assert len(length) == len(arr["q"]) == len(arr["clip"]) == sum(sizes.values())
    assert arr["offset"][0] == 0 and arr["offset"][-1] == len(arr["tokens"])
    assert (
        (arr["q"] > 0).all()
        and (arr["q"] <= 512).all()
        and (length > arr["q"]).all()
        and (length <= 1024).all()
    )
    assert (arr["tokens"] >= 0).all()
    pos = 0
    result = {}
    for t in (*cd.TASKS, *d.TASKS):
        ids = arr[t]
        if t in cd.TASKS:
            assert np.array_equal(ids[ids >= 0], np.arange(pos, pos + sizes[t]))
            assert ids.shape == (cd.N, 3) and (ids[:, :2] >= 0).all()
            triples = ids[:, 2] != -1
            assert int(triples.sum()) == (2048 if t == "h4" else 0)
            result[t] = b.part(t, ids[:, :2], arr)
            if triples.any():
                for tag, cols in (("winner_new", [0, 2]), ("losers", [1, 2])):
                    result[tag] = b.part(tag, ids[triples][:, cols], arr)
        else:
            assert ids.min() >= pos and ids.max() < pos + sizes[t]
            result[t] = b.part(t, ids, arr)
        pos += sizes[t]
    return result


def load(reader, check=False):
    folder = HOME / reader / "data"
    file = folder / "complete.json"
    z = load_json(file)
    assert z["config"] == config(reader)
    data = dict(np.load(folder / "pack.npz", allow_pickle=False))
    assert z["digest"] == {k: b.sha_array(x) for k, x in data.items()}
    if check:
        assert os.environ["SLURM_JOB_ID"] != z["job"]
        assert describe(data, z["sizes"]) == z["reports"]
    assert len(data["q"]) == sum(z["sizes"].values())
    return data, z, sha256_file(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.MODELS)
    prepare(p.parse_args().reader)
