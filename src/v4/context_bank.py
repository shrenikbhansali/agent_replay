"""Select the shared, complete 2,048-token support before comparing policies."""

import os
import numpy as np

from tiebench import save_json, load_json, model_path, sha256_file
from . import ROOT
from . import orientation_bank as trial
from .uf_bank import sha_array

PLAN = "fc96fbbfc31c78e21b9388a2739f5f9a7a8de1fa57c9c155b21f03be45c4e0bb"
PACK = "enrollment.json"
OUT = trial.PUBLIC / "complete"
HOME = trial.HOME / "complete"
TASKS = (*trial.TRAIN, "dominated", *trial.SLICES)
LIMIT = 2048


def full(reader, docs, original):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), use_fast=True, local_files_only=True)
    opt = {"enable_thinking": False} if reader == "qwen3" else {}
    encode = lambda x: tok(x, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
    kept = []
    lengths = []
    prefix = []
    check = []
    lens = np.diff(original["offset"])
    for j in range(0, len(docs), 384):
        block = docs[j : j + 384]
        q = encode(
            [
                tok.apply_chat_template(
                    [dict(role="user", content=x)], add_generation_prompt=True, tokenize=False, **opt
                )
                for x, y in block
            ]
        )
        a = encode([y + (tok.eos_token or "") for x, y in block])
        for u, v in zip(q, a, strict=True):
            i = len(kept)
            size = len(u) + len(v)
            assert u and v
            p = min(len(u), 512)
            short = u[:p] + v[: 1024 - p]
            assert p == original["q"][i] and lens[i] == len(short)
            assert (len(short) != size) == bool(original["clip"][i])
            check.extend(short)
            kept.append(np.asarray(u + v, np.int32) if size <= LIMIT else None)
            lengths.append(size)
            prefix.append(len(u))
    np.testing.assert_array_equal(np.asarray(check, np.int32), original["tokens"])
    print(reader, "encoded", len(kept), "in-range", sum(x is not None for x in kept), flush=True)
    return kept, np.array(lengths), np.array(prefix, np.int32)


def masks(sets, panels):
    which = {}
    summary = {}
    for k in TASKS:
        pairs = panels[k]
        votes = []
        rec = {}
        for r, (docs, size, prompt) in sets.items():
            eligible = (size[pairs] <= LIMIT).all(1)
            idx = np.flatnonzero(eligible)
            eq = [i for i in idx if np.array_equal(*[docs[t] for t in pairs[i]])]
            eligible[eq] = False
            gap = (size - prompt)[pairs]
            sign = gap[:, 0] - gap[:, 1]
            votes.append(eligible)
            rec[r] = dict(
                too_long=int((size[pairs] > LIMIT).any(1).sum()),
                equal=len(eq),
                longer=int((sign > 0).sum()),
                shorter=int((sign < 0).sum()),
                same=int((sign == 0).sum()),
            )
        mask = np.logical_and.reduce(votes)
        assert len(mask) == len(pairs)
        which[k] = np.flatnonzero(mask)
        summary[k] = dict(all=len(mask), selected=int(mask.sum()), conditions=rec)
        for r, (_, size, prompt) in sets.items():
            gap = (size - prompt)[pairs[mask]]
            sign = gap[:, 0] - gap[:, 1]
            rec[r].update(
                complete_longer=int((sign > 0).sum()),
                complete_shorter=int((sign < 0).sum()),
                complete_same=int((sign == 0).sum()),
            )
    return which, summary


def compact(selected, panels):
    original = {}
    out = {}
    for k in TASKS:
        ids = selected[k]
        values = panels[k][ids]
        out[k] = np.array(
            [[original.setdefault(int(i), len(original)) for i in pair] for pair in values], np.int64
        ).reshape(-1, 2)
        out["row_" + k] = ids
    order = np.array(list(original), np.int64)
    out.update(
        visit=np.vstack([out[k] for k in trial.TRAIN]),
        original=order,
        group=panels["group"][order],
        reward_classes=panels["reward_classes"][selected["reward"]],
    )
    return out


def verify(x):
    assert len(x["visit"]) == len(x["inverted"]) + len(x["ties"])
    assert np.array_equal(x["visit"].ravel(), np.arange(x["visit"].size))
    assert np.array_equal(x["visit"], np.vstack([x[k] for k in trial.TRAIN]))
    assert len(x["group"]) == len(x["q"]) == len(set(x["original"].tolist()))
    assert len(x["offset"]) == len(x["q"]) + 1
    assert x["offset"][0] == 0 and x["offset"][-1] == len(x["tokens"])
    size = np.diff(x["offset"])
    assert np.all((x["q"] > 0) & (x["q"] < size) & (size <= LIMIT))
    assert not x["clip"].any()
    for tag in TASKS:
        i, j = x[tag].T
        assert np.array_equal(x["q"][i], x["q"][j])
        assert np.array_equal(x["group"][i], x["group"][j])
        assert len(i) == len(x["row_" + tag])
        assert np.all(i != j) and np.all(np.diff(x["row_" + tag]) > 0)
        if tag in trial.SLICES:
            assert np.all(x[tag] >= x["visit"].size)


def spec():
    assert sha256_file(ROOT / "prereg/v4_complete_context.md") == PLAN
    return dict(
        protocol=PLAN,
        progenitor=sha256_file(trial.PUBLIC / PACK),
        input_protocol=trial.PROTO,
        method=sha256_file(__file__),
    )


def read(reader):
    public = OUT / PACK
    record = load_json(public)
    assert record["spec"] == spec()
    file = HOME / (reader + ".npz")
    item = record["readers"][reader]
    assert sha256_file(file) == item["digest"]
    with np.load(file, allow_pickle=False) as f:
        x = dict(f)
    assert item["arrays"] == {k: sha_array(v) for k, v in x.items()}
    verify(x)
    return x, item, sha256_file(public)


def prepare():
    cfg = spec()
    if (OUT / PACK).exists():
        for reader in trial.MODELS:
            read(reader)
        return
    sets = {}
    home = {}
    docs, panels, report = trial.enroll()
    assert report == load_json(trial.PUBLIC / PACK)["counts"]
    for r in trial.MODELS:
        a, meta, receipt = trial.read(r)
        assert receipt == load_json(trial.PUBLIC / PACK)["reports"][r]["receipt"]
        for k in panels:
            np.testing.assert_array_equal(panels[k], a[k])
        sets[r] = full(r, docs, a)
        home[r] = dict(pad=meta["pad"], parent=receipt)
        del a
    selected, summary = masks(sets, panels)
    shared = compact(selected, panels)
    HOME.mkdir(exist_ok=True, parents=True)
    for r, (items, l, p) in sets.items():
        order = shared["original"]
        seq = np.concatenate([items[i] for i in order])
        a = dict(
            shared,
            q=p[order],
            offset=np.r_[0, l[order].cumsum()],
            tokens=seq,
            clip=np.zeros(len(order), bool),
        )
        verify(a)
        file = HOME / (r + ".npz")
        np.savez(file, **a)
        home[r].update(
            digest=sha256_file(file),
            totals=int(len(seq)),
            arrays={k: sha_array(v) for k, v in a.items()},
        )
    print("retention", {k: v["selected"] for k, v in summary.items()}, flush=True)
    record = dict(spec=cfg, readers=home, panels=summary, job=os.environ["SLURM_JOB_ID"])
    print(save_json(OUT / PACK, record), flush=True)
    for r in trial.MODELS:
        read(r)


if __name__ == "__main__":
    prepare()
