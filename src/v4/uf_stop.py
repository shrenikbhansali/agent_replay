"""Post hoc audit of whether clipping changes supervision at the end of an answer."""

import numpy as np
import hashlib
import random
from tiebench import hx, sha256_file, save_json, model_path, load_json

from . import REPORT
from . import uf_training as t
from . import uf_lexical as lx
from . import hidden_preference as h
from . import generation_sensitivity as sens


def classify(tokens, eos):
    left = np.array([int(y[-1] == eos) for y in tokens], int).reshape(-1, 2)
    return 2 * left[:, 0] + left[:, 1]


def counts(which, observed, complete):
    z = {}
    for k, key in enumerate(("neither", "other_only", "released_only", "both")):
        mask = which == k
        if mask.any():
            z[key] = dict(
                observed=sens.length_profile(observed[mask]),
                uncapped=sens.length_profile(complete[mask]),
            )
    n0 = int((which // 2).sum())
    n1 = int((which % 2).sum())
    return dict(
        cells=z,
        n=len(which),
        end_released=n0,
        end_other=n1,
        delta=n0 - n1,
        different=int(np.isin(which, [1, 2]).sum()),
        observed=sens.length_profile(observed),
        uncapped=sens.length_profile(complete),
    )


def run():
    import orjson
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path("zs"), use_fast=True, local_files_only=True)
    eos = tok.eos_token_id
    summary, _, identity = h.archive()
    assert lx.sha256_file(t.TRAIN) == summary["data_manifest"]["train_parquet_sha256"]
    docs, raw = lx.training()
    assert raw == load_json(lx.LOCK)["train"]
    # Cross-check uncapped and archived tokenization, batch boundaries and BOS-free EOS.
    pairs = []
    inputs = []
    with (h.DATA / "train_tokenized.jsonl").open("rb") as f:
        for i, line in enumerate(f):
            z = orjson.loads(line)
            if z["is_tie"]:
                pairs.append((i, z["idx"], z["pair_key"], 1024 - len(z["p_ids"])))
    for i, pid, q, a, b, _, _, tie in t.rows():
        if tie:
            _, pos, key, _ = pairs[len(inputs) // 2]
            assert i == pos and key == t.ordered_key(pid, a, b, True)
            inputs.extend((a + tok.eos_token, b + tok.eos_token))
    assert len(inputs) == len(docs) == len(pairs) * 2
    exact = []
    for i in range(0, len(inputs), 512):
        tokens = tok(inputs[i : i + 512], add_special_tokens=False, padding=False, truncation=False)[
            "input_ids"
        ]
        for j, r in enumerate(tokens, i):
            assert r[-1] == eos and r[: pairs[j // 2][-1]] == docs[j]
            exact.append(len(r))
    full = np.array(exact).reshape(-1, 2)
    kept = np.array(list(map(len, docs))).reshape(-1, 2)
    cell = classify(docs, eos)
    all_rows = counts(cell, kept, full)
    # If an embedded end token survived exactly at the cap, treating the last
    # marker as an appended end would confound the assignment.
    assert np.array_equal(cell, 2 * (full[:, 0] == kept[:, 0]) + (full[:, 1] == kept[:, 1]))
    early = {}
    lookup = {ri: i for i, (ri, *_) in enumerate(pairs)}
    for seed in h.SEEDS:
        order = list(range(summary["data_manifest"]["n_train_total_kept"]))
        random.Random(seed).shuffle(order)
        ix = np.array([lookup[j] for j in order[:61024] if j in lookup])
        signature = hashlib.sha256("".join(pairs[j][2] + "\n" for j in ix).encode()).hexdigest()
        assert signature == identity[str(seed)]["consumed_tie_unordered_digest"]
        early[str(seed)] = counts(cell[ix], kept[ix], full[ix])
    meta = dict(
        trained=early,
        all=all_rows,
        raw=raw,
        history=h.E15,
        sha=sha256_file(__file__),
        identity=hx([cell.tolist(), full.tolist(), kept.tolist()]),
        eos=int(eos),
        embedded=sum(eos in x[:-1] for x in docs),
    )
    print("verified", all_rows["n"], all_rows["uncapped"], all_rows["observed"], meta["embedded"])
    for key, m in early.items():
        print(key, m["different"], m["delta"], flush=True)
    save_json(REPORT / "hidden/end_marker.json", meta, overwrite=True)


if __name__ == "__main__":
    run()
