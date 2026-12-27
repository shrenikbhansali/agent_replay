"""Independent check of the main model-file matching and HelpSteer sign.

Recompute the focal split's token counts directly from strings and verify the other six
input histograms against the fixed hashes. No calls to exposure.py or readout.py.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import json

import numpy as np
import sentencepiece as sp

from fetch import get
import heads


def recount(cache, k):
    tok = sp.SentencePieceProcessor(
        model_file=str(heads.small(cache, "base", "tokenizer.model", False))
    )
    tally = (Counter(), Counter())
    with get(cache, heads.models()[k]["pairs"]).open() as f:
        for line in f:
            row = json.loads(line)
            c, r = [row[n] for n in ("chosen", "rejected")]
            if c[:-1] != r[:-1] or not all(x and x[-1]["role"] == "assistant" for x in (c, r)):
                continue
            a, b = (tok.EncodeAsIds(x[-1]["content"]) for x in (c, r))
            fork = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            tally[0].update(a[fork:])
            tally[1].update(b[fork:])
    return np.array([[t[i] for i in range(32000)] for t in tally], dtype=np.int64)


def frequencies(f):
    low = defaultdict(list)
    raw = np.zeros(32000, dtype=np.float64)
    for i, (a, b) in enumerate(f.T.tolist()):
        if i >= 3 and 2 <= a + b <= 128:
            low[(a + b).bit_length()].append(i)
            raw[i] = (a - b) / (a + b)
    for block in low.values():
        raw[block] -= np.mean(raw[block])
    return raw / np.linalg.norm(raw), low


def bf16(f):
    word = np.memmap(f, dtype="<u2", mode="r")
    if word.size != 32000 * 5120:
        raise ValueError("Size mismatch")
    return word.reshape((32000, 5120))


def expand(block):
    b = np.zeros((*block.shape, 2), "<u2")
    b[:, :, 1] = block
    return b.view("<f4").squeeze(-1)


def solve(cache, ref, full):
    tags = sorted(set(heads.models()) - {"base"})
    assert len(tags) == 7 and tuple(ref["models"]) == tuple(tags)
    p = {}
    for t in ("base", *tags):
        f = cache / "heads" / (t + ".bf16")
        assert heads.digest(f) == ref["heads"][t]["sha256"]
        p[t] = bf16(f)
    keys = {}
    for t in tags:
        with np.load(cache / "counts" / (t + ".npz"), allow_pickle=False) as z:
            h = z["all"]
        assert sha256(h.tobytes()).hexdigest() == ref["exposure"][t]["arrays"]["all"]
        if t == "help" or full:
            assert np.array_equal(recount(cache, t), h[0])
        keys[t] = frequencies(h[0])
    q = np.stack([v[0] for v in keys.values()], axis=1).astype(np.float32)
    lengths = []
    cross = []
    changed = []
    for name in tags:
        proj = np.zeros((5120, 7), dtype=float)
        energy = 0.0
        entries = 0
        for j in range(0, 32000, 1024):
            s = slice(j, j + 1024)
            a = expand(p[name][s])
            a -= expand(p["base"][s])
            entries += np.count_nonzero(a)
            energy += np.sum(np.square(a), dtype=np.float64)
            proj += a.T @ np.ascontiguousarray(q[s])
        assert entries == ref["weights"][name]["nonzero"]
        lengths.append(np.sqrt(energy))
        cross.append(proj)
        changed.append(entries)
        print("checked", name, flush=True)
    unsigned = np.linalg.norm(np.array(cross), axis=1) / np.array(lengths)[:, None]
    check = ref["panels"]["change_tail"]
    np.testing.assert_allclose(unsigned, check["unsigned"], rtol=3e-5, atol=1e-8)
    assignment = {}
    for method, data in (("sum", unsigned), ("log", np.log(unsigned))):
        opts = [(sum(data[i, j] for i, j in enumerate(k)), k) for k in permutations(range(7))]
        assert max(opts)[1] == tuple(range(7))
        assert sorted(opts, reverse=True)[0][0] > sorted(opts, reverse=True)[1][0]
        assignment[method] = sorted((x for x, _ in opts), reverse=True)[:2]
    idx = tags.index("help")
    directions = [v[:, i] / np.linalg.norm(v[:, i]) for i, v in enumerate(cross) if i != idx]
    direction = np.mean(directions, axis=0)
    out = np.zeros(32000)
    for j in range(0, 32000, 1024):
        s = slice(j, j + 1024)
        out[s] = (expand(p["help"][s]) - expand(p["base"][s])) @ direction.astype(np.float32)
    idx = []
    for g in keys["help"][1].values():
        out[g] -= np.mean(out[g])
        idx.extend(g)
    r = np.corrcoef(out[idx], keys["help"][0][idx])[0, 1]
    np.testing.assert_allclose(r, check["correlations"]["help"]["help"], rtol=1e-5, atol=1e-7)
    return dict(
        top_two=assignment,
        help=float(r),
        topics=tags,
        nonzero=changed,
        source=heads.digest(Path(__file__)),
        recount=tags if full else ["help"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--full", action="store_true")
    opt = p.parse_args()
    result = solve(opt.cache, json.loads(opt.report.read_bytes()), opt.full)
    result["input_file"] = heads.digest(opt.report)
    print(result)
    if opt.output:
        with opt.output.open("x") as f:
            json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
