"""Compare equally many signed token observations at different answer positions.

The order inside expand.NAMES or wide_source.FILES is part of the seed.
Only per-file histograms live in the private cache. No pair identifiers in output.
"""

import argparse
from collections import Counter
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import sentencepiece as sp

import expand
import exposure
import extend_data as ext
import fetch
import heads
import records
import wide_data as data
import wide_source as src

ROOT = Path(__file__).resolve().parents[2]
PLAN = "7762b6c9114d88aad0773ac6a6f1b6693eb336533be5868ee46ea880cec0a110"
LARGE = ROOT / ".bench/oral/lineage"
HISTORY = ROOT / "results/v4/history"
SOURCES = ("all", "suffix", "eligible", "residual")
DRAWS = tuple(f"draw{i}" for i in range(8))
CASES = SOURCES + ("first", "second", "last", "null") + DRAWS
SEED = 146631


def check_plan():
    assert heads.digest(ROOT / "prereg/v4_first_vs_random.md") == PLAN
    return heads.digest(Path(__file__))


def add(dst, ids):
    v = ids[ids < len(dst)]
    if len(v) < 15000:
        np.add.at(dst, v, 1)
    else:
        dst += np.bincount(v, minlength=len(dst))


class Aligned:
    def __init__(self, size, index):
        self.count = {k: np.zeros((2, size), np.int64) for k in CASES}
        self.stats = Counter()
        self.rng = np.random.Generator(np.random.PCG64(SEED + index))

    def update(self, tokens, sizes, flip):
        a, b = tokens
        na, nb = sizes
        assert len(na) == len(nb) == len(flip)
        assert na.sum() == len(a) and nb.sum() == len(b)
        row = np.arange(len(na))
        common = np.minimum(na, nb)
        owners = np.repeat(row, common)
        pos = np.arange(len(owners)) - (np.cumsum(common) - common)[owners]
        left = a[(np.cumsum(na) - na)[owners] + pos]
        right = b[(np.cumsum(nb) - nb)[owners] + pos]
        mismatch = left != right
        owner = owners[mismatch]
        rank = pos[mismatch]
        counts = np.bincount(owner, minlength=len(row))
        selected = counts > 0
        start = common.copy()
        end = np.cumsum(counts)[selected]
        first = end - counts[selected]
        start[selected] = rank[first]
        self.stats.update(
            rows=len(row),
            eligible=len(first),
            multiple=int((counts > 1).sum()),
            aligned=int(mismatch.sum()),
            common=int(start.sum()),
        )
        for side, (x, n) in enumerate(zip(tokens, sizes, strict=True)):
            ids = np.repeat(row, n)
            suffix = np.arange(len(x)) - (np.cumsum(n) - n)[ids] >= start[ids]
            add(self.count["all"][side], x)
            add(self.count["suffix"][side], x[suffix])
            add(self.count["eligible"][side], x[suffix & selected[ids]])
        if not len(first):
            return
        mismatch_ids = np.stack((left[mismatch], right[mismatch]))
        sample = first[:, None] + self.rng.integers(
            0, counts[selected, None], size=(len(first), 8)
        )
        for case, ix in zip(
            ("first", "second", "last", *DRAWS),
            (first, np.minimum(first + 1, end - 1), end - 1, *sample.T),
            strict=True,
        ):
            for s in (0, 1):
                add(self.count[case][s], mismatch_ids[s, ix])
        for s in (0, 1):
            add(
                self.count["null"][s],
                mismatch_ids[s ^ flip[selected].astype(int), first],
            )

    def finish(self):
        z = self.count
        z["residual"][:] = z["eligible"] - z["first"]
        assert np.all(z["residual"] >= 0)
        assert np.all(z["suffix"] >= z["eligible"]) and np.all(z["all"] >= z["suffix"])
        assert np.array_equal(z["null"].sum(0), z["first"].sum(0))
        for k in CASES[len(SOURCES) :]:
            assert np.all(z[k].sum(1) <= self.stats["eligible"])
        return z


def save(cache, output, name, group, idx, obj):
    key = f"{name}_{group}"
    h = obj.finish()
    proof = data.store(
        cache / "offsets" / (key + ".npz"), {"h": np.stack(list(h.values()))}
    )
    rc = dict(
        code=check_plan(),
        plan=PLAN,
        key=key,
        seed=SEED + idx,
        stats=dict(obj.stats),
        proof=proof,
        totals={k: v.sum(axis=1).tolist() for k, v in h.items()},
    )
    src.write_record(output / "offsets" / "inputs" / (key + ".json"), rc)
    print(key, rc["stats"], flush=True)


def load(cache, output, name, group):
    key = f"{name}_{group}"
    receipt = data.record(output / "offsets" / "inputs" / (key + ".json"))
    assert (receipt["plan"], receipt["code"], receipt["key"]) == (
        PLAN,
        check_plan(),
        key,
    )
    arr = data.load(cache / "offsets" / (key + ".npz"), receipt["proof"])["h"]
    h = dict(zip(CASES, arr, strict=True))
    assert {k: v.sum(axis=1).tolist() for k, v in h.items()} == receipt["totals"]
    return h


def tulu(cache, out, name, workers):
    tok = sp.SentencePieceProcessor(
        model_file=str(heads.small(cache, "base", "tokenizer.model", False))
    )
    assert len(tok) == heads.N
    idx = expand.NAMES.index(name)
    obj = Aligned(heads.N, idx)
    texts = []
    swaps = []

    def consume():
        if not texts:
            return
        tokens = tok.encode(texts, out_type=int, num_threads=workers)
        arrays, sizes = [], []
        for s in (0, 1):
            seq = tokens[s::2]
            n = np.fromiter(map(len, seq), np.int32)
            sizes.append(n)
            arrays.append(
                np.fromiter(
                    (t for row in seq for t in row), np.int32, count=int(n.sum())
                )
            )
        obj.update(arrays, sizes, np.asarray(swaps))
        swaps.clear()
        texts.clear()

    with tempfile.TemporaryDirectory() as private:
        if name in expand.OLD:
            path = fetch.get(cache, heads.models()[name]["pairs"])
            original = exposure.read(cache, name)[0]["all"]
        else:
            path = fetch.get(Path(private), ext.manifest()[name]["pairs"], True)
            original = ext.read(cache, name)[0]["real"]
        for i, row in enumerate(records.streams(path)):
            _, pair = exposure.pair(row)
            if pair is not None:
                texts.extend(pair)
                swaps.append(ext.flip(name, i))
                if len(swaps) >= 512:
                    consume()
        consume()
    np.testing.assert_array_equal(obj.count["suffix"], original[0])
    np.testing.assert_array_equal(obj.count["first"], original[1])
    save(cache, out, name, "tulu", idx, obj)


def wide(cache, out, name):
    import tokenizers

    start = time.monotonic()
    idx = src.FILES.index(name)
    old = data.read_index(cache, out / "wide", name)
    with tempfile.TemporaryDirectory() as private:
        for group, size in src.TOKENS.items():
            obj = Aligned(size, idx)
            engine = tokenizers.Tokenizer.from_file(str(src.canonical(cache, group)))
            engine.no_padding()
            engine.no_truncation()
            status = Counter()
            offset = 0
            for batch in data.batches(Path(private), name, True):
                keys, pos, neg = data.unpack(batch, status)
                if not pos:
                    continue
                for k, values in keys.items():
                    np.testing.assert_array_equal(
                        old[k][offset : offset + len(pos)], values
                    )
                bits = np.fromiter(
                    (ext.flip(name, offset + i) for i in range(len(pos))), int
                )
                (a, na), (b, nb) = (data.tokenize(engine, x) for x in (pos, neg))
                obj.update((a, b), (na, nb), bits)
                if offset // 30000 != (offset + len(pos)) // 30000:
                    print(
                        name,
                        group,
                        offset,
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
                offset += len(pos)
            assert offset == len(old["pairs"])
            original = data.totals(cache, out / "wide", name, group)
            for k in ("all", "suffix", "first"):
                np.testing.assert_array_equal(obj.count[k], original[k])
            save(cache, out, name, group, idx, obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roster", choices=["tulu", "wide"])
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    check_plan()
    for name in a.names:
        if a.roster == "tulu":
            tulu(
                LARGE / "cache",
                HISTORY,
                name,
                int(os.environ.get("SLURM_CPUS_PER_TASK", 3)),
            )
        else:
            wide(LARGE / "wide", HISTORY, name)
