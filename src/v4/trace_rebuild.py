"""Rejoin raw comparison texts, verify orientation by token content and re-sum scores."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
from math import fsum
import argparse
import gzip
import json
import numpy as np
import sentencepiece as sp
from tiebench import load_json, save_json, sha256_file
from . import tulu_data as t, tulu_score as old, fine_score as new

PUB = t.STORAGE
LABELS = ("helpfulness", "correctness", "coherence", "complexity")


def read(file):
    op = gzip.open if file.endswith(".gz") else open
    with op(PUB / file, "rb") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def raw():
    data = defaultdict(list)
    for split in ("train", "validation"):
        for x in read(f"helpsteer-{split}.jsonl.gz"):
            data[x["prompt"]].append((x["response"], tuple(int(x[a]) for a in LABELS), split))
    seen = set()
    for r in read("tulu-helpsteer-0-helpsteer-00000-of-00001.jsonl"):
        (q, a), (u, b) = r["chosen"], r["rejected"]
        assert q == u
        prompt, x, y = q["content"], a["content"], b["content"]
        seen.add(" ".join(prompt.split()))
        options = data.get(prompt, [])
        scores = {z: v for z, v, _ in options}
        if not (x in scores and y in scores and x != y and len(options) == len(scores)):
            continue
        lo, hi = scores[x], scores[y]
        assert sum(lo) == min(map(sum, scores.values()))
        if sum(lo) == sum(hi):
            yield "ties", prompt, x, y
        else:
            yield "inverted", prompt, x, y
            if all(a < b for a, b in zip(lo, hi, strict=True)):
                yield "dominated", prompt, x, y
            for alt, rating in scores.items():
                if alt in (x, y):
                    continue
                if sum(rating) == sum(lo):
                    yield "picked_min", prompt, x, alt
                if sum(rating) == sum(hi):
                    yield "picked_neg", prompt, y, alt
                if sum(rating) == max(map(sum, scores.values())):
                    yield "max_instead", prompt, alt, x
            if sum(hi) == max(map(sum, scores.values())):
                yield "max_instead", prompt, y, x
    for prompt, options in data.items():
        if " ".join(prompt.split()) in seen:
            continue
        if any(split != "validation" for _, _, split in options):
            continue
        ratings = {x: sum(v) for x, v, _ in options}
        if len(options) != len(ratings):
            continue
        vals = list(ratings.values())
        for x, y in permutations(ratings, 2):
            if ratings[x] <= ratings[y]:
                continue
            yield "valid", prompt, x, y
            if (max(vals), min(vals)) == (ratings[x], ratings[y]) and vals.count(
                ratings[x]
            ) == vals.count(ratings[y]) == 1:
                yield "valid_extremes", prompt, x, y


def sibling():
    def lists(name):
        out = {}
        for r in read(name):
            a, b = r["chosen"], r["rejected"]
            if a == b:
                continue
            assert len(a) == len(b) == 2 and a[0] == b[0]
            u, v = (row[1]["content"] for row in (a, b))
            key = a[0]["content"], *sorted([u, v])
            out[key] = (u, v) if key not in out else None
        return out

    a = lists("tulu-aspects-0-ultrafeedback_mean_aspects-00000-of-00001.jsonl")
    b = lists("tulu-overall-0-ultrafeedback_overall-00000-of-00001.jsonl")
    for key in a:
        if a[key] is None or b.get(key) is None:
            continue
        yield ("same" if a[key] == b[key] else "conflict"), key[0], *a[key]


def key(tokens, prefix):
    return sha256(np.asarray(tokens, dtype="<i4").tobytes()).digest(), int(prefix)


def rebuild(kind):
    bank = new.BANKS[kind]
    data, panels, *_ = bank.load()
    enc = sp.SentencePieceProcessor(model_file=str(PUB / "models/base/tokenizer.model"))
    look = defaultdict(list)
    for i, p in enumerate(data["q"]):
        seq = data["tokens"][data["offset"][i] : data["offset"][i + 1]]
        look[key(seq, p)].append(i)

    def document(lead, txt):
        src = enc.encode_as_ids(lead)
        line = enc.encode_as_ids(lead + txt)
        if not src or len(line) <= len(src) or len(line) > 2046 or line[: len(src)] != src:
            return
        return key([enc.bos_id()] + line + [enc.eos_id()], 1 + len(src))

    out = defaultdict(list)
    expected = Counter()
    for k, q, x, y in raw() if kind == "orientation" else sibling():
        if not q or not x or not y or x == y:
            continue
        expected[k] += 1
        prefix = "<|user|>\n" + q + "\n<|assistant|>\n"
        i = document(prefix, x)
        j = document(prefix, y)
        if i is None or j is None or i == j:
            continue
        assert i in look and j in look
        out[k].append((i, j, q))
    ids = {}
    for k, rows in out.items():
        orig = panels[k]

        def entry(v):
            i, j = v

            def get(z):
                seq = data["tokens"][data["offset"][z] : data["offset"][z + 1]]
                return key(seq, data["q"][z])

            return get(i), get(j)

        direct = Counter((a, b) for a, b, _ in rows)
        assert Counter(map(entry, orig)) == direct, (k, len(rows), len(orig))
        groups = {}
        aligned = []
        for a, b, q in rows:
            assert len(look[a]) == len(look[b]) == 1
            i, j = look[a][0], look[b][0]
            # Exact raw questions define joins above. The enrolled prompt unit for
            # uncertainty collapses whitespace (two such collisions among shared
            # same-oriented comparisons). Keep their separate answer pairs.
            normalized = " ".join(q.split())
            assert groups.setdefault(normalized, data["query"][i]) == data["query"][j] == data["query"][i]
            aligned.append((i, j, int(data["query"][i])))
        assert len(groups) == len(set(groups.values()))
        print("rejoined", kind, k, expected[k], len(rows), len(groups), flush=True)
        ids[k] = np.asarray(aligned)
    if kind == "orientation":
        assert [expected[k] for k in ("inverted", "ties", "dominated")] == [7168, 955, 1478]
    else:
        assert expected == {"conflict": 2872, "same": 10706}
    return data, ids, dict(expected)


def measure(a, b, ids):
    # Sum each policy log likelihood then take the difference on the pair.
    # Contrast with the original reference subtraction before summation.
    by = defaultdict(list)
    gaps = []
    for i, j, g in ids:
        z = fsum([fsum(a[i]), -fsum(a[j]), -fsum(b[i]), fsum(b[j])])
        by[int(g)].append(1.0 if z > 0 else 0.0 if z < 0 else 0.5)
        gaps.append(z)
    m = fsum(fsum(v) / len(v) for v in by.values()) / len(by)
    return dict(
        rows=len(ids),
        prompts=len(by),
        mean=m,
        above=int(np.sum(np.array(gaps) > 0)),
        below=int(np.sum(np.array(gaps) < 0)),
        positive=round(m * 100, 6),
    )


def process(kind, precision):
    data, ids, requested = rebuild(kind)
    if kind == "orientation":
        names = ("help", "base")
    else:
        names = ("mean", "overall")
    if precision == "bf16":
        assert kind == "orientation"

        def scores(name):
            return old.load(name, data)[0]

        path = t.OUT / "public_main.json"
        which = lambda obj, k: obj[k]["all"]["total"]["relative"]["help"]["orientation"]
    else:

        def scores(name):
            return new.load(name, kind, precision, data)[0]

        path = (
            new.OUT
            / precision
            / ("orientation_help.json" if kind == "orientation" else "sibling_core.json")
        )

        def which(obj, k):
            if kind == "orientation":
                return obj[k]["all"]["total"]["relative"]["help"]["orientation"]
            return obj[k]["total"]["difference"]["all"]["accuracy"]

    a, b = map(scores, names)
    stats = load_json(path)["panels"]
    rec = {}
    for k, rows in ids.items():
        v = measure(a, b, rows)
        w = which(stats, k)
        assert (v["prompts"], v["rows"]) == (w["prompts"], w["rows"])
        assert abs(w["mean"] - v["mean"]) < 1.0e-10
        rec[k] = v
        print(k, v, flush=True)
    result = dict(
        version=sha256_file(__file__),
        report=sha256_file(path),
        names=list(names),
        raw=requested,
        precision=precision,
        counts=rec,
    )
    dest = new.OUT / precision / ("independent_" + kind + ".json")
    if dest.exists():
        old_record = load_json(dest)
        if kind == "orientation" and precision == "bf16":
            # Preserve the original audit with its own code hash. The only change
            # to the algorithm is whitespace grouping. Require identical outputs.
            legacy = "0e8d5d88e33a449456d89f566765c55073fb7ed80ab16c195b846e74a070603b"
            if old_record["version"] == legacy:
                assert dict(old_record, version=result["version"]) == result
                print("reproduced the earlier orientation counts exactly", flush=True)
                return
        assert old_record == result
    else:
        save_json(dest, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=new.BANKS)
    p.add_argument("precision", choices=("bf16", *new.PREC))
    x = p.parse_args()
    process(x.kind, x.precision)
