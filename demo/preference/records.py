"""Parse pinned releases into local, exact-match indexes. No text in these indexes."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import math
import os

import orjson
from fetch import SIGNATURE, manifest, get

SCHEMA = 1
AXES = ("helpfulness", "honesty", "instruction_following", "truthfulness")
PUBLIC = ("oct24-train", "oct24-test", "oct27-train", "oct27-test", "revised-train", "revised-test")
ORIGINAL = ("old-original", "revised-original")
PAIRS = tuple(k for k in manifest() if k not in ORIGINAL and not k.startswith("helpsteer2-"))


def identifier(text):
    if not isinstance(text, str):
        raise TypeError("No text identifier for a non-string field")
    return sha256(text.encode("utf-8")).hexdigest()


def streams(path, cols=None):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        file = pq.ParquetFile(path)
        names = set(file.schema_arrow.names)
        if cols is not None:
            names = names.intersection(cols)
        for batch in file.iter_batches(batch_size=512, columns=sorted(names), use_threads=False):
            yield from batch.to_pylist()
    else:
        op = gzip.open if path.suffix == ".gz" else open
        with op(path, "rb") as f:
            for line in f:
                if line.strip():
                    yield orjson.loads(line)


def rows(k, cache):
    fields = {
        "chosen",
        "rejected",
        "chosen_score",
        "rejected_score",
        "score_chosen",
        "score_rejected",
        "prompt",
        "instruction",
        "chosen_response",
        "rejected_response",
        "chosen_avg_rating",
        "rejected_avg_rating",
        "chosen-rating",
        "rejected-rating",
    }
    for spec in manifest()[k]:
        path = get(cache, spec)
        yield from streams(path, fields if k in PAIRS else None)


def grade(x):
    try:
        y = float(x)
        return y if math.isfinite(y) else None
    except (ValueError, TypeError):
        return None


def convert_source(row):
    q = identifier(row["instruction"])
    options = []
    for r in row["completions"]:
        scores = [grade((r.get("annotations", {}).get(k) or {}).get("Rating")) for k in AXES]
        mean = sum(scores) / len(scores) if None not in scores else None
        options.append(
            (identifier(r["response"]), grade(r["overall_score"]), mean, r["model"], len(r["response"]))
        )
    return q, options


def convert_pair(row):
    # Require a common, single-turn user prompt exactly as fed to both responses.
    if "chosen_response" in row:
        q, x, y = row["instruction"], row["chosen_response"], row["rejected_response"]
    else:
        a, b = row.get("chosen"), row.get("rejected")
        if not isinstance(a, list) or not isinstance(b, list):
            return "not_chat", None
        if len(a) != 2 or len(b) != 2:
            return "other_length", None
        if (
            a[0].get("role") != "user"
            or b[0].get("role") != "user"
            or a[1].get("role") != "assistant"
            or b[1].get("role") != "assistant"
        ):
            return "other_roles", None
        if a[0]["content"] != b[0]["content"]:
            return "different_prompts", None
        q, x, y = a[0]["content"], a[1]["content"], b[1]["content"]
    if not all(isinstance(v, str) for v in (q, x, y)):
        return "not_string", None
    s = t = None
    for a, b in (
        ("score_chosen", "score_rejected"),
        ("chosen_score", "rejected_score"),
        ("chosen-rating", "rejected-rating"),
        ("chosen_avg_rating", "rejected_avg_rating"),
    ):
        if a in row and b in row:
            s, t = grade(row[a]), grade(row[b])
            break
    return "ok", (identifier(q), identifier(x), identifier(y), s, t)


def target(cache, k):
    if k not in PAIRS + ORIGINAL:
        raise ValueError(k)
    return cache / "private-index" / (k + ".jsonl")


def seal(path):
    h = sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def process(k, cache):
    out = target(cache, k)
    out.parent.mkdir(exist_ok=True, mode=0o700)
    stage = out.with_suffix(".part")
    counts = Counter()
    with stage.open("wb") as f:
        for r in rows(k, cache):
            if k in ORIGINAL:
                label, doc = "ok", convert_source(r)
            else:
                label, doc = convert_pair(r)
            counts[label] += 1
            if doc is not None:
                f.write(orjson.dumps(doc) + b"\n")
    meta = dict(
        schema=SCHEMA,
        pins=SIGNATURE,
        parser=seal(__file__),
        tag=k,
        rows=sum(counts.values()),
        counts=dict(counts),
        sha256=seal(stage),
    )
    if (
        out.is_file()
        and out.with_suffix(".json").is_file()
        and orjson.loads(out.with_suffix(".json").read_bytes()) != meta
    ):
        stage.unlink()
        raise ValueError(f"{k} does not reproduce existing index. Choose a fresh cache.")
    os.replace(stage, out)
    out.with_suffix(".json").write_bytes(orjson.dumps(meta) + b"\n")
    print(k, dict(counts), flush=True)
    return meta


def read(cache, k):
    path = target(cache, k)
    meta = orjson.loads(path.with_suffix(".json").read_bytes())
    if (meta["pins"], meta["schema"], meta["tag"], meta["parser"], meta["sha256"]) != (
        SIGNATURE,
        SCHEMA,
        k,
        seal(__file__),
        seal(path),
    ):
        raise ValueError(f"Index verification failed for {k}")
    data = list(streams(path))
    if len(data) != meta["counts"]["ok"]:
        raise ValueError(k)
    return data, meta


def original(cache, k):
    data, meta = read(cache, k)
    out = {}
    for q, items in data:
        if q in out:
            out[q] = None
        else:
            out[q] = items
    return out, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("banks", nargs="*")
    cfg = parser.parse_args()
    for k in cfg.banks or (*ORIGINAL, *PUBLIC, *[t for t in PAIRS if t not in PUBLIC]):
        process(k, cfg.cache)


if __name__ == "__main__":
    main()
