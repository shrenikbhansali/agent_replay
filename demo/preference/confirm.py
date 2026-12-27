"""Independent textual reproduction of the H4, TRL, AI2 and strict Argilla findings."""

from collections import Counter
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

import orjson
import pyarrow.parquet as pq
from fetch import manifest, get, SIGNATURE


def groups(path):
    for chunk in pq.ParquetFile(path).iter_batches(
        batch_size=1024,
        use_threads=False,
        columns=["chosen", "rejected", "score_chosen", "score_rejected"],
    ):
        for a in chunk.to_pylist():
            u, v = a["chosen"], a["rejected"]
            assert len(u) == len(v) == 2 and u[0] == v[0]
            yield (
                u[0]["content"],
                u[1]["content"],
                v[1]["content"],
                a["score_chosen"],
                a["score_rejected"],
            )


def history(path):
    # A second reader. All matches use the actual bytes, including for repeated rows.
    def parse(k):
        return Counter(r for f in manifest()[k] for r in groups(get(path, f)))

    fields = ("trl", "revised", "allenai", "oct24")
    test = {k: parse(k + "-test") for k in fields}

    def compare(src, tgt):
        raw = set(x[0] for x in src)
        pick = set(x[:3] for x in src)
        return dict(
            n=sum(tgt.values()),
            prompt=sum(tgt[x] for x in tgt if x[0] in raw),
            pair=sum(tgt[x] for x in tgt if x[:3] in pick),
            score=sum(tgt[x] for x in tgt if x in src),
            shared_count=sum((src & tgt).values()),
        )

    h4 = parse("revised-train")
    trl = parse("trl-train")
    check = {}
    check["h4"] = compare(h4, test["revised"])
    check["trl"] = compare(trl, test["trl"])
    check["h4_on_trl"] = compare(trl, test["revised"])
    check["trl_on_h4"] = compare(h4, test["trl"])
    check["same_multiset"] = (h4 + test["revised"]) == (trl + test["trl"])
    del h4, trl
    ai = parse("allenai-train")
    old = parse("oct24-train")
    check["allenai_on_old"] = compare(old, ai)
    check["h4_on_allenai"] = compare(ai, test["revised"])
    return check


def original(path, source):
    bag = {}
    for x in manifest()[source]:
        q = get(path, x)
        with (gzip.open if q.suffix == ".gz" else open)(q, "rb") as f:
            for s in f:
                z = orjson.loads(s)
                raw = z["instruction"]
                if raw in bag:
                    bag[raw] = None
                    continue
                vals = []
                for c in z["completions"]:
                    try:
                        asp = (
                            sum(
                                int(c["annotations"][k]["Rating"])
                                for k in (
                                    "honesty",
                                    "truthfulness",
                                    "instruction_following",
                                    "helpfulness",
                                )
                            )
                            / 4
                        )
                    except (KeyError, ValueError, TypeError):
                        asp = None
                    vals.append((c["response"], c["overall_score"], asp))
                bag[raw] = vals
    return bag


def independent(path):
    body = original(path, "revised-original")
    stats = Counter()
    for named in manifest()["argilla-clean"]:
        for block in pq.ParquetFile(get(path, named)).iter_batches(512, use_threads=False):
            for r in block.to_pylist():
                p = r["prompt"]
                ans = r["chosen"][1]["content"]
                neg = r["rejected"][1]["content"]
                stats["source"] += 1
                stats["strict_file"] += r["chosen-rating"] > r["rejected-rating"]
                if not body.get(p) or ans == neg:
                    continue
                options = body[p]
                if len(options) != 4 or len({s[0] for s in options}) != 4:
                    continue
                if any(z[2] is None for z in options):
                    continue
                data = dict((z[0], z[2]) for z in options)
                if ans not in data or neg not in data:
                    continue
                stats["paired"] += 1
                stats["strict"] += data[ans] > data[neg]
                stats["compatible"] += (
                    data[ans] == r["chosen-rating"] and data[neg] == r["rejected-rating"]
                )
                best = max(data.values())
                winners = [a for a, v in data.items() if v == best]
                stats["first"] += winners[0] == ans
                if len(winners) > 1:
                    stats["ties"] += 1
                    stats["ties_first"] += winners[0] == ans
    del body
    base = original(path, "old-original")
    replay = Counter()
    for ff in manifest()["allenai-train"]:
        for q, u, v, x, y in groups(get(path, ff)):
            vals = base.get(q)
            if not vals or len(vals) != 4 or len(set(r[0] for r in vals)) != 4 or u == v:
                continue
            labels = {r[0] for r in vals}
            if u not in labels or v not in labels:
                continue
            pos = max(vals, key=lambda k: float(k[1]))
            rng = random.Random(42)
            neg = pos
            while neg == pos:
                neg = rng.choice(vals)
            replay["aligned"] += 1
            replay["replay"] += pos[0] == u and neg[0] == v
    return dict(argilla=dict(stats), allenai=dict(replay))


def run(path, main, out):
    d = history(path)
    v = independent(path)
    root = json.loads(main.read_bytes())
    assert root["releases"] == SIGNATURE
    viewed = root["banks"]
    for k, a, b in (
        ("h4_on_trl", "trl-train", "revised-test"),
        ("trl_on_h4", "trl-test", "revised-train"),
        ("h4", "revised-test", "revised-train"),
        ("allenai_on_old", "allenai-train", "oct24-train"),
        ("h4_on_allenai", "allenai-train", "revised-test"),
    ):
        z = viewed[a]["against"][b]
        # Test prompts are unique in these files. For the cross checks compare
        # in the direction of the original test whenever available.
        if a.endswith("-train") and b.endswith("-test"):
            z = viewed[a]["test_in"][b]
        assert d[k]["prompt"] == z["prompt"] and d[k]["pair"] == z["same"]
    x = viewed["argilla-clean"]["origin"]["revised-original"]["distinct"]["aspects"]
    g = v["argilla"]
    assert g["paired"] == x["n"] == g["compatible"] == g["first"] == g["strict"]
    assert g["ties_first"] == g["ties"] == x["counts"]["first_tied"]["count"]
    a = viewed["allenai-train"]["origin"]["old-original"]["distinct"]["overall"]
    assert a["n"] == v["allenai"]["aligned"]
    assert a["counts"]["first_and_restart"]["count"] == v["allenai"]["replay"]
    result = dict(
        splits=d,
        checks=v,
        release=SIGNATURE,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(main.read_bytes()).hexdigest(),
    )
    print(json.dumps(result, sort_keys=True), flush=True)
    if out.is_file():
        assert json.loads(out.read_bytes()) == result
    else:
        with out.open("x") as f:
            f.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for k in ("path", "main", "out"):
        args.add_argument(k, type=Path)
    run(**vars(args.parse_args()))
