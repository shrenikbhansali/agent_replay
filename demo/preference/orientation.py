"""Reconstruct preference orientation using original strings. Does not fit or score models."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from fetch import get, manifest, SIGNATURE

FILES = Path(__file__).resolve().parent
PANEL = "38a487249f9a7d5b73db38585131bffc2ad24c84f40bab317502caf645c3730c"
RAW = "45d925357bd70b5f4fae886e28c02e1c1d75387678138f0e229bf354531ebf2b"
SCORES = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")


def pin(name, digest):
    raw = (FILES / name).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Use the pinned " + name)
    return json.loads(raw)


def lines(p):
    if p.name.endswith(".parquet"):
        import pyarrow.parquet

        h = pyarrow.parquet.ParquetFile(p)
        for part in h.iter_batches(batch_size=256, use_threads=False):
            yield from part.to_pylist()
    else:
        op = gzip.open if p.name.endswith(".gz") else open
        with op(p, "rb") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def ratings(cache, download):
    out = defaultdict(list)
    pins = pin("annotations.json", RAW)
    for split in ("train", "validation"):
        for r in lines(get(cache, pins["helpsteer-" + split], download)):
            g = tuple(r[k] for k in SCORES)
            if any(type(x) is not int or x < 0 or x > 4 for x in g):
                raise ValueError(g)
            out[r["prompt"]].append((r["response"], g, split))
    return out


def pair(r):
    c, d = r["chosen"], r["rejected"]
    if not all(isinstance(x, list) and len(x) == 2 for x in (c, d)):
        return
    if any([v["role"] for v in x] != ["user", "assistant"] for x in (c, d)):
        return
    if c[0]["content"] != d[0]["content"]:
        return
    return (c[0]["content"], c[1]["content"], d[1]["content"])


def distinct_sql(single, train, validation):
    # A third implementation. Read raw JSON via SQLite's JSON functions, use
    # exact text joins, require a single training group with all texts distinct.
    stmt = """
    CREATE TABLE hs AS
      SELECT record->>'$.prompt' q, record->>'$.response' a,
       json_extract(record,'$.coherence') + json_extract(record,'$.helpfulness') +
       json_extract(record,'$.complexity') + json_extract(record,'$.correctness') v
       FROM original;
    DROP TABLE original;
    CREATE INDEX r ON hs(q);
    CREATE TABLE eligible AS
      SELECT q FROM hs GROUP BY q HAVING count(*)=count(DISTINCT a);
    CREATE UNIQUE INDEX e ON eligible(q);
    CREATE TABLE p AS
      SELECT record->>'$.chosen[0].content' q, record->>'$.chosen[1].content' x,
             record->>'$.rejected[1].content' y FROM pairs
        WHERE record->>'$.chosen[0].content'=record->>'$.rejected[0].content'
    ;
    DROP TABLE pairs;
    SELECT count(*), sum(c.v>d.v), sum(c.v=d.v),sum(c.v<d.v)
      FROM p JOIN eligible ON p.q=eligible.q
      JOIN hs c ON p.q=c.q AND p.x=c.a
      JOIN hs d ON p.q=d.q AND p.y=d.a WHERE p.x<>p.y
    """
    with sqlite3.connect(":memory:") as cx:
        cx.execute("pragma temp_store=memory")
        for t, path in (("original", train), ("pairs", single), ("val", validation)):
            cx.execute(f"create table {t} (record text)")
            op = gzip.open if path.name.endswith(".gz") else open
            with op(path, "rt", encoding="utf-8") as f:
                cx.executemany(f"insert into {t} values (?)", ((r,) for r in f if r.strip()))
        # json_extract is available in older SQLite releases lacking ->>.
        import re

        stmt = re.sub("record->>'([^']+)'", r"json_extract(record,'\1')", stmt)
        setup, query = stmt.rsplit(";", 1)
        cx.executescript(setup)
        fields = ("n", "higher", "tie", "lower")
        raw = dict(zip(fields, cx.execute(query).fetchone()))
        cx.execute("DELETE FROM eligible WHERE q IN (SELECT json_extract(record,'$.prompt') FROM val)")
        filtered = dict(zip(fields, cx.execute(query).fetchone()))
    return filtered, raw


def match(grp, x, y):
    if not grp:
        return "absent_prompt", None
    if len({row[2] for row in grp}) > 1:
        return "split_overlap", None
    text = [row[0] for row in grp]
    if x == y:
        return "same_text", None
    if x not in text or y not in text:
        return "absent_text", None
    if text.count(x) != 1 or text.count(y) != 1:
        return "ambiguous_text", None
    tag = "distinct" if len(set(text)) == len(text) else "other_repeats"
    return tag, (text.index(x), text.index(y))


def describe(out, grp, i, j):
    cv, rv = grp[i][1], grp[j][1]
    order = out["order"]
    order["n"] += 1
    order[grp[i][-1]] += 1
    order["size_" + str(len(grp))] += 1
    order["chosen_earlier"] += int(i < j)
    for k, (text, scores, _) in (("chosen", grp[i]), ("rejected", grp[j])):
        out[k]["characters"] += len(text)
        for name, rating in zip(SCORES, scores):
            out[k][name] += rating
    for name, c, r in zip(SCORES + ("four",), cv + (sum(cv[:4]),), rv + (sum(rv[:4]),)):
        out[name]["higher" if c > r else "lower" if c < r else "tie"] += 1
    for attrs, idx in (("four", 4), ("three", 3), ("five", 5)):
        val = out["dominance_" + attrs]
        for side, c, r in (("chosen", cv[:idx], rv[:idx]), ("rejected", rv[:idx], cv[:idx])):
            val[side + "_weak"] += int(c != r and all(a >= b for a, b in zip(c, r)))
            val[side + "_strict"] += int(all(a > b for a, b in zip(c, r)))
        val["equal"] += int(cv[:idx] == rv[:idx])
    scores = [sum(row[1][:4]) for row in grp]
    out["gap_quarters"][str(scores[i] - scores[j])] += 1
    for col, idx in (("chosen", i), ("rejected", j)):
        for fn, name in ((max, "max"), (min, "min")):
            val = fn(scores)
            if scores[idx] != val:
                continue
            ix = [k for k, v in enumerate(scores) if v == val]
            cell = out[col + "_" + name]
            cell["n"] += 1
            if len(ix) > 1:
                cell["multiple"] += 1
                cell["first"] += int(idx == ix[0])
                cell["last"] += int(idx == ix[-1])
                cell["support_" + str(len(ix))] += 1
                if scores[i] != scores[j]:
                    cell["strict_multiple"] += 1
                    cell["strict_first"] += int(idx == ix[0])
                    cell["strict_last"] += int(idx == ix[-1])


def audit(hs, filepath, name):
    counts, tags, outcomes, distribution = Counter(), Counter(), Counter(), Counter()
    texts = Counter()
    distinct, linked = defaultdict(Counter), defaultdict(Counter)
    for r in lines(filepath):
        counts["records"] += 1
        source = r.get("source")
        tags[str(source)] += 1
        match_pair = pair(r)
        if name == "mixture" and source != "helpsteer":
            if match_pair and match_pair[0] in hs:
                q, x, y = match_pair
                text = {v[0] for v in hs[q]}
                counts["other_prompt"] += 1
                if x in text and y in text:
                    counts["other_both"] += 1
            continue
        counts["examined"] += 1
        if match_pair is None:
            outcomes["format"] += 1
            continue
        q, x, y = match_pair
        texts[match_pair] += 1
        if "score_chosen" in r and "score_rejected" in r:
            a, b = r["score_chosen"], r["score_rejected"]
            distribution["higher" if a > b else "lower" if a < b else "tie"] += 1
        grp = hs.get(q)
        label, ix = match(grp, x, y)
        outcomes[label] += 1
        if ix is None:
            continue
        describe(linked, grp, *ix)
        if label == "distinct":
            describe(distinct, grp, *ix)
    counts["prompts"] = len({r[0] for r in texts})
    counts["unique_pairs"] = len(texts)
    if sum(outcomes.values()) != counts["examined"]:
        raise ValueError(name)
    return dict(
        rows=counts,
        sources=tags,
        join=outcomes,
        export_grade=distribution,
        assigned=linked,
        distinct=distinct,
    ), texts


def membership(pairs, bank):
    questions = {q for q, _, _ in bank}
    same = sum((pairs & bank).values())
    flipped = Counter({(q, y, x): n for (q, x, y), n in bank.items() if x != y})
    return dict(
        queries=sum(n for (q, _, _), n in pairs.items() if q in questions),
        same=same,
        flipped_distinct=sum((pairs & flipped).values()),
        equal=pairs == bank,
    )


def analyze(cache, download=False, main_only=False):
    hs = ratings(cache, download)
    one = get(cache, manifest()["tulu-helpsteer"][0], download)
    train = get(cache, pin("annotations.json", RAW)["helpsteer-train"], download)
    validation = get(cache, pin("annotations.json", RAW)["helpsteer-validation"], download)
    sql, train_only = distinct_sql(one, train, validation)
    files = {"standalone": one}
    if not main_only:
        files.update({k: get(cache, e, download) for k, e in pin("helpsteer.json", PANEL).items()})
    data, banks = {}, {}
    for k, f in files.items():
        data[k], banks[k] = audit(hs, f, k)
        for target, bank in banks.items():
            if target != k:
                data[k].setdefault("vs", {})[target] = membership(banks[k], bank)
    primary = data["standalone"]["distinct"]
    if sql != dict(
        n=primary["order"]["n"], **{k: primary["four"][k] for k in ("higher", "tie", "lower")}
    ):
        raise ValueError("Direct and SQL counts differ")
    return dict(
        sql=sql,
        sql_train_only=train_only,
        reports=data,
        source=dict(
            pins=SIGNATURE,
            raw=RAW,
            file=PANEL,
            analysis=sha256(Path(__file__).read_bytes()).hexdigest(),
            prompts=len(hs),
            rows=sum(map(len, hs.values())),
        ),
    )


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache", type=Path)
    arg.add_argument("--fetch", action="store_true", help="Fetch missing files")
    arg.add_argument(
        "--standalone", action="store_true", help="Only the three main files. No parquet imports."
    )
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    cfg = arg.parse_args()
    result = analyze(cfg.cache, cfg.fetch, cfg.standalone)
    raw = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if cfg.check:
        official = json.loads(cfg.check.read_text())
        if cfg.standalone:
            official["reports"] = {"standalone": official["reports"]["standalone"]}
        if result != official:
            raise ValueError("Reference report differs")
        print("verified", cfg.check, result["sql"])
    elif cfg.output:
        if cfg.output.exists() and cfg.output.read_text() != raw:
            raise ValueError("Output exists and differs")
        cfg.output.write_text(raw)
        print(cfg.output, result["sql"])
    else:
        print(raw, end="")


if __name__ == "__main__":
    main()
