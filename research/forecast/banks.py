"""Construct closed, article- or stem-disjoint frames before any pilot. No teacher inference."""

import re, sys, math, json, collections, hashlib
from pathlib import Path
from collections import Counter, defaultdict

D = Path(".bench/forecast")
R = Path("research/forecast/reports")


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(x):
    return " ".join(re.findall(r"\w+", x.casefold()))


def dump(key, banks, sources, flow):
    seen = set()
    info = {}
    for split, rows in banks.items():
        q = {norm(x["q"]) for x in rows}
        groups = {x["group"] for x in rows}
        assert len(q) == len(rows) and not (q | groups) & seen
        seen |= q | groups
        fn = D / (key + "_" + split + ".json")
        raw = json.dumps(rows, ensure_ascii=False, sort_keys=True)
        if fn.exists():
            assert fn.read_text() == raw
        else:
            fn.write_text(raw)
        info[split] = dict(
            n=len(rows),
            clusters=len(groups),
            sha256=digest(fn),
            identifiers=[x["id"] for x in rows],
        )
    print(key, flow, [(s, v["n"], v["clusters"]) for s, v in info.items()])
    (R / (key + "_frame.json")).write_text(
        json.dumps(dict(frames=info, sources=sources, flow=flow), indent=1) + "\n"
    )


def mathbank():
    from v4 import public_shards as ps, public_census
    from v4.math_data import normalize
    from tiebench import hx
    from exp1302b_genselect_audit import (
        parse_genselect_row,
        extract_last_boxed,
        answers_match,
    )
    from exp1318_e16_genselect_perm import _extract_problem_stem
    import pyarrow.parquet as pq

    banned = public_census.excluded()

    def exclude(x):
        if type(x) == dict:
            if "stem" in x:
                banned.add(hx(normalize(x["stem"])))
            if "problem_hash" in x:
                banned.add(x["problem_hash"])
            for v in x.values():
                exclude(v)
        if type(x) == list:
            for v in x:
                exclude(v)

    for name in ("wild/sample", "pass_length/problems", "gs_repair/enrolled"):
        exclude(json.loads((Path(".bench/oral") / (name + ".json")).read_text()))
    data = {}
    flow = Counter()
    sources = dict(revision=ps.REV)
    for i in [3, 8, 11, 6, 10, 1, 5, 2, 4, 9, 12]:
        file = ps.check(i)
        sources[file.name] = digest(file)
        offset = -1
        for batch in pq.ParquetFile(file).iter_batches(
            256,
            columns=[
                "problem",
                "generated_solution",
                "expected_answer",
                "problem_type",
            ],
        ):
            for r in batch.to_pylist():
                offset += 1
                flow["seen"] += 1
                gold = r["expected_answer"] or ""
                if r["problem_type"] != "has_answer_extracted" or not re.fullmatch(
                    r"-?\d+(?:\.\d+)?", gold.strip()
                ):
                    continue
                flow["decimal_key"] += 1
                a = parse_genselect_row(r["problem"], r["generated_solution"])
                if not a["k_ok"] or not 3 <= len(a["candidates"]) <= 6:
                    continue
                flow["parsed_k"] += 1
                stem = _extract_problem_stem(r["problem"])
                v = a["candidates"]
                if (
                    len(stem) + sum(map(len, v)) > 12000
                    or len(set(v)) != len(v)
                    or len(normalize(stem)) < 8
                ):
                    continue
                uid = hx(normalize(stem))
                if uid in banned:
                    continue
                if norm(stem) in data:
                    continue
                boxes = [extract_last_boxed(x) for x in v]
                data[norm(stem)] = dict(
                    id=uid,
                    group=uid,
                    q=stem,
                    c=v,
                    boxes=boxes,
                    gold=gold,
                    pass_ids=[j for j, b in enumerate(boxes) if answers_match(b, gold)],
                    row=[i, offset],
                )
        print(i, len(data), flow, flush=True)
        if len(data) >= 6400:
            break
    data = sorted(data.values(), key=lambda r: sha("enroll1" + r["id"]))
    flow["eligible"] = len(data)
    assert len(data) > 1550
    dump(
        "A",
        dict(
            train=data[: min(3072, len(data) - 900)],
            cal=data[-900:-500],
            pilot=data[-500:],
            reserve=data[3072:-900],
        ),
        sources,
        flow,
    )


def retrieval():
    sets = defaultdict(list)
    sources = {}
    used = set()
    banned = set()
    for part in ("dev", "train"):
        f = D / (part + ".json")
        sources[part] = digest(f)
        assert (
            sources[part]
            == dict(
                train="3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
                dev="95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
            )[part]
        )
        for article in json.loads(f.read_text())["data"]:
            g = sha(article["title"].casefold())
            if part == "dev":
                banned.add(g)
            if part == "train" and g in banned:
                continue
            cut = int(g[:8], 16) % 10
            split = (
                "reserve"
                if part == "dev"
                else ("train" if cut < 6 else "cal" if cut < 8 else "pilot")
            )
            sets[split].append((g, article))
    banks = {}
    flow = {}
    for split, articles in sets.items():
        docs = []
        qs = []
        index = defaultdict(list)
        lng = []
        for g, a in articles:
            for p in a["paragraphs"]:
                ix = len(docs)
                docs.append(p["context"])
                tok = norm(p["context"]).split()
                lng.append(len(tok))
                for w, count in Counter(tok).items():
                    index[w].append((ix, count))
                for q in p["qas"]:
                    text = norm(q["question"])
                    if text in used or not text:
                        continue
                    used.add(text)
                    qs.append(
                        dict(
                            id=q["id"],
                            group=g,
                            q=q["question"],
                            gold=[x["text"] for x in q["answers"]],
                            source=ix,
                        )
                    )
        n = len(docs)
        avg = sum(lng) / n
        rows = sorted(qs, key=lambda r: sha("enroll1" + r["id"]))[
            : dict(train=4096, cal=1024, pilot=768, reserve=5000)[split]
        ]
        for r in rows:
            scores = defaultdict(float)
            for w in sorted(set(norm(r["q"]).split())):
                posting = index[w]
                idf = math.log((n + 0.5) / (len(posting) + 0.5))
                for j, f in posting:
                    scores[j] += (
                        idf * 2.2 * f / (f + 1.2 * (0.25 + 0.75 * lng[j] / avg))
                    )
            ids = sorted(scores, key=lambda j: (-scores[j], j))[:2]
            for ix in (0, 1):
                if len(ids) < 2 and ix not in ids:
                    ids.append(ix)
            r.update(
                c=[docs[i] for i in ids], rank_ids=ids, scores=[scores[i] for i in ids]
            )
        banks[split] = rows
        flow[split] = dict(questions=len(qs), paragraphs=n, articles=len(articles))
    dump("B", banks, sources, flow)


if __name__ == "__main__":
    {"A": mathbank, "B": retrieval}[sys.argv[1]]()
