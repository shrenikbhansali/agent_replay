"""Construct the restricted overlap graph. No model scoring or test release."""

from collections import defaultdict, Counter
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from tiebench import hx, sha256_file
from . import ORAL, NEW, ROOT
from .recognition_inputs import path, PRIVATE, SOURCES, verify_all

REG = PRIVATE / "registry"
KEY = "recognition-2"


def norm(s):
    # Preserve math signs, digits, and operators. Do not treat spacing variants as new.
    return "".join(
        unicodedata.normalize("NFKC", s).casefold().replace("−", "-").split()
    )


def canonical_url(raw):
    u = re.sub(r"^https?://(?:www\.)?", "", (raw or "").strip().casefold())
    u = re.split(r"[?#]", u, maxsplit=1)[0].strip("/")
    cf = re.search(
        r"codeforces\.com/(?:problemset/problem/(\d+)/|(?:contest|gym)/(\d+)/problem/)([a-z0-9]+)",
        u,
    )
    if cf:
        return f"cf:{cf[1] or cf[2]}:{cf[3]}"
    if not u or "/" not in u or u.endswith(("/problems", "/problem", "/tasks")):
        return None
    return u


def records(file, fields=None):
    if file.suffix == ".parquet":
        for batch in pq.ParquetFile(file).iter_batches(
            256, columns=fields, use_threads=False
        ):
            yield from batch.to_pylist()
    else:
        with file.open() as f:
            for line in f:
                yield json.loads(line)


def math_key(r):
    return hx([r["problem"], r["solution"], r["level"], r["type"]])


def check_mirror():
    # Multisets catch duplicates. Row ordering is irrelevant.
    original = Counter(
        math_key(r)
        for p in (SOURCES / "competition_math").rglob("*.parquet")
        for r in records(p)
    )
    result = {}
    combined = Counter()
    for split in ["train", "test"]:
        main = Counter(
            math_key(r)
            for r in records(path("MATH", f"data/{split}-00000-of-00001.parquet"))
        )
        other = Counter(
            math_key(r)
            for p in (SOURCES / "hendrycks_math").rglob(f"{split}-*.parquet")
            for r in records(p)
        )
        combined.update(main)
        result[split] = dict(
            n=sum(main.values()),
            only_aggregate=sum((main - other).values()),
            only_subject=sum((other - main).values()),
        )
    result["official_combined"] = dict(
        n=sum(original.values()),
        only_aggregate=sum((combined - original).values()),
        only_official=sum((original - combined).values()),
    )
    return result


def historical(add):
    for i in range(14):
        for text in json.loads((PRIVATE / "r0" / f"{i}.json").read_bytes()):
            add("GenSelect", text)
    for item in json.loads((NEW / "evalplus/questions.json").read_bytes()):
        add("EvalPlus", item["question_content"])
    for item in json.loads((NEW / "tabmwp/dev.json").read_bytes()).values():
        add("TabMWP", item["question"])
    sys.path.insert(0, str(ROOT / "demo/matching"))
    import ppe

    assert sha256_file(NEW / "ppe/data.zip") == ppe.SOURCES["data.zip"][1]
    with zipfile.ZipFile(NEW / "ppe/data.zip") as z:
        for task in ppe.TASKS:
            for row in ppe.loads(z.read(f"data/{task}_best_of_k/{ppe.FIRST}.json")):
                add("PPE-" + task, row["prompt"])
    for p in sorted((ORAL / "lcb_raw").glob("*.jsonl")):
        for row in records(p):
            uid = None
            if row["platform"].casefold() == "codeforces":
                q = str(row["question_id"]).casefold()
                m = re.fullmatch(r"([0-9]+)[_ -]?([a-z]\d*)", q)
                if m:
                    uid = f"cf:{m[1]}:{m[2]}"
            add("LiveCodeBench", row["question_content"], uid)
    for p in sorted((SOURCES / "code_contests").rglob("*.parquet")):
        for r in records(p, ["description", "cf_contest_id", "cf_index"]):
            uid = (
                f"cf:{r['cf_contest_id']}:{str(r['cf_index']).lower()}"
                if r["cf_index"] and r["cf_contest_id"]
                else None
            )
            add("CodeContests", r["description"], uid)
    for r in records(path("MATH-500", "test.jsonl")):
        add("MATH-500", r["problem"])
    for kind in ("train", "dev"):
        for row in json.loads(
            (ORAL / "e82_lcb_upgrade" / f"split_{kind}.json").read_bytes()
        ):
            add("LCB-panel", row["question_content"])


def corpus():
    for domain in ("MATH", "Omni-MATH", "APPS", "TACO"):
        if domain == "MATH":
            files = [
                path(domain, f"data/{s}-00000-of-00001.parquet")
                for s in ("train", "test")
            ]
        elif domain == "TACO":
            files = sorted((SOURCES / domain / "ALL").glob("*.parquet"))
            assert len(files) == 10
        elif domain == "APPS":
            files = [path(domain, f"{s}.jsonl") for s in ("train", "test")]
        else:
            files = [path(domain, "test.jsonl")]
        for p in files:
            split = p.name.split("-")[0].split(".")[0]
            for i, r in enumerate(
                records(p, ["question", "url"] if domain == "TACO" else None)
            ):
                text = (
                    r["problem"] if domain in ("MATH", "Omni-MATH") else r["question"]
                )
                idx = str(r["id"]) if domain == "APPS" else str(i)
                yield domain, split, p.name, idx, text, canonical_url(r.get("url"))


def near(texts):
    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "join"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                str(Path(__file__).with_name("recognition_join.cpp")),
                "-o",
                str(program),
            ],
            check=True,
        )
        with tempfile.TemporaryFile() as stream:
            for t in texts:
                stream.write((t + "\n").encode())
            stream.seek(0)
            proc = subprocess.Popen(
                [str(program)], stdin=stream, stdout=subprocess.PIPE, text=True
            )
            for line in proc.stdout:
                yield tuple(map(int, line.split()))
            if proc.wait() != 0:
                raise RuntimeError("incomplete Jaccard join")


def main(export_dev=False):
    os.umask(0o077)
    REG.mkdir(exist_ok=True)
    sources = verify_all()
    assert sources == json.loads((PRIVATE / "sources.json").read_bytes())
    checked = check_mirror()
    print("mirror", checked, flush=True)
    ids, hist, urls, prior, rows = {}, defaultdict(set), {}, Counter(), []
    edges = []

    def add(name, text, uid=None, old=True):
        t = norm(text)
        if not t:
            if old:
                return
            raise ValueError("missing question")
        idx = ids.setdefault(t, len(ids))
        if old:
            hist[idx].add(name)
            prior[name] += 1
        if uid:
            prev = urls.setdefault(uid, idx)
            if prev != idx:
                edges.append((prev, idx))
        return idx

    historical(add)
    old_math = {
        r["id"]: r["question"]
        for r in json.loads((NEW / "math/development.json").read_bytes())
    }
    old_apps = {
        r["id"][5:]: r["question_content"]
        for r in json.loads((NEW / "apps/panel.json").read_bytes())
    }
    for d, s, f, i, q, url in corpus():
        x = add("", q, url, False)
        panel = old_math if d == "MATH" else old_apps if d == "APPS" else {}
        dev = s == "train" and i in panel
        if dev:
            assert norm(panel[i]) == norm(q)
            hist[x].add(d + "-dev")
        rows.append(dict(domain=d, split=s, file=f, index=i, node=x, dev=dev))
    assert sum(r["dev"] for r in rows) == 1440
    print(
        "distinct texts", len(ids), "prior", prior, "url edges", len(edges), flush=True
    )
    parent = list(range(len(ids)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    for a, b in edges:
        join(a, b)
    matched = 0
    for a, b in near(ids):
        join(a, b)
        matched += 1
    history = defaultdict(set)
    for i, h in hist.items():
        history[root(i)].update(h)
    names = {}
    for t, i in ids.items():
        g = root(i)
        h = hx(t)
        names[g] = min(names.get(g, h), h)
    memberships = defaultdict(set)
    for r in rows:
        group = root(r["node"])
        memberships[group].add(r["domain"] + "-" + r["split"])
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    for r in rows:
        g = root(r["node"])
        groups[g].append(r)
        r.update(
            group=names[g], prior=sorted(history[g]), membership=sorted(memberships[g])
        )
        c = counts[r["domain"] + "-" + r["split"]]
        c["raw"] += 1
        c["history"] += bool(r["prior"])
        c["cross_split"] += len(memberships[g]) > 1
        c["previous_dev"] += r["dev"]
    for g, group in groups.items():
        for name in memberships[g]:
            counts[name]["groups"] += 1
            counts[name]["unseen_groups"] += not history[g]
    index = REG / "map.json"
    encoded = json.dumps(rows, separators=(",", ":")) + "\n"
    if export_dev:
        # Export only historical public-list stems with no benchmark membership.
        existing = json.loads((REG / "aggregate.json").read_bytes())
        assert index.read_bytes() == encoded.encode()
        assert existing["registry"] == sha256_file(index)
        assert existing["near_edges"] == matched and existing["sources"] == hx(sources)
        dev = {
            hx(t): names[root(i)]
            for t, i in ids.items()
            if history[root(i)] == {"GenSelect"} and not memberships.get(root(i))
        }
        dst = REG / "public-dev-groups.json"
        blob = json.dumps(dev, sort_keys=True) + "\n"
        if dst.exists():
            assert dst.read_text() == blob
        else:
            with dst.open("x") as f:
                f.write(blob)
        print("public-only groups", len(set(dev.values())), sha256_file(dst))
        return
    index.write_text(encoded)
    result = dict(
        mirror=checked,
        sources=hx(sources),
        registry=sha256_file(index),
        normalization="NFKC casefold unicode minus no whitespace, character 6-gram Jaccard >= 0.80",
        counts=counts,
        historical_records=prior,
        distinct_texts=len(ids),
        url_edges=len(edges),
        near_edges=matched,
        graph_groups=len(names),
    )
    print(result, flush=True)
    (REG / "aggregate.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--public-diagnostic"]):
        raise SystemExit("optional --public-diagnostic only")
    main(export_dev=bool(sys.argv[1:]))
