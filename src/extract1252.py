"""Stage only the released evaluation files. Never execute code in a download."""
from pathlib import Path
import os
import json
import hashlib
import collections
import shutil
import tarfile
import subprocess
import sys

from bxproof import ROOT, load, sha
from trace499 import hx

DATA = ROOT/".bench/ac1252"
KG = "ab6325c9b5749f2f3509a1f64299bfa30396e6b0"
WK = "cffb423077756d04c1bac5bcd45167c86903fbcb"
ZIP = "242900cf8e4b92e56c2a44c79749fa71cedb41d0233a694c8baa2f83c73edd36"
ARCHIVE = "755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881"
LINK = "https://drive.usercontent.google.com/download?id=1YM3ZK-yyUflnUKWNuduVZxGdwEnQr77c&export=download&confirm=t"
N = dict(kaggle=185, wiki=1536)
FILES = ("test.jsonl", "test.tables.jsonl", "test.db")


def acquire(path, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix+".partial")
        subprocess.run(["curl", "-fsSL", "--max-time", "180", "--retry", "2", "--max-filesize",
                        "950000000", "-o", str(tmp), url], check=True)
        os.replace(tmp, path)


def repos(download=False):
    out = {}
    for slug, rev in [("Chia-Hsuan-Lee/KaggleDBQA", KG), ("salesforce/WikiSQL", WK)]:
        tag = slug.split("/")[-1]
        idx = DATA/(tag+".tree.json")
        if download:
            acquire(idx, f"https://api.github.com/repos/{slug}/git/trees/{rev}?recursive=1")
        tree = load(idx)
        assert tree["sha"] == rev and not tree["truncated"]
        for obj in tree["tree"]:
            name = obj["path"]
            if rev == KG and name.startswith("examples/") and name.endswith("_test.json"):
                assert Path(name).parent == Path("examples")
            elif rev != WK or name != "data.tar.bz2":
                continue
            path = DATA/name
            if download:
                acquire(path, f"https://raw.githubusercontent.com/{slug}/{rev}/{name}")
            size = path.stat().st_size
            assert size == obj["size"] and hashlib.sha1(b"blob %d\0"%size+path.read_bytes()).hexdigest() == obj["sha"]
            out[name] = sha(path)
    assert len(out) == 9 and out["data.tar.bz2"] == ARCHIVE
    path = DATA/"databases.download"
    if download:
        acquire(path, LINK)
    assert sha(path) == ZIP
    out["databases.download"] = ZIP
    return out


def extract():
    assert not os.environ.get("SLURM_JOB_GPUS")
    repos()
    wanted = set(FILES)
    with tarfile.open(DATA/"data.tar.bz2", "r|bz2") as data:
        for row in data:
            name = Path(row.name).name
            if name not in wanted:
                continue
            assert row.name in ("data/"+name, "./data/"+name)
            assert row.isfile() and 0 < row.size < 500_000_000
            target = DATA/name
            if target.exists():
                assert target.stat().st_size == row.size
                h = hashlib.sha256()
                with data.extractfile(row) as f:
                    while block := f.read(1 << 20):
                        h.update(block)
                assert h.hexdigest() == sha(target)
            else:
                with data.extractfile(row) as src, target.open("xb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
            print(name, row.size, sha(target), flush=True)
            wanted.remove(name)
    assert not wanted


def wiki():
    with (DATA/"test.jsonl").open() as f:
        data = [json.loads(r) for r in f]
    lookup = collections.defaultdict(list)
    for i, row in enumerate(data):
        lookup[row["table_id"]].append(i)
    selected = sorted(lookup, key=lambda j: hx([1252, "table", j]))[:N["wiki"]]
    indices = [min(lookup[j], key=lambda i: hx([1252, "item", i])) for j in selected]
    assert len(set(indices)) == N["wiki"]
    table = {}
    wanted = set(selected)
    with (DATA/"test.tables.jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            if obj["id"] in wanted:
                assert obj["id"] not in table
                table[obj["id"]] = obj
    assert set(table) == wanted
    return [(i, data[i], table[data[i]["table_id"]]) for i in indices], [len(data), len(lookup)]


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "obtain":
        repos(True)
    else:
        assert sys.argv[1] == "stage"
        extract()
        sample, counts = wiki()
        print("prespecified sample", len(sample), counts, hx([i for i, _, _ in sample]))
        print("operators", collections.Counter(c[1] for _, r, _ in sample for c in r["sql"]["conds"]))
        print("storage types", collections.Counter(t for _, _, z in sample for t in z["types"]))
        print("repeated conditions", sum(len({c[0] for c in r["sql"]["conds"]}) != len(r["sql"]["conds"])
                                         for _, r, _ in sample))
