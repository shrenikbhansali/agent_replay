"""Verify pinned source bytes, without parsing records. Run in the enrollment job only."""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from . import ROOT, NEW

SPEC = ROOT / "prereg/v4_collection.json"
PRIVATE = NEW / "recognition-2/restricted"
SOURCES = PRIVATE / "sources"
KNOWN = {
    ("MATH", "data/train-00000-of-00001.parquet"): NEW / "math/train.parquet",
    ("APPS", "train.jsonl"): NEW / "apps/train.jsonl",
}


def path(dataset, member):
    return KNOWN.get((dataset, member), SOURCES / dataset / member)


def check(file, meta):
    if file.stat().st_size != meta["bytes"]:
        raise ValueError(f"size mismatch for {file.name}")
    h = hashlib.sha256()
    git = hashlib.sha1(f"blob {meta['bytes']}\0".encode())
    with file.open("rb") as stream:
        for buf in iter(lambda: stream.read(8 << 20), b""):
            h.update(buf)
            if "git_blob" in meta:
                git.update(buf)
    if (
        meta.get("sha256", h.hexdigest()) != h.hexdigest()
        or meta.get("git_blob", git.hexdigest()) != git.hexdigest()
    ):
        raise ValueError(f"hash mismatch for {file.name}")
    return h.hexdigest()


def verify_all(fetch=False):
    data = json.loads(SPEC.read_bytes())
    anchor = json.loads((ROOT / "prereg/v4_recognition.json").read_bytes())
    if hashlib.sha256(SPEC.read_bytes()).hexdigest() != anchor["source_sha256"]:
        raise ValueError("changed source manifest")

    def get(item):
        key, name, spec, meta = item
        target = path(key, name)
        if not target.is_file() and fetch:
            target.parent.mkdir(parents=True, exist_ok=True)
            local = target.with_name(target.name + ".partial")
            url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{name}"
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "800",
                    "--retry",
                    "3",
                    "-o",
                    str(local),
                    url,
                ],
                check=True,
            )
            check(local, meta)
            os.replace(local, target)
        digest = check(target, meta)
        print("verified", key, name, meta["bytes"], flush=True)
        return f"{key}/{name}", digest

    items = [
        (k, f, ds, m)
        for k, ds in (
            data["sources"]
            | json.loads((ROOT / "prereg/v4_recognition_overlap.json").read_bytes())
        ).items()
        for f, m in ds["files"].items()
    ]
    with ThreadPoolExecutor(3) as pool:
        return dict(pool.map(get, items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    os.umask(0o077)
    checked = verify_all(ap.parse_args().fetch)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE / "sources.json").write_text(
        json.dumps(checked, sort_keys=True, indent=2) + "\n"
    )
