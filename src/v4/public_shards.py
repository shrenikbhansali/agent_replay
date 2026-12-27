"""Resolve and verify the public OpenMathReasoning GenSelect split, never other splits."""

from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import time
from tiebench import load_json, save_json, sha256_file
from . import NEW, ORAL, REPORT

CORPUS = "nvidia/OpenMathReasoning"
REV = "d3d08664755704f422af97d43a7ff0ded4bd95df"
MANIFEST = REPORT / "gs" / "release.json"
OLD = (0, 7, 13)


def member(i):
    assert i in range(14)
    return f"genselect-{i:05d}-of-00014.parquet"


def path(i):
    return (ORAL if i in OLD else NEW) / "openmath_genselect" / member(i)


def pin():
    import requests

    response = requests.get(
        f"https://huggingface.co/api/datasets/{CORPUS}/tree/{REV}/data",
        params={"recursive": "true", "expand": "false"},
        timeout=25,
    )
    response.raise_for_status()
    entries = {
        Path(v["path"]).name: dict(size=v["size"], digest=v["lfs"]["oid"])
        for v in response.json()
        if v["path"].startswith("data/genselect-") and v["path"].endswith(".parquet")
    }
    assert set(entries) == {member(i) for i in range(14)}
    for i in OLD:
        assert sha256_file(path(i)) == entries[member(i)]["digest"]
    meta = dict(dataset=CORPUS, revision=REV, split="genselect", files=entries, archived=list(OLD))
    if MANIFEST.exists():
        assert load_json(MANIFEST) == meta
    else:
        save_json(MANIFEST, meta)
    print("verified original shards", OLD, "total bytes", sum(v["size"] for v in entries.values()))


def check(i, fetch=False):
    manifest = load_json(MANIFEST)
    assert (manifest["revision"], manifest["dataset"]) == (REV, CORPUS)
    data = manifest["files"][member(i)]
    p = path(i)
    if fetch and not p.exists():
        import requests

        assert i not in OLD
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".partial")
        for attempt in range(3):
            try:
                url = f"https://huggingface.co/datasets/{CORPUS}/resolve/{REV}/data/{member(i)}"
                with requests.get(url, stream=True, timeout=(15, 100)) as req:
                    if req.status_code != 200:
                        raise RuntimeError(f"HTTP {req.status_code} on shard {i}")
                    with tmp.open("wb") as f:
                        for chunk in req.iter_content(1024 * 1024):
                            f.write(chunk)
                assert tmp.stat().st_size == data["size"] and sha256_file(tmp) == data["digest"]
                tmp.replace(p)
                break
            except (requests.RequestException, RuntimeError, AssertionError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Download failed for shard {i}, {type(exc).__name__}") from None
                time.sleep(2**attempt)
    assert p.stat().st_size == data["size"] and sha256_file(p) == data["digest"]
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pin", "fetch", "verify"))
    args = parser.parse_args()
    if args.mode == "pin":
        pin()
    else:
        with ThreadPoolExecutor(2) as executor:
            for f in executor.map(lambda i: check(i, args.mode == "fetch"), range(14)):
                print("verified", f.name, flush=True)
