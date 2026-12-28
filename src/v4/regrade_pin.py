"""Install pinned tokenizer data and verify the score model's temporary shards.

Do not load Python from a model repository. Only passive model data are used.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha1, sha256
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile

from . import ROOT, NEW

SOURCE = "internlm/internlm2-20b-reward"
REVISION = "e04e90623c3b4115496ee764d2a74db99e6c4a2f"
MODEL = ROOT / "env" / "intern20.json"
LOCAL = NEW / "independent" / "reference"
PLAN = ROOT / "prereg/v4_blind_transfer.md"
STUDY = "236500b38a2e747508801b32c446562f23f83628db87f4a1f58de85fddefd359"
TOKEN = (
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "model.safetensors.index.json",
)


def sha(p):
    h = sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, path):
    url = f"https://huggingface.co/{SOURCE}/resolve/{REVISION}/{name}"
    assert Path(name).name == name and not path.exists()
    subprocess.run(
        [
            "curl",
            "--retry",
            "4",
            "--connect-timeout",
            "30",
            "--max-time",
            "720",
            "-fsSL",
            url,
            "-o",
            str(path),
        ],
        check=True,
    )


def install():
    from urllib.request import urlopen

    assert sha(PLAN) == STUDY
    LOCAL.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/models/{SOURCE}/revision/{REVISION}?blobs=true"
    meta = json.loads(urlopen(url, timeout=25).read())
    assert meta["sha"] == REVISION and meta["id"] == SOURCE
    found = {x["rfilename"]: x for x in meta["siblings"]}
    files = {}
    for k in TOKEN:
        path = LOCAL / k
        if not path.is_file():
            fetch(k, path)
        actual = sha(path)
        entry = found[k]
        n = path.stat().st_size
        assert n == entry["size"]
        if "lfs" in entry:
            assert actual == entry["lfs"]["sha256"]
        else:
            # Git blob fingerprint supplied in the public manifest.
            assert (
                sha1(f"blob {n}\0".encode() + path.read_bytes()).hexdigest()
                == entry["blobId"]
            )
        files[k] = dict(bytes=n, sha256=actual)
    weights = json.loads((LOCAL / TOKEN[-1]).read_bytes())["weight_map"]
    keys = sorted(set(weights.values()))
    assert keys == [f"model-{i:05d}-of-00020.safetensors" for i in range(1, 21)]
    assert len(weights) == 48 * 7 + 3
    for k in keys:
        v = found[k]["lfs"]
        files[k] = dict(bytes=v["size"], sha256=v["sha256"])
    record = dict(repo=SOURCE, revision=REVISION, files=files)
    if not MODEL.exists():
        MODEL.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    assert json.loads(MODEL.read_text()) == record
    print(len(keys), sum(files[k]["bytes"] for k in keys), sha(MODEL))


def inputs():
    assert sha(PLAN) == STUDY
    info = json.loads(MODEL.read_bytes())
    assert info["repo"] == SOURCE and info["revision"] == REVISION
    for k in TOKEN:
        assert sha(LOCAL / k) == info["files"][k]["sha256"]
    return info["files"]


@contextmanager
def shards():
    assert os.environ.get("SLURM_JOB_ID")
    files = inputs()
    keys = sorted(k for k in files if k.endswith(".safetensors"))
    assert len(keys) == 20
    with tempfile.TemporaryDirectory(prefix="v4-regrade-") as tmp:
        path = Path(tmp)
        need = sum(files[k]["bytes"] for k in keys)
        assert shutil.disk_usage(tmp).free > need + (4 << 30)

        def one(k):
            f = path / k
            fetch(k, f)
            assert (
                f.stat().st_size == files[k]["bytes"] and sha(f) == files[k]["sha256"]
            )
            print("verified", k, flush=True)
            return f

        with ThreadPoolExecutor(max_workers=4) as pool:
            yield list(pool.map(one, keys))


if __name__ == "__main__":
    install()
