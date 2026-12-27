"""Download explicitly listed public snapshots. Verify bytes before promoting files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

PINS = Path(__file__).resolve().with_name("releases.json")
SIGNATURE = "ec75f38c5bcc2cfc149d9b8da9a98ba8a09636264cbc1a5c1078629be04c47ec"


def manifest():
    data = PINS.read_bytes()
    if hashlib.sha256(data).hexdigest() != SIGNATURE:
        raise ValueError("Use the pinned manifest")
    return json.loads(data)


def content(path, entry):
    if not path.is_file():
        return False
    compressed = path.name == entry["file"] + ".gz"
    h = hashlib.sha256()
    n = 0
    with (gzip.open if compressed else open)(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
            n += len(block)
    return n == entry["bytes"] and h.hexdigest() == entry["sha256"]


def local(cache, entry):
    file = cache / entry["file"]
    if not file.exists() and entry["file"].endswith(".jsonl") and Path(str(file) + ".gz").is_file():
        return Path(str(file) + ".gz")
    return file


def get(cache, entry, download=False):
    p = local(cache, entry)
    if p.exists():
        if not content(p, entry):
            raise ValueError(f"File integrity check failed for {p}")
        return p
    if not download:
        raise FileNotFoundError(p)
    url = entry["url"]
    if (
        not url.startswith(
            (
                "https://huggingface.co/datasets/",
                "https://media.githubusercontent.com/media/openai/prm800k/",
            )
        )
        or "/" in entry["file"]
    ):
        raise ValueError(entry["file"])
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".part") as tmp:
        args = [
            "curl",
            "-q",
            "-fsSL",
            "--proto",
            "=https",
            "--max-time",
            "400",
            "--retry",
            "2",
            "-o",
            tmp.name,
            url,
        ]
        subprocess.run(args, check=True)
        stage = Path(tmp.name)
        if not content(stage, entry):
            raise ValueError(f"Incorrect download of {p.name}")
        p.hardlink_to(stage)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("banks", nargs="*", help="Manifest keys to fetch or verify. Default is all")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--verify", action="store_true", help="Offline mode")
    opts = parser.parse_args()
    all_files = manifest()
    files = [x for k in (dict.fromkeys(opts.banks) if opts.banks else all_files) for x in all_files[k]]
    print(f"{len(files)} files, {sum(z['bytes'] for z in files)/1e9:.3f} GB total", flush=True)

    def fetch(z):
        try:
            p = get(opts.cache, z, not opts.verify)
            print("checked", p.name, flush=True)
            return 0
        except (ValueError, OSError, subprocess.CalledProcessError) as e:
            print("failed", z["file"], str(e), flush=True)
            return 1

    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        bad = sum(pool.map(fetch, files))
    if bad:
        raise SystemExit(f"{bad} files unresolved")


if __name__ == "__main__":
    main()
