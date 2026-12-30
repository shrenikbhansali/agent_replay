"""Restore only the public shards listed in notes/cleanup_batch6.json on ICE."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def restore(key):
    directory = ROOT.parent / "research" / "models" / key
    if (
        directory.is_symlink()
        or directory.resolve() != (ROOT / "models" / key).resolve()
    ):
        raise ValueError("expected the shared ICE models directory")
    info = json.loads((ROOT / "env" / f"{key}.json").read_bytes())
    items = json.loads((ROOT / "notes/cleanup_batch6.json").read_bytes())
    for item in items:
        if item["key"] != key:
            continue
        name = item["file"]
        meta = info["files"][name]
        if (
            Path(name).name != name
            or info["revision"] != item["revision"]
            or any(meta[k] != item[k] for k in ("sha256", "bytes"))
        ):
            raise ValueError("inconsistent batch 6 receipt")
        dest = directory / name
        url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{name}"
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            path = dest if dest.is_file() else Path(scratch) / name
            if not path.exists():
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "4",
                        "--connect-timeout",
                        "30",
                        "--max-time",
                        "2400",
                        "-o",
                        str(path),
                        url,
                    ],
                    check=True,
                )
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if path.stat().st_size != meta["bytes"] or digest != meta["sha256"]:
                raise ValueError(name)
            if path != dest:
                os.link(path, dest)
        print("verified", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["olmo13s", "olmo13d"])
    restore(p.parse_args().model)
