"""Selectively restore absent model shards into this worktree, with pinned hashes."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
archive = root.parent / "research"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(item):
    name, meta = item
    target = out / name
    assert target.resolve().is_relative_to(out)
    if not target.exists():
        old = archive / "models" / key / name
        if old.is_file() and old.stat().st_size == meta["bytes"] and digest(old) == meta["sha256"]:
            shutil.copyfile(old, target)
        else:
            tmp = target.with_suffix(".incomplete")
            url = "https://huggingface.co/{}/resolve/{}/{}".format(spec["repo"], spec["revision"], name)
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "2400",
                    "--continue-at",
                    "-",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=True,
            )
            assert tmp.stat().st_size == meta["bytes"] and digest(tmp) == meta["sha256"], name
            tmp.replace(target)
            print("download verified", name, meta["bytes"], flush=True)
            return
    assert target.stat().st_size == meta["bytes"] and digest(target) == meta["sha256"]
    print("local verified", name, flush=True)


if __name__ == "__main__":
    key = sys.argv[1]
    assert key in ("q314", "q257", "q2514")
    out = root / "models" / key
    assert out.resolve().is_relative_to(root)
    out.mkdir(exist_ok=True)
    spec = json.loads((root / "env" / (key + ".json")).read_text())
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(install, spec["files"].items()))
    print(key, spec["revision"], "complete")
