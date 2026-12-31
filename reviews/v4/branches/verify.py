"""Reconstruct the shared text-only direction review and check both raw answers."""

from hashlib import sha256
from pathlib import Path
import subprocess
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = [
    "reviews/v4/branches/ROLE.md",
    "reviews/v4/branches/REQUEST.md",
    "notes/V4_CREDIT_NEXT.md",
    "results/v4/pairing-probe/README.md",
    "prereg/v4_logged_prefix.md",
    "paper/extensions/training/opening.tex",
    "paper/branch/evidence.tex",
    "paper/extensions/training/lists.tex",
    "paper/extensions/training/discussion.tex",
]


def h(t):
    return sha256(t.encode()).hexdigest()


def packet(commit):
    data = {}
    for key in SOURCES:
        if key.startswith("reviews/v4/branches/"):
            data[key] = (ROOT / key).read_text()
        else:
            data[key] = subprocess.check_output(
                ["git", "show", f"{commit}:{key}"], cwd=ROOT
            ).decode()
    digests = {k: h(v) for k, v in data.items()}
    k = SOURCES[2]
    data[k] = (
        data[k].split("## What the reviews")[0]
        + "## Development evidence\n\nOn 1,024"
        + data[k].split("On 1,024")[1]
    )
    body = (
        data[SOURCES[1]].strip()
        + "\n\n"
        + "\n\n".join("--- " + k + " ---\n" + data[k].strip() for k in SOURCES[2:])
        + "\n\nEnd of packet. Answer the four questions.\n"
    )
    return data[SOURCES[0]].strip(), body, digests


if __name__ == "__main__":
    m = json.loads((HERE / "manifest.json").read_bytes())
    role, body, files = packet(m["source_commit"])
    assert files == m["common_files"] and m["system"] == h(role)
    assert set(m["inputs"]) == {"claude", "codex"}
    for k, v in m["inputs"].items():
        assert v["text"] == h(body) and v["images"] == h("")
        assert v["response_file_sha256"] == h((HERE / f"{k}.md").read_text())
    print("Verified packet and responses", h(body))
