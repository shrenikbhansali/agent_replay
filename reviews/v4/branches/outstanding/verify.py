"""Rebuild the common packet and verify that each adviser saw only its own prior answer."""

from hashlib import sha256
from pathlib import Path
import json
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCES = [
    "paper/extensions/training/opening.tex",
    "paper/branch/evidence.tex",
    "paper/extensions/training/numbers.tex",
    "paper/extensions/training/use.tex",
    "paper/extensions/training/lists.tex",
    "paper/extensions/training/discussion.tex",
    "results/v4/pairing-probe/README.md",
    "results/v4/late-choices/README.md",
    "prereg/v4_split_complement.md",
    "results/v4/split-credit/README.md",
]


def digest(s):
    return sha256(s.encode()).hexdigest()


def historical(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT).decode()


def packet(ref, provider):
    assert provider in ("claude", "codex")
    role = (HERE / "ROLE.md").read_text().strip()
    request = (HERE / "REQUEST.md").read_text().strip()
    files = {p: historical(ref, p) for p in SOURCES}
    common = (
        request
        + "\n\n"
        + "\n\n".join(f"--- {p} ---\n{v.strip()}" for p, v in files.items())
    )
    prior = historical(ref, f"reviews/v4/branches/{provider}.md")
    body = (
        common
        + "\n\n--- Your own previous review ---\n"
        + prior.strip()
        + "\n\nEnd of evidence. Now answer the four questions at the beginning.\n"
    )
    return (
        role,
        body,
        dict(
            system=digest(role),
            common=digest(common),
            common_files={p: digest(v) for p, v in files.items()},
        ),
        dict(prior=digest(prior), text=digest(body), images=digest("")),
    )


if __name__ == "__main__":
    d = json.loads((HERE / "manifest.json").read_text())
    for k in ("claude", "codex"):
        _, body, info, inp = packet(d["source_commit"], k)
        payload = body
        if k == "claude":
            block = dict(type="text", text=body)
            msg = dict(type="user", message=dict(role="user", content=[block]))
            payload = json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n"
        assert digest(payload) == d["inputs"][k]["stdin"]
        assert all(d[field] == v for field, v in info.items())
        assert all(d["inputs"][k][field] == v for field, v in inp.items())
        assert d["inputs"][k]["response_file_sha256"] == digest(
            (HERE / f"{k}.md").read_text()
        )
    print(
        "Verified both role instructions, shared evidence, own prior memos and follow-up responses."
    )
