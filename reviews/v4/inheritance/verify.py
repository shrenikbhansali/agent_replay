"""Verify the two independent direction reviews offline, without calling a provider."""

from hashlib import sha256
from pathlib import Path
import json
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(s):
    return sha256(s.encode()).hexdigest()


def check():
    doc = json.loads((HERE / "manifest.json").read_text())
    req = (HERE / "REQUEST.md").read_text()
    assert digest((HERE / "ROLE.md").read_text().strip()) == doc["system"]
    assert digest(req) == doc["request"]
    body = req + "\n## Evidence documents\n"
    for key, checksum in doc["sources"].items():
        part = subprocess.check_output(
            ["git", "show", doc["commit"] + ":" + key], cwd=ROOT
        ).decode()
        assert digest(part) == checksum
        body += "\n### " + key + "\n\n" + part
    body += "\n" + req[req.index("## Your task") :]
    for k in ("claude", "codex"):
        info = doc["inputs"][k]
        assert digest(body) == info["text"]
        if k == "claude":
            msg = dict(
                type="user",
                message=dict(role="user", content=[dict(type="text", text=body)]),
            )
            payload = json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n"
        else:
            payload = body
        assert digest(payload) == info["stdin"]
        assert digest((HERE / (k + ".md")).read_text()) == info["response"]
    print(
        "Verified the same role, evidence and question for both direction reviews and both saved answers."
    )


if __name__ == "__main__":
    check()
