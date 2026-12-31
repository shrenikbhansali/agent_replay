"""Check the common review packet, responses and decoding paragraph. No provider calls."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = json.loads((HERE / "manifest.json").read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def source(file):
    if file.startswith("reviews/v4/hidden/"):
        data = (ROOT / file).read_bytes()
    else:
        data = subprocess.check_output(
            ["git", "show", f"{MANIFEST['source_commit']}:{file}"], cwd=ROOT
        )
    assert digest(data) == MANIFEST["common_files"][file]
    text = data.decode()
    if file.endswith("/V4_RECOGNITION_D0.md"):
        text = text.split("## What should change in the paper?")[0]
    if file.endswith("/PRIOR_ART.md"):
        text = text.split("## What the released bank")[0]
    return text.strip()


def verify_reviews():
    role, request, *docs = MANIFEST["common_files"]
    assert digest(source(role).encode()) == MANIFEST["system"]
    body = source(request) + "\n\n"
    body += "\n\n".join(f"--- {file} ---\n{source(file)}" for file in docs)
    body += "\n\nEnd of evidence. Address the four questions at the start.\n"
    for agent, item in MANIFEST["inputs"].items():
        assert item["text"] == digest(body.encode())
        assert item["images"] == digest(b"")
        assert (
            digest((HERE / f"{agent}.md").read_bytes()) == item["response_file_sha256"]
        )
    print("Two reviews verified, common text SHA-256", digest(body.encode()))


def verify_decoding():
    path = ROOT / "results/v4/decode_exchange"
    quality = [
        json.loads(x.read_bytes())["counts"]["all"]
        for x in sorted((path / "quality").glob("*_opp_3s.json"))
    ]
    controls = [
        json.loads(x.read_bytes())["matched"]["both"]["exchange"]
        for x in sorted((path / "specificity").glob("*_sym_3s.json"))
    ]
    assert len(quality) == len(controls) == 6
    assert sum(x["free"]["unequal"] for x in quality) == 7002
    assert sum(x["proposal"]["exact_change"] for x in quality) == 6905
    assert sum(x["after"]["exact_change"] for x in quality) == 357
    assert sum(x["delta"]["total"] for x in controls) == 2221
    assert sum(x["first"] for x in controls) == 2196
    assert sum(x["other"] for x in controls) == 2202
    print("Decoding and matched control counts verified")


if __name__ == "__main__":
    verify_reviews()
    verify_decoding()
