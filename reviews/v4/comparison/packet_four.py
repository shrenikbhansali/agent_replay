"""Build two offline four-paper comparisons. No model calls or network."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from packet import DIGESTS, digest  # noqa: E402

LABELS = {"A": "ranking", "B": "branch", "C": "matching", "D": "training"}
ORDERS = {"codex": "ABCD", "claude": "DCBA"}


def paper_bytes(key):
    if key in ("branch", "matching"):
        with ZipFile(HERE.parent / "submissions.zip") as z:
            return z.read(f"{key}/paper.pdf")
    return (HERE.parent / "extensions" / key / "anonymous.pdf").read_bytes()


def build(dest):
    os.umask(0o077)
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {"papers": {}, "inputs": {}}
    text, images = {}, {}
    role = (HERE / "ROLE.md").read_text().strip()
    request = (HERE / "REQUEST.md").read_text().strip()
    manifest["system"] = digest(role.encode())
    for label, key in LABELS.items():
        pdf = paper_bytes(key)
        pages = (
            subprocess.check_output(
                ["pdftotext", "-enc", "UTF-8", "-raw", "-", "-"], input=pdf
            )
            .decode()
            .split("\f")
        )
        assert not pages.pop().strip() and "Anonymous ACL submission" in pages[0]
        body = "\n".join(
            f"\n[[page {i} of {len(pages)}]]\n{p}" for i, p in enumerate(pages, 1)
        )
        single_request = (HERE.parent / "REQUEST.md").read_text() + "\n" + body
        assert (digest(pdf), digest(single_request.encode()), len(pages)) == DIGESTS[
            key
        ]
        text[label] = body.replace("[[page ", f"[[manuscript {label}, page ")
        assert not any(
            s in body for s in ["/storage/", "/home/", "sbhansali", "agent_replay"]
        )
        subprocess.run(
            [
                "pdftoppm",
                "-jpeg",
                "-jpegopt",
                "quality=76",
                "-scale-to",
                "1000",
                "-f",
                "1",
                "-l",
                "8",
                "-",
                str(dest / label),
            ],
            input=pdf,
            check=True,
        )
        images[label] = sorted(dest.glob(label + "-*.jpg"))
        assert len(images[label]) == 8
        manifest["papers"][label] = dict(
            key=key,
            pages=len(pages),
            pdf=digest(pdf),
            main_images=digest(b"".join(p.read_bytes() for p in images[label])),
        )
    for provider, order in ORDERS.items():
        assert sorted(order) == sorted(LABELS)
        folder = dest / provider
        folder.mkdir()
        info = "Manuscript order for both images and text is " + ", ".join(order) + ". "
        info += "There are eight consecutive page images for each manuscript, 32 images total."
        body = [request, info]
        pos = 0
        all_images = hashlib.sha256()
        for label in order:
            body.extend(
                [
                    f"--- BEGIN MANUSCRIPT {label} ---",
                    text[label],
                    f"--- END MANUSCRIPT {label} ---",
                ]
            )
            for image in images[label]:
                pos += 1
                os.link(image, folder / f"p-{pos:02}.jpg")
                all_images.update(image.read_bytes())
        body.extend([info, request])
        final = "\n\n".join(body)
        (folder / "request.txt").write_text(final)
        manifest["inputs"][provider] = dict(
            order=order, images=all_images.hexdigest(), text=digest(final.encode())
        )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    build(parser.parse_args().dest)
