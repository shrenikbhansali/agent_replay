"""Prepare a single anonymous, self-contained manuscript for human-supervised review.

Offline. Never sends data to a service. Run on a PDF from make.sh review.
"""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "branch": (
        "6f7c1fcc8bebe4031fa3edfb906d83e7226a66a446fa92eee5aeff6dd6f050a3",
        "f2f271ea0141155fa4e7fcba1ac8d5a167181d58c3a441017e6effffafb4216a",
        29,
    ),
    "matching": (
        "711403db1d3f47b17cc48929cffa47ae5b9e6b6c0d9d3df161fe1176d88797ad",
        "464fbf22e3521d09e7dfebe3f5528475a57bedb69d2df07ba80907a9d91f398e",
        21,
    ),
    "training": (
        "515c3b659915140a6cbbbc979849615dfe20c05d567a62a34d65d339d958cc05",
        "e03ab8805504d7011655606050c1cc401b7e35e84dc5f23e813cb5c696b0b5c4",
        35,
    ),
    "ranking": (
        "9c64ba07b3141c43441312789f1cc762998da22b6fc2592e072896b216468589",
        "34b394be0845d7992a925f1b907a188119a1fa0ca6a24fc3a91d5c48702dd433",
        23,
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def render(source, output, original=None):
    os.umask(0o077)
    output.mkdir(exist_ok=False, parents=True)
    pdf = source.read_bytes()
    (output / "paper.pdf").write_bytes(pdf)
    subprocess.run(
        [
            "pdftoppm",
            "-jpeg",
            "-jpegopt",
            "quality=87",
            "-r",
            "135",
            "-f",
            "1",
            "-l",
            "8",
            "paper.pdf",
            "p",
        ],
        check=True,
        cwd=output,
    )
    subprocess.run(
        ["pdftotext", "-enc", "UTF-8", "-raw", "paper.pdf", "raw.txt"],
        check=True,
        cwd=output,
    )
    pages = (output / "raw.txt").read_text().split("\f")
    assert not pages[-1].strip()
    pages = pages[:-1]
    assert "Anonymous ACL submission" in pages[0]
    text = (
        (HERE / "REQUEST.md").read_text()
        + "\n"
        + "\n".join(
            f"\n[[page {k} of {len(pages)}]]\n{p}" for k, p in enumerate(pages, 1)
        )
    )
    (output / "submission.txt").write_text(text)
    assert len(list(output.glob("p-*.jpg"))) == 8
    got = (digest(pdf), digest(text.encode()), len(pages))
    if original:
        assert got == DIGESTS[original], (got, DIGESTS[original])
    print(got)


def message(folder, request, *, expected_images=8):
    """Stream one user message with the rendered pages and extracted text."""
    images = sorted(folder.glob("p-*.jpg"))
    assert len(images) == expected_images
    blocks = [
        dict(
            type="image",
            source=dict(
                type="base64",
                media_type="image/jpeg",
                data=base64.b64encode(p.read_bytes()).decode("ascii"),
            ),
        )
        for p in images
    ]
    blocks.append(dict(type="text", text=(folder / request).read_text()))
    print(
        json.dumps(
            dict(type="user", message=dict(role="user", content=blocks)),
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        file=sys.stdout,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_subparsers(dest="action", required=True)
    rp = opts.add_parser("render")
    rp.add_argument("source", type=Path)
    rp.add_argument("output", type=Path)
    rp.add_argument("--original", choices=DIGESTS)
    mp = opts.add_parser("message")
    mp.add_argument("folder", type=Path)
    mp.add_argument("--request", default="submission.txt")
    args = parser.parse_args()
    if args.action == "render":
        render(args.source, args.output, args.original)
    else:
        message(args.folder, args.request)
