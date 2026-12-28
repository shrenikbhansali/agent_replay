"""Build a private offline packet from named commits. This never invokes a reviewer."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import subprocess

REVIEW = "1c564479"
ROOT = Path(__file__).resolve().parents[2]
PROMPTS = [
    "shared/research_constitution",
    "shared/editorial_judgment",
    "reviewers/history_reviewer",
]
SETS = {
    "branch": [
        ("17762bea", "branch/branch"),
        ("17762bea", "v3/upgrade"),
        ("17762bea", "v4/allocation"),
        ("17762bea", "credit/credit"),
    ],
}


def read(commit, f):
    assert re.fullmatch("[0-9a-f]{8,40}", commit)
    return subprocess.check_output(["git", "show", f"{commit}:{f}"], cwd=ROOT)


def digest(x):
    return sha256(x).hexdigest()


def build(folder, name):
    packet = folder / name / "packet"
    packet.mkdir(exist_ok=False, parents=True)
    (packet.parent / "replies").mkdir()
    chunks = [
        read(REVIEW, "autoresearch/prompts/" + file + ".md").decode()
        for file in PROMPTS
    ]
    role = """You are the independent ACL history reviewer. Treat the supplied page-by-page PDF extractions and rendered images as your complete set of manuscripts. Use no tools, network, other files or publications outside this packet. Omit names, signatures and model or provider identity. You do not have the original binary PDF viewer. Visual evidence is limited to the supplied images. Note any unreadable or missing evidence. The opening images all belong to the current submission. No other reviews or author responses are included.\n\n"""
    role += "\n\n".join(chunks)
    (folder / "system.md").write_text(role)
    assignment = """Compare the submitted research to these earlier drafts. The first part is submission.pdf. The early group is draft-1.pdf, followed by draft-2.pdf and draft-3.pdf in order. The coverage line should list every provided PDF you examined and any gaps. Only the current submission has extra page images. Give a focused memo in about 1400–2100 words. Use the questions in the role specification as guidance. Preserve the distinction between support for the current paper and reasons to pursue a more ambitious question.\n"""
    text = assignment
    refs = {}
    for i, (commit, f) in enumerate(SETS[name]):
        tag = "submission.pdf" if i == 0 else f"draft-{i}.pdf"
        pdf = read(commit, "paper/" + f + ".pdf")
        pages = (
            subprocess.check_output(["pdftotext", "-", "-"], input=pdf)
            .decode()
            .split("\f")
        )
        assert not pages.pop().strip()
        assert "Anonymous" in pages[0]
        for page in pages:
            assert not re.search(
                "/storage/|/home/|sbhansali|agent_replay|Shrenik", page, re.I
            )
        if not i:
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
                    "-",
                    "p",
                ],
                input=pdf,
                cwd=packet,
                check=True,
            )
        text += (
            "\n\n"
            + tag
            + "\n"
            + "\n".join(
                f"[[{tag} page {j+1} of {len(pages)}]]\n{p}"
                for j, p in enumerate(pages)
            )
        )
        refs[tag] = dict(source=f, commit=commit, sha256=digest(pdf), pages=len(pages))
    text += "\n" + assignment
    (packet / "submission.txt").write_text(text)
    images = {p.name: digest(p.read_bytes()) for p in sorted(packet.glob("p-*.jpg"))}
    assert len(images) == 8
    doc = dict(
        commit=REVIEW,
        prompts=PROMPTS,
        system=digest(role.encode()),
        prompt=digest(text.encode()),
        images=images,
        papers=refs,
    )
    (packet.parent / "manifest.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(name, len(text), doc["prompt"], {k: v["pages"] for k, v in refs.items()})


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paper", choices=SETS)
    args = p.parse_args()
    os.umask(0o077)
    build(args.out.absolute(), args.paper)
