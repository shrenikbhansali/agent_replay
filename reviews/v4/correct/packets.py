"""Rebuild the manuscript-only packets offline. No model calls or network."""

import argparse
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VERSION = "32d4954ea09aa31d1e777e34f1231658c0317c84"
GROUPS = {
    "origins": {
        "R01": "earlier_151",
        "R02": "continual",
        "R03": "visitors",
        "R04": "skills",
        "R05": "agents",
        "R06": "handoff",
        "R07": "replay/replay",
        "R08": "verified/verified",
        "R09": "assistance/assistance",
        "R10": "selection/selection",
        "R11": "v2/selection",
        "R12": "v3/upgrade",
    },
    "parallel": {
        "P01": "main",
        "P02": "prior/counts/rare",
        "P03": "rare",
        "P04": "trace/trace",
        "P05": "implicit/implicit",
        "C": "every-ranking/matching",
        "P06": "matching/matching",
        "P07": "shuffle/shuffle",
        "A": "extensions/ranking",
    },
    "training": {
        "T01": "v4/allocation",
        "T02": "credit/credit",
        "B": "one-token/branch",
        "T03": "branch/branch",
        "T04": "calculation/working/working",
        "T05": "calculation/letters/letters",
        "T06": "calculation/shuffles/shuffles",
        "T07": "calculation/generations/generations",
        "T08": "calculation/anonymous",
        "T09": "calculation/calculation",
        "T10": "calculation/record",
        "T11": "relay/relay",
        "D": "extensions/training",
    },
}
SOURCES = {
    k: "paper/" + p + ".pdf" for group in GROUPS.values() for k, p in group.items()
}
SOURCES["E"] = "paper/correct/review.pdf"
# In the final full-paper comparison use the frozen anonymous copy of D.
FINAL = {
    "E": SOURCES["E"],
    "D": "reviews/v4/extensions/training/anonymous.pdf",
    "B": SOURCES["B"],
    "T11": SOURCES["T11"],
    "R12": SOURCES["R12"],
}


def pdf(path):
    return subprocess.check_output(["git", "show", f"{VERSION}:{path}"], cwd=ROOT)


def digest(b):
    return sha256(b).hexdigest()


def extract(label, source, whole):
    buf = pdf(source)
    pages = (
        subprocess.check_output(
            ["pdftotext", "-raw", "-enc", "UTF-8", "-", "-"], input=buf
        )
        .decode()
        .split("\f")
    )
    assert not pages.pop().strip() and len(pages) >= 8
    n = len(pages) if whole else 8
    text = "\n".join(
        f"[[{label}, page {i+1} of {len(pages)}]]\n{p.strip()}"
        for i, p in enumerate(pages[:n])
    )
    assert not re.search(
        r"/storage/|/home/|sbhansali|agent_replay|Shrenik", text, re.I
    ), label
    rec = dict(source=source, sha256=digest(buf), pages=len(pages), supplied=n)
    return text, rec


def create(dest, stage, providers=("codex", "claude")):
    role = (HERE / "ROLE.md").read_text().strip()
    final = stage == "historical"
    files = FINAL if final else {k: SOURCES[k] for k in [*GROUPS[stage], "E"]}
    req = (HERE / ("DECISION.md" if final else "SURVEY.md")).read_text().strip()
    pages, manifest = {}, {}
    for label, path in files.items():
        pages[label], manifest[label] = extract(label, path, final)
    for provider in providers:
        folder = dest / stage / provider
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "role.md").write_text(role + "\n")
        if final:
            # Keep the two head-to-head candidates adjacent, and reverse their order.
            order = (
                ["B", "R12", "T11", "D", "E"]
                if provider == "codex"
                else ["T11", "R12", "B", "E", "D"]
            )
            images = [x for x in order if x in ("D", "E")]
            bodies = [
                req,
                "The eight rendered main pages of "
                + images[0]
                + " precede the eight of "
                + images[1]
                + ". B is the earlier one-token version, R12 the solver-upgrade paper and T11 the distillation paper. D and E are the primary alternatives.",
            ]
            for group in GROUPS:
                note = HERE / (group + "-" + provider + ".md")
                if not note.exists():
                    note = dest / note.name
                bodies.extend(
                    [
                        "--- PRELIMINARY ARCHIVE MEMO " + group + " ---",
                        note.read_text(),
                        "--- END MEMO ---",
                    ]
                )
            for i, label in enumerate(images):
                path = folder / "render"
                path.mkdir()
                subprocess.run(
                    [
                        "pdftoppm",
                        "-jpeg",
                        "-jpegopt",
                        "quality=80",
                        "-scale-to",
                        "1080",
                        "-f",
                        "1",
                        "-l",
                        "8",
                        "-",
                        "page",
                    ],
                    cwd=path,
                    input=pdf(files[label]),
                    check=True,
                )
                pics = sorted(path.glob("page-*.jpg"))
                assert len(pics) == 8
                for j, p in enumerate(pics, 1):
                    shutil.move(p, folder / f"p-{i*8+j:02}.jpg")
                path.rmdir()
        else:
            ids = list(files)[:-1]
            order = ["E"] + (ids if provider == "codex" else ids[::-1])
            heads = {
                "origins": "Early continual learning and assistance papers through solver upgrades.",
                "parallel": "Related evaluation and preference papers, including the ranking alternatives. Treat distinct questions as separate papers.",
                "training": "Program and numerical training drafts. T08 is the earlier anonymous calculation paper, T09 its corrected reading copy, T10 an extended record. D is an expanded version of B. T03 is an alternate one-token draft.",
            }
            bodies = [
                req,
                heads[stage],
                "Manuscript IDs are for reference. They do not imply a ranking.",
            ]
        for key in order:
            bodies.extend([f"--- BEGIN {key} ---", pages[key], f"--- END {key} ---"])
        bodies.append(req)
        text = "\n\n".join(bodies)
        (folder / "request.txt").write_text(text)
        print(stage, provider, len(text), "chars", flush=True)
    (dest / stage / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stages", nargs="+", choices=[*GROUPS, "historical"])
    parser.add_argument("--provider", choices=["codex", "claude"])
    a = parser.parse_args()
    for stage in a.stages:
        create(a.directory, stage, [a.provider] if a.provider else ["codex", "claude"])
