"""Build only from an explicit release list. No claim ledger, local job paths or review text."""

from pathlib import Path
import zipfile, hashlib, re

base = Path(__file__).resolve().parent
files = {}


def add(p, b):
    assert p not in files and not p.startswith("/") and ".." not in Path(p).parts
    if not p.endswith((".pdf", ".npz")):
        assert not re.search(
            rb"/storage/ice|/home/hice|sbhansali|agent_replay|/Users/|@gatech.edu",
            b,
            re.I,
        ), p
    files[p] = b


for pat in [
    "supplement/*.npz",
    "supplement/*.py",
    "supplement/*.md",
    "supplement/*.json",
    "supplement/chain/*",
    "tables/*.tex",
    "tables/statistics.json",
    "figures/*.pdf",
    "*.tex",
    "sources.bib",
    "make.sh",
]:
    for f in sorted(base.glob(pat)):
        if f.is_file():
            add(str(f.relative_to(base)), f.read_bytes())
for name, source in [
    ("program", "branch/supplement"),
    ("lists", "branch/lists"),
    ("chain", "relay/workflow"),
]:
    with zipfile.ZipFile(base.parent / (source + ".zip")) as z:
        for key in z.namelist():
            add("methods/" + name + "/" + key, z.read(key))


def sums(names):
    return "".join(
        f"{hashlib.sha256(files[p]).hexdigest()}  {p}\n" for p in sorted(names)
    ).encode()


add("TABLES", sums(p for p in files if p.startswith("tables/")))
add("SHA256SUMS", sums(files))
with zipfile.ZipFile(base / "analysis.zip", "w") as out:
    for name, b in sorted(files.items()):
        out.writestr(zipfile.ZipInfo(name), b, zipfile.ZIP_DEFLATED)
print(len(files), "files")
