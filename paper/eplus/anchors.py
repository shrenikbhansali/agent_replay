"""Match the seven reading and review files to Git, the archive and the checkout."""

from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from subprocess import check_output
import csv, io, json

H = Path(__file__).resolve().parent
R = H.parents[1]
FILES = [
    (
        "f279c6c3180f26d294bc1e5da24eb5c36729844a",
        "paper/correct/review.pdf",
        "E-04-Corrected-Anonymous.pdf",
    ),
    (
        "f279c6c3180f26d294bc1e5da24eb5c36729844a",
        "paper/correct/correct.pdf",
        "E-03-Corrected.pdf",
    ),
    (
        "ba4d7bd663d2bd733b7e2c964b5dbec3ddc2d972",
        "paper/extensions/training.pdf",
        "D-PINNED-One-Token.pdf",
    ),
    (
        "7146129ffc3d250873ba6b95a15742eb6466d378",
        "paper/relay/relay.pdf",
        "08-Verified-distillation.pdf",
    ),
    (
        "cbb68a40debb91084580c50085ee7fb38fd38894",
        "paper/v2/selection.pdf",
        "02-What-Do-Agents-Learn-V2.pdf",
    ),
    (
        "8f78d3e623532cbb7fe53826dd3eb88e44a03bfe",
        "paper/v3/upgrade.pdf",
        "03-Who-Benefits-V3.pdf",
    ),
    (
        "915e9d44bfe383de9c3a05d609e062e11a950ec9",
        "paper/calculation/record.pdf",
        "07-Option-labels-record-02.pdf",
    ),
]
out = []
with ZipFile(R / "paper/archives/paper-1-iterations.zip") as z:
    prefix = "paper-1-iterations/"
    rows = list(
        csv.DictReader(io.StringIO(z.read(prefix + "manifest.csv").decode("utf-8-sig")))
    )
    for commit, path, filename in FILES:
        (row,) = [r for r in rows if Path(r["file"]).name == filename]
        raw = check_output(["git", "show", commit + ":" + path], cwd=R)
        assert raw == (R / path).read_bytes() == z.read(prefix + row["file"])
        assert sha256(raw).hexdigest() == row["sha256"]
        out.append(
            {k: row[k] for k in ("file", "pages", "sha256")}
            | dict(commit=commit, source=path)
        )
        print(path, row["sha256"][:12])
(H / "anchors.json").write_text(json.dumps(out, indent=2) + "\n")
