"""Publish a portable driver containing the exact training and parsing functions."""

import ast
import hashlib
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src/v4"


def parts(file, keys):
    src = (SRC / (file + ".py")).read_text()
    defs = {}
    for x in ast.parse(src).body:
        if isinstance(x, ast.FunctionDef):
            defs[x.name] = x
        if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name):
            defs[x.targets[0].id] = x
    return "\n\n".join(ast.get_source_segment(src, defs[k]) for k in keys)


def build():
    with ZipFile(HERE.parent / "calculation/supplement.zip") as f:
        core = f.read("fit_core.py").decode()
    assert parts("mode_engine", ["fit"]) in core
    extra = [
        "from fractions import Fraction\nimport re\nfrom types import SimpleNamespace\nfrom fit_core import hx",
        "d = SimpleNamespace(SIDES=('Linked','Independent'))",
        parts("path_values", ["RULE", "CONSIDER", "QUICK", "number", "display"]),
        parts("path_check", ["NUM", "numeric", "parse"]),
        parts("single_chain", ["coin"]),
        parts("logged_bank", ["schedule"]),
    ]
    files = {k: (HERE / k).read_bytes() for k in ("train_chain.py", "WORKFLOW.md")}
    files["protocol.py"] = ("\n\n".join(extra) + "\n").encode()
    files["fit_core.py"] = core.encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[k]).hexdigest()}  {k}\n" for k in sorted(files)
    ).encode()
    with TemporaryDirectory() as folder:
        for k, v in files.items():
            (Path(folder) / k).write_bytes(v)
        run([sys.executable, "train_chain.py", "--self-test"], cwd=folder, check=True)
        if "--records" in sys.argv:
            sys.path.insert(0, folder)
            audit()
    with ZipFile(HERE / "workflow.zip", "w") as archive:
        for k in sorted(files):
            archive.writestr(ZipInfo(k), files[k], compress_type=ZIP_DEFLATED)


def audit():
    """Internal validation only. Never package inputs or generations."""
    import gzip
    import json
    import train_chain as driver

    root = ROOT / "runs/v4"
    bank = root / "single_chain"
    report = ROOT / "results/v4"

    def load(p):
        with gzip.open(p, "rt") as f:
            return [json.loads(line) for line in f]

    questions = [
        {"id": r[0], "good": r[4]} for r in load(root / "checked_transfer/problems.gz")
    ]
    count = 0
    for who in ("o37", "qwen3"):
        for seed in (199001, 199002, 199003):
            for h in ("AB", "BA"):
                stem = f"{who}_{seed}_{h}"

                def read(label):
                    key = stem + "_" + label
                    (raw,) = load(bank / f"bank/{key}.gz")
                    ref = json.loads(
                        (report / f"single_chain/bank/{key}.json").read_text()
                    )
                    return raw, ref["plan"]

                first, firstplan = read("Middle")
                assert driver.schedule(first, seed, "Linked")[1] == firstplan["Linked"]
                folder = bank / "fits" / (stem + "_Middle")
                (saved,) = folder.glob("*.json.gz")
                output = load(saved)
                if len(output) == 1 and isinstance(output[0], list):
                    output = output[0]
                kept = driver.retained(questions, output, seed)
                last, plans = read("Last")
                assert [r["id"] for r, _, _ in kept] == [k for k, _, _ in last]
                for arm in driver.ARMS:
                    blocks = []
                    for (r, j, _), (i, x, y) in zip(
                        driver.student(kept, seed, arm), last, strict=True
                    ):
                        sides = [
                            driver.coin(stage, seed, i)
                            for stage in ("teacher", "fresh")
                        ]
                        assert i == r["id"]
                        view = x[sides.index(j)]
                        blocks.append([i, [view, view], y])
                    _, plan = driver.schedule(blocks, seed + 1000, "Linked")
                    if arm in plans:
                        assert plan == plans[arm]
                    else:
                        check = report / f"relay_channels/checks/{stem}_{arm}.json"
                        assert (
                            driver.engine.hx(plan)
                            == json.loads(check.read_text())["contract"]
                        )
                    count += 1
    print("Verified 12 source schedules, retention and", count, "student schedules.")


if __name__ == "__main__":
    build()
