"""Exercise first use with an unrelated synthetic manuscript and an external checkin/."""

import hashlib
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def tiny_pdf(message):
    text = f"BT /F 16 Tf 20 150 Td ({message}) Tj ET\n"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        "/Resources << /Font << /F 5 0 R >> >> >>",
        f"<< /Length {len(text)} >>\nstream\n{text}endstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    body = "%PDF-1.4\n"
    offsets = []
    for n, obj in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{n} 0 obj\n{obj}\nendobj\n"
    index = len(body)
    body += "xref\n0 6\n0000000000 65535 f \n"
    body += "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    return (body + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{index}\n%%EOF\n").encode()


@pytest.fixture
def project(tmp_path):
    repo = tmp_path / "other"
    root = repo / "autoresearch"
    root.mkdir(parents=True)
    for item in [
        *ROOT.glob("*.py"),
        ROOT / "config.example.toml",
        ROOT / ".gitignore",
        ROOT / "LEDGER.md",
        ROOT / "THESIS.md",
        ROOT / "PLANNING_CONTEXT.md",
        ROOT / "VERIFICATION.md",
    ]:
        shutil.copy(item, root)
    shutil.copytree(ROOT / "prompts", root / "prompts")
    outside = tmp_path / "checkin"
    outside.mkdir()
    (outside / "old draft.pdf").write_bytes(tiny_pdf("First"))
    (outside / "advice.pdf").write_bytes(tiny_pdf("Earlier direction"))
    (outside / "ignore.md").write_text("Unselected file")
    (repo / "main.pdf").write_bytes(tiny_pdf("Final"))
    (repo / "main.tex").write_text("Source file")
    (repo / "scores.csv").write_text("metric,mean\naccuracy,0.8\n")

    def run(*args, check=True):
        return subprocess.run(
            [sys.executable, "autoresearch/port.py", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=check,
        )

    cmd = [
        "init",
        "--title",
        'Study "B"',
        "--source",
        "main.tex",
        "--paper",
        "main.pdf",
        "--draft",
        "../checkin/old draft.pdf",
    ]
    return run, cmd, root


def test_external_inputs_are_selected_and_pinned(project):
    run, cmd, root = project
    result = run(
        *cmd,
        "--feedback",
        "../checkin/advice.pdf",
        "--search",
        "disabled",
        "--evidence",
        "scores.csv",
    )
    config = root / "config.toml"
    data = tomllib.loads(config.read_text())
    assert data["paper"]["title"] == 'Study "B"'
    assert data["paper"]["pdf_sha256"] == hashlib.sha256(tiny_pdf("Final")).hexdigest()
    assert data["strategy"]["web_search"] == "disabled"
    assert data["strategy"]["results"][-1] == "scores.csv"
    assert "draft-01.pdf 1 pages" in result.stdout or "draft-01.pdf ? pages" in result.stdout
    assert "feedback/note-01.txt" in result.stdout
    assert sorted(p.name for p in (root / "local").rglob("*") if p.is_file()) == [
        "advice.pdf",
        "old draft.pdf",
    ]
    assert "already exists" in run(*cmd, check=False).stderr
    assert "2 PDFs" in run("check", "--inputs-only").stdout
    (root.parent / "main.pdf").write_bytes(tiny_pdf("Changed"))
    assert "differs" in run("check", "--inputs-only", check=False).stderr
    assert not (root / "rounds").exists()


def test_in_repo_files_are_referenced(project):
    run, cmd, root = project
    (root.parent / "earlier.pdf").write_bytes(tiny_pdf("Previous"))
    run(*cmd[:-1], "earlier.pdf")
    config = tomllib.loads((root / "config.toml").read_text())
    assert config["history"]["previous_pdfs"] == ["earlier.pdf"]
    assert config["strategy"]["optional_feedback"] == []
    assert not (root / "local").exists()


def test_reject_duplicate_bytes_and_unselected_types(project):
    run, cmd, root = project
    (root.parent / "copy.pdf").write_bytes(tiny_pdf("Final"))
    assert "Duplicate manuscript" in run(*cmd, "--draft", "copy.pdf", check=False).stderr
    assert run(*cmd, "--draft", "scores.csv", check=False).returncode
    assert run(*cmd, "--evidence", "../checkin/ignore.md", check=False).returncode
    assert not (root / "config.toml").exists()
