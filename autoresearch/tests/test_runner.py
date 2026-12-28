"""Use disposable copies so tests never write into real rounds."""

import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def lab(tmp_path):
    for name in ("ar.py", "prompt_files.py"):
        shutil.copy(ROOT / name, tmp_path)
    shutil.copy(ROOT / "config.example.toml", tmp_path / "config.toml")
    return tmp_path


def run(lab, *args, check=True):
    return subprocess.run(
        [sys.executable, str(lab / "ar.py"), *args],
        cwd=lab.parent,
        capture_output=True,
        text=True,
        check=check,
    )


def test_status(lab):
    assert json.loads(run(lab, "status", "1").stdout) == {
        "round": 1,
        "stage": None,
        "status": "not_started",
    }
    assert not (lab / "rounds").exists()
    state = lab / "rounds/round-001/state.json"
    state.parent.mkdir(parents=True)
    state.write_text('{"round": 1, "status": "waiting", "stage": "gate"}')
    assert json.loads(run(lab, "status", "1").stdout) == json.loads(state.read_text())
    state.write_text("broken")
    assert run(lab, "status", "1", check=False).returncode
    assert state.read_text() == "broken"
    assert run(lab, "status", "0", check=False).returncode


def preview_path(lab):
    return Path(run(lab, "prompts", "1").stdout.strip())


def test_prompt_contract(lab):
    source = shutil.copytree(ROOT / "prompts", lab / "prompts")
    path = preview_path(lab)
    assert path.parent == lab / "rounds/round-001/prompts_used"
    assert json.loads(run(lab, "status", "1").stdout)["status"] == "not_started"
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["kind"] == "preview"
    replace = {"acl_reviewer", "history_reviewer", "strategist", "auditor"}
    extend = {"writer", "experimenter", "orchestrator"}
    assert set(manifest["roles"]) == replace | extend
    for role, info in manifest["roles"].items():
        assert info["mode"] == ("extend" if role in extend else "replace")
        parts = info["sources"]
        assert parts[0] == "shared/research_constitution.md"
        assert ("shared/research_goals.md" in parts) == (role != "acl_reviewer")
        assert Path(parts[-1]).name == f"{role}.md"
        expected = "\n\n".join((source / p).read_text().rstrip() for p in parts) + "\n"
        body = (path / f"{role}.md").read_bytes()
        assert body == expected.encode()
        assert hashlib.sha256(body).hexdigest() == info["sha256"]


def test_shared_cluster_is_private_to_internal_roles(lab):
    shutil.copytree(ROOT / "prompts", lab / "prompts")
    path = preview_path(lab)
    for role in json.loads((path / "manifest.json").read_text())["roles"]:
        body = " ".join((path / f"{role}.md").read_text().split())
        if role == "acl_reviewer":
            assert all(term not in body for term in ("H100", "H200", "Slurm", "Shared Slurm cluster"))
        else:
            assert "NVIDIA H100 (80 GB)" in body
            assert "NVIDIA H200 (141 GB)" in body
            assert "Assume no GPU is reserved for us" in body


def test_editing_editorial_judgment_only_changes_the_three_editorial_roles(lab):
    source = shutil.copytree(ROOT / "prompts", lab / "prompts")
    first = preview_path(lab)
    component = "shared/editorial_judgment.md"
    (source / component).write_text("A different editorial question.")
    second = preview_path(lab)
    assert first != second
    roles = json.loads((second / "manifest.json").read_text())["roles"]
    for role, info in roles.items():
        expected = role in {"history_reviewer", "strategist", "writer"}
        assert (component in info["sources"]) == expected
        changed = (first / f"{role}.md").read_bytes() != (second / f"{role}.md").read_bytes()
        assert changed == expected


def test_four_review_inputs(lab):
    shutil.copytree(ROOT / "prompts", lab / "prompts")
    config = tomllib.loads((lab / "config.toml").read_text())
    manifest = json.loads((preview_path(lab) / "manifest.json").read_text())
    reviews = manifest["reviews"]
    assert len(reviews) == 4
    current = [config["paper"]["pdf"]]
    previous = config["history"]["previous_pdfs"]
    assert previous and all(name.endswith(".pdf") for name in previous)
    assert config["effort"]["orchestrator"] == config["effort"]["experimenter"] == "xhigh"
    assert config["audit"]["effort"] == config["audit"]["fallback_effort"] == "xhigh"
    assert manifest["strategist"]["anonymous_reports"]
    assert manifest["strategist"]["web_search"] == "live"
    assert not config["prewrite_approval"]
    for family, model in (("claude", "claude-opus-5-5"), ("gpt", "gpt-6.3-astra")):
        for role, files in (("acl_reviewer", current), ("history_reviewer", current + previous)):
            assert reviews[f"{family}/{role}"] == {
                "prompt": f"{role}.md",
                "inputs": files,
                "model": model,
                "effort": "xhigh",
            }
    assert set(manifest["strategist"]["requires"]) == set(reviews)
    assert manifest["strategist"]["model"] == config["models"]["writer"] == "gpt-6.3-astra"
    assert manifest["strategist"]["effort"] == config["effort"]["writer"] == "xhigh"


def test_standalone_reviewer_never_receives_internal_goals(lab):
    source = shutil.copytree(ROOT / "prompts", lab / "prompts")
    first = preview_path(lab)
    body = (first / "acl_reviewer.md").read_text()
    for phrase in (
        "spotlight",
        "oral-level",
        "outstanding/best paper",
        "research loop",
        "prior draft",
        "strategist",
        "history_reviewer",
        "integrity report",
        "thesis.md",
        "ledger.md",
    ):
        assert phrase not in body.lower()
    for field in ("SOUNDNESS: X", "EXCITEMENT: X", "OVERALL: X", "CONFIDENCE: N"):
        assert field in body
    (source / "shared/research_goals.md").write_text("Secret project context.")
    second = preview_path(lab)
    assert (second / "acl_reviewer.md").read_text() == body
    assert "Secret project context." in (second / "history_reviewer.md").read_text()


def test_bad_history_inputs(lab):
    shutil.copytree(ROOT / "prompts", lab / "prompts")
    config = lab / "config.toml"
    original = config.read_text()
    data = tomllib.loads(original)
    for invalid in (data["strategy"]["verification"], data["paper"]["pdf"]):
        config.write_text(original.replace(data["history"]["previous_pdfs"][0], invalid))
        assert run(lab, "prompts", "1", check=False).returncode
    assert not (lab / "rounds").exists()


def test_edits_preserve_previous_preview(lab):
    source = shutil.copytree(ROOT / "prompts", lab / "prompts")
    first = preview_path(lab)
    assert preview_path(lab) == first
    role = source / "reviewers/history_reviewer.md"
    original = (first / "history_reviewer.md").read_bytes()
    role.write_text(role.read_text() + "\nPI edit.\n")
    second = preview_path(lab)
    assert second != first
    assert (first / "history_reviewer.md").read_bytes() == original
    assert (second / "history_reviewer.md").read_text().endswith("PI edit.\n")
    assert (second / "acl_reviewer.md").read_bytes() == (first / "acl_reviewer.md").read_bytes()
    (second / "history_reviewer.md").write_text("unexpected change")
    assert run(lab, "prompts", "1", check=False).returncode
    assert (second / "history_reviewer.md").read_text() == "unexpected change"
    role.write_text("  \n")
    assert "empty prompt" in run(lab, "prompts", "1", check=False).stderr
    role.unlink()
    assert run(lab, "prompts", "1", check=False).returncode
