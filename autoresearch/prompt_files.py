"""Assemble project-owned prompt text without contacting a model."""

import hashlib
import json
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "prompts"
REVIEWERS = ("acl_reviewer", "history_reviewer")
REPLACE = (*REVIEWERS, "strategist", "auditor")
EXTEND = ("writer", "experimenter", "orchestrator")


def assemble(role: str) -> tuple[bytes, list[str]]:
    """A model identity is deliberately never an input."""
    if role not in (*REPLACE, *EXTEND):
        raise ValueError(f"unknown role {role}")
    parts = ["shared/research_constitution.md"]
    # The standalone reviewer must never learn about the loop or its goals.
    if role != "acl_reviewer":
        parts.append("shared/research_goals.md")
    if role in ("history_reviewer", "strategist", "writer"):
        parts.append("shared/editorial_judgment.md")
    folder = "reviewers/" if role in REVIEWERS else ""
    parts.append(f"{folder}{role}.md")
    chunks = []
    for name in parts:
        body = (SOURCE / name).read_text(encoding="utf-8").rstrip()
        if not body:
            raise ValueError(f"empty prompt component {name}")
        chunks.append(body)
    return ("\n\n".join(chunks) + "\n").encode(), parts


def preview(directory: Path, config: dict, *, expected: str | None = None) -> Path:
    """Keep each distinct PI preview. Never replace earlier provenance."""
    files = {}
    roles = {}
    for role in (*REPLACE, *EXTEND):
        body, parts = assemble(role)
        files[f"{role}.md"] = body
        roles[role] = {
            "mode": "replace" if role in REPLACE else "extend",
            "sources": parts,
            "sha256": hashlib.sha256(body).hexdigest(),
        }
    current = [config["paper"]["pdf"]]
    previous = config["history"]["previous_pdfs"]
    search = config["strategy"].get("web_search", "disabled")
    if search not in ("live", "disabled"):
        raise ValueError("strategy.web_search must be live or disabled")
    if not previous or any(Path(p).suffix.lower() != ".pdf" for p in current + previous):
        raise ValueError("reviews require current and earlier PDF manuscripts only")
    if len(set(current + previous)) != len(current + previous):
        raise ValueError("duplicate manuscript in review configuration")
    # This manifest is for the operator. Reviewers must never receive it.
    reviews = {}
    for family in ("claude", "gpt"):
        for role in REVIEWERS:
            reviews[f"{family}/{role}"] = {
                "prompt": f"{role}.md",
                "model": config["models"][family],
                "effort": config["effort"][role][family],
                "inputs": current if role == "acl_reviewer" else current + previous,
            }
    manifest = {
        "kind": "preview",
        "roles": roles,
        "reviews": reviews,
        "strategist": {
            "model": config["models"]["strategist"],
            "effort": config["effort"]["strategist"],
            "web_search": search,
            "requires": list(reviews),
            "anonymous_reports": True,
        },
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    digest = hashlib.sha256(files["manifest.json"]).hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"preview-{digest}"
    if expected is not None and target.name != expected:
        raise ValueError("prompt drift since round start")
    if target.exists():
        for name, content in files.items():
            if (target / name).read_bytes() != content:
                raise ValueError(f"preview changed on disk, inspect {target / name}")
    else:
        with tempfile.TemporaryDirectory(dir=directory, prefix=".assembling-") as tmp:
            for name, content in files.items():
                (Path(tmp) / name).write_bytes(content)
            Path(tmp).rename(target)
    return target
