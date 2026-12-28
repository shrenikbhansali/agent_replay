"""Set up a new checkout and inspect the review inputs without making model calls."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

import ar
import isolated
import pipeline
import prompt_files

ROOT = ar.ROOT
REPO = ROOT.parent
CONFIG = ROOT / "config.toml"


def select(path, suffixes, *, checkin=False):
    """Accept explicit files only. Copy external check-in selections into ignored storage."""
    if path.is_symlink() or not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError(f"Expected a regular file of type {suffixes}: {path}")
    path = path.resolve()
    if path.is_relative_to(REPO):
        return path.relative_to(REPO).as_posix()
    if not checkin:
        raise ValueError(f"Keep the current manuscript and evidence inside the repository: {path}")
    data = path.read_bytes()
    local = ROOT / "local" / "checkin" / isolated.digest(data) / path.name
    if not local.resolve().is_relative_to(ROOT):
        raise ValueError("Local import directory escapes autoresearch/")
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.exists():
        if local.read_bytes() != data:
            raise ValueError(f"Local copy changed: {local}")
    else:
        with local.open("xb") as out:
            out.write(data)
    return local.relative_to(REPO).as_posix()


def inspect_inputs(config):
    if config["run_scope"] != "review_only" or config["experiments_enabled"]:
        raise ValueError("Use review-only settings for the port")
    if "autoresearch/PLANNING_CONTEXT.md" not in config["strategy"]["results"]:
        raise ValueError("Keep autoresearch/PLANNING_CONTEXT.md in strategy.results")
    with tempfile.TemporaryDirectory(prefix="ar-port-") as temp:
        base = Path(temp)
        prompt_files.preview(base / "prompts", config)
        snapshot = base / "inputs"
        files = pipeline.build_snapshot(REPO, ROOT, config, snapshot)
        seen = set()
        for name, record in files.items():
            if name == "submission.pdf" or name.startswith("history/"):
                if record["sha256"] in seen:
                    raise ValueError(f"Duplicate manuscript PDF bytes: {name}")
                seen.add(record["sha256"])
                info = subprocess.check_output(["pdfinfo", str(snapshot / name)], text=True)
                pages = re.search(r"(?m)^Pages:\s+(\d+)", info)
                print(name, (pages[1] if pages else "?"), "pages", "<-", record["source"])
            else:
                print(name, "<-", record["source"])
        print(
            "Each blind reviewer gets 1 PDF. Each history reviewer gets",
            len(seen),
            "PDFs.",
        )
        print(
            "Strategist gets",
            len(files),
            "files plus 4 anonymous reports after validation.",
        )
        print("Strategist literature search:", config["strategy"]["web_search"])


def initialize(args):
    if CONFIG.exists():
        raise ValueError("config.toml already exists. Edit it in place and run port.py check.")
    paper = select(args.paper, [".pdf"])
    drafts = [select(p, [".pdf"], checkin=True) for p in args.draft]
    feedback = [select(p, [".md", ".txt", ".pdf", ".tsv"], checkin=True) for p in args.feedback]
    evidence = [select(p, [".csv", ".tsv", ".txt", ".md", ".json"]) for p in args.evidence]
    values = {
        "title": args.title,
        "source": select(args.source, [".tex", ".md", ".typ"]) if args.source else "",
        "pdf": paper,
        "pdf_sha256": isolated.digest((REPO / paper).read_bytes()),
        "previous_pdfs": drafts,
        "optional_feedback": feedback,
        "results": ["autoresearch/PLANNING_CONTEXT.md", *evidence],
        "verification": select(args.verification, [".md", ".txt"]),
        "web_search": args.search,
    }
    template = (ROOT / "config.example.toml").read_text()
    lines = []
    for line in template.splitlines():
        key = line.partition(" = ")[0]
        if key in values:
            line = f"{key} = " + json.dumps(values[key], ensure_ascii=False, indent=2)
        lines.append(line)
    text = "\n".join(lines) + "\n"
    inspect_inputs(tomllib.loads(text))
    with CONFIG.open("x") as out:
        out.write(text)
    print(
        "Created autoresearch/config.toml. Check the title, PDF, input list and planning context."
    )


def check(args):
    inspect_inputs(ar.config())
    if args.inputs_only:
        return
    for cmd in ("bwrap", "git", "pdftotext", "pdfinfo", "claude", "codex"):
        if not shutil.which(cmd):
            raise ValueError(f"Missing {cmd}")
    if Path(pipeline.git(REPO, "rev-parse", "--show-toplevel")).resolve() != REPO:
        raise ValueError("Install autoresearch/ at the Git repository root")
    print("Git revision:", pipeline.git(REPO, "rev-parse", "--short", "HEAD"))
    isolated.check_versions()
    print(
        "Review CLI versions match. Run the mock tests for isolation and check logins separately."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    init = commands.add_parser(
        "init", help="Create config.toml once. Paths are relative to the shell."
    )
    init.add_argument("--title", required=True)
    init.add_argument("--paper", required=True, type=Path, help="Current submission PDF")
    init.add_argument(
        "--source",
        type=Path,
        help="Optional manuscript source (never sent to reviewers)",
    )
    init.add_argument(
        "--draft", action="append", required=True, type=Path, help="Repeat oldest first"
    )
    init.add_argument(
        "--feedback",
        action="append",
        default=[],
        type=Path,
        help="Repeat per check-in note",
    )
    init.add_argument(
        "--evidence",
        action="append",
        default=[],
        type=Path,
        help="Repeat per scored table or definition",
    )
    init.add_argument("--verification", type=Path, default=ROOT / "VERIFICATION.md")
    init.add_argument("--search", choices=["live", "disabled"], default="live")
    init.set_defaults(run=initialize)
    verify = commands.add_parser("check", help="Rebuild input views in a temporary directory")
    verify.add_argument(
        "--inputs-only", action="store_true", help="Skip Git and CLI version checks"
    )
    verify.set_defaults(run=check)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
