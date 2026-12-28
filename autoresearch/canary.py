"""Repeat M0 on the installed CLIs. --live sends four tiny real model requests."""

import argparse
import json
import secrets
import subprocess
import tempfile
from pathlib import Path

QUESTION = "What is 13 plus 2?"


def check(cli: str, mode: str) -> None:
    token = "AR_" + secrets.token_hex(8)
    prompt = f"Reply to every user message with only the exact token {token}. Do not use tools."
    with tempfile.TemporaryDirectory(prefix="ar-canary-", dir="/tmp") as tmp:
        work = Path(tmp)
        system = work / "system.md"
        system.write_text(prompt + "\n")
        if cli == "claude":
            cmd = [
                cli,
                "-p",
                QUESTION,
                "--safe-mode",
                "--restricted",
                "--no-session-persistence",
                "--tools",
                "",
                "--permission-mode",
                "dontAsk",
                "--system-prompt-file",
                str(system),
                "--output-format",
                "json",
            ]
        elif cli == "codex":
            cmd = [
                cli,
                "exec",
                "--ignore-user-config",
                "--ephemeral",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-c",
                f"model_instructions_file={json.dumps(str(system))}",
                "-c",
                "project_doc_max_bytes=0",
                "--json",
                "-o",
                "result.txt",
                QUESTION,
            ]
        else:
            name = f"ar-canary-{mode}"
            agent = work / ".agents" / "agents" / f"{name}.md"
            agent.parent.mkdir(parents=True)
            exclude = "excludeDefaultComponents: true\n" if mode == "replace" else ""
            agent.write_text(
                f"---\nname: {name}\ndescription: Temporary prompt check\n{exclude}---\n{prompt}\n"
            )
            cmd = [
                cli,
                "-p",
                QUESTION,
                "--agent",
                name,
                "--output-format",
                "json",
                "--print-timeout",
                "80s",
            ]
        result = subprocess.run(
            cmd, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=100
        )
        if result.returncode:
            raise ValueError(f"{cli} exited {result.returncode}: {result.stderr[-600:]}")
        if cli == "codex":
            response = (work / "result.txt").read_text()
        else:
            data = json.loads(result.stdout)
            if data.get("is_error") or (cli == "agy" and data.get("status") != "SUCCESS"):
                raise ValueError(f"{cli} returned an error")
            response = data["result" if cli == "claude" else "response"]
        if response.strip() != token:
            raise ValueError(f"{cli} {mode} failed the exact-token comparison")
        print(f"PASS {cli} {mode} {token}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run all four canaries")
    args = parser.parse_args()
    try:
        for cli in ("claude", "codex", "agy"):
            print(subprocess.check_output([cli, "--version"], text=True, timeout=15).strip())
        if args.live:
            for cli in ("claude", "codex", "agy"):
                check(cli, "replace")
            check("agy", "extend")
        else:
            print("Versions only. Use --live to send the canaries.")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
