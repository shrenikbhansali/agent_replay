"""Run one judgment call in a private, read-only view of its input files."""

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

VERSIONS = {"claude": "2.1.355 (Claude Code)", "codex": "codex-cli 0.177.4"}


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(content, dict):
        content = json.dumps(content, indent=2, sort_keys=True) + "\n"
    tmp.write_bytes(content if isinstance(content, bytes) else content.encode())
    tmp.replace(path)


def check_versions():
    for name, expected in VERSIONS.items():
        actual = subprocess.check_output([name, "--version"], text=True, timeout=20).strip()
        if actual != expected:
            raise ValueError(f"{actual}: repeat M0 canaries and update isolated.VERSIONS")


def sandbox(cli, work, prompt, output):
    binary = Path(shutil.which(cli) or cli).resolve(strict=True)
    # Only the CLI, OS dependencies, one login and this call's inputs are mounted.
    # No inherited home, /tmp, checkout, logs, sibling processes or GPU devices.
    cmd = [
        "bwrap",
        "--unshare-pid",
        "--unshare-ipc",
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/etc",
        "/etc",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/home",
        "--dir",
        "/home/user/.claude",
        "--dir",
        "/home/user/.codex",
        "--ro-bind",
        str(binary),
        f"/tools/bin/{cli}",
        "--ro-bind",
        str(work),
        "/work",
        "--chdir",
        "/work",
        "--ro-bind",
        str(prompt),
        "/system.md",
        "--bind",
        str(output),
        "/out",
    ]
    if cli == "codex":
        for name in (
            "bin/codex-code-mode-host",
            "bin/codex-exec-server",
            "codex-resources/bwrap",
            "codex-path/rg",
        ):
            path = binary.parent.parent / name
            if path.is_file():
                cmd += ["--ro-bind", str(path), f"/tools/{name}"]
        auth = ".codex/auth.json"
    else:
        auth = ".claude/.credentials.json"
    cred = Path.home() / auth
    if cred.is_file():
        cmd += ["--ro-bind", str(cred), f"/home/user/{auth}"]
    return cmd + ["--", f"/tools/bin/{cli}"]


def invoke(cli, spec, task, work, prompt, log, timeout, *, literature_search=False):
    output = work.parent / "out"
    output.mkdir(exist_ok=True)
    last = output / "answer.md"
    last.unlink(missing_ok=True)
    cmd = sandbox(cli, work, prompt, output)
    model, effort = spec["model"], spec["effort"]
    if cli == "claude":
        cmd += [
            "-p",
            "--model",
            model,
            "--effort",
            effort,
            "--safe-mode",
            "--restricted",
            "--no-session-persistence",
            "--system-prompt-file",
            "/system.md",
            "--permission-mode",
            "dontAsk",
            "--tools",
            "Read",
            "--allowedTools",
            "Read",
            "--output-format",
            "json",
            "--",
            task,
        ]
    else:
        cmd += [
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-m",
            model,
            "-c",
            f'model_reasoning_effort="{effort}"',
            "-c",
            'model_instructions_file="/system.md"',
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            'web_search="live"' if literature_search else 'web_search="disabled"',
            "--disable",
            "plugins",
            "--disable",
            "multi_agent",
            "--json",
            "-o",
            "/out/answer.md",
            task,
        ]
    env = {
        "HOME": "/home/user",
        "PATH": "/tools/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "SHELL": "/bin/bash",
        "USER": "user",
        "CUDA_VISIBLE_DEVICES": "",
    }
    record = {"started": now(), "command": cmd, "version": VERSIONS[cli]}
    if cli == "codex":
        record["web_search"] = "live" if literature_search else "disabled"
        record["search_events"] = 0
    save(log / "call.json", record)
    try:
        with (log / "stderr").open("wb") as err, (log / "stdout").open("wb") as out:
            result = subprocess.run(
                cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=env, timeout=timeout
            )
        record["exit_code"] = result.returncode
        if result.returncode:
            detail = (log / "stderr").read_text(errors="replace").strip()[-500:]
            raise ValueError(f"{cli} exited {result.returncode}: {detail}")
        if cli == "claude":
            data = json.loads((log / "stdout").read_text())
            record.update(
                cost_usd=data.get("total_cost_usd"),
                usage=data.get("usage"),
                model_usage=data.get("modelUsage"),
            )
            if data.get("is_error"):
                raise ValueError(str(data.get("result", "Claude error"))[:400])
            return data["result"]
        for line in (log / "stdout").read_text().splitlines():
            event = json.loads(line)
            if event.get("type") == "item.completed" and event["item"]["type"] == "web_search":
                record["search_events"] += 1
            if event.get("type") == "turn.completed":
                record["usage"] = event.get("usage")
            if event.get("type") == "turn.failed":
                raise ValueError(str(event.get("error"))[:400])
        return last.read_text()
    except subprocess.TimeoutExpired as exc:
        record.update(exit_code=None, timeout_seconds=timeout)
        raise ValueError(f"{cli} timed out after {timeout}s") from exc
    finally:
        record["finished"] = now()
        save(log / "call.json", record)
