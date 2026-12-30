"""Send one frozen manuscript to one CLI with an ACL reviewer prompt.

By default only check the input and preview the invocation. --submit explicitly
requests a live review. No activity is scheduled, repeated or triggered later.
The two CLIs use their own authentication. No credentials belong in this folder.
"""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from packet import DIGESTS, HERE, digest, message


def prepare(packet, dest, name, prev=None, answer=None):
    pdf = (packet / "paper.pdf").read_bytes()
    body = (packet / "submission.txt").read_text(encoding="utf-8")
    expected = DIGESTS[name]
    if (digest(pdf), digest(body.encode()), body.count("[[page ")) != expected:
        raise ValueError("Frozen paper or request has changed")
    imgs = []
    for k in range(1, 9):
        path = packet / f"p-{k:02}.jpg"
        imgs.append(shutil.copyfile(path, dest / path.name))
    expected_images = {
        "training": "23ba3b8021c130c66af22827d5162dc95a1d74ff96d16d8de4b64a9540991c1f",
        "ranking": "42848c7c4cec389ca586be19dde926d9ac281c5b10066e8c53917f758bf971be",
        "branch": "4f815061ecd39d6a5be8454c592b56d7a1a5d705c0fda48cf81fa90aaf8751c7",
        "matching": "5f0ad4bb360eb65b2a045845fa16e0ad04328425c5d7dc12633e5cc9730d2d06",
    }
    if digest(b"".join(p.read_bytes() for p in imgs)) != expected_images[name]:
        raise ValueError("Frozen rendering has changed")
    if prev is not None:
        follow = (HERE / "FOLLOWUP.md").read_text()
        body = (
            follow
            + "\n## Prior review you wrote\n\n"
            + prev.read_text()
            + "\n\n"
            + answer.read_text()
            + "\n## Original submission as reviewed\n\n"
            + body
            + "\n\n"
            + follow
        )
    (dest / "request.txt").write_text(body, encoding="utf-8")
    prompt = (HERE / "REVIEWER.md").read_text(encoding="utf-8").strip()
    return prompt, body, imgs


def arguments(provider, cli, model, dest, inputs):
    prompt, body, imgs = inputs
    if provider == "claude":
        contents = StringIO()
        with redirect_stdout(contents):
            message(dest, "request.txt", expected_images=len(imgs))
        return [
            cli,
            "--print",
            "--no-session-persistence",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--system-prompt",
            prompt,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--model",
            model,
            "--effort",
            "high",
        ], contents.getvalue()
    path = dest / "system.md"
    path.write_text(prompt + "\n", encoding="utf-8")
    return [
        cli,
        "exec",
        "--ignore-user-config",
        "--skip-git-repo-check",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--strict-config",
        "--model",
        model,
        "-c",
        f"model_instructions_file={path}",
        "-c",
        'model_reasoning_effort="xhigh"',
        "-c",
        'web_search="disabled"',
        "--color",
        "never",
        "--json",
        "-o",
        "answer.md",
        *[v for img in imgs for v in ("-i", img.name)],
        "-",
    ], body


def claude_result(stream, expected):
    """A Claude Code stream includes other messages before the final answer."""
    started = False
    result = None
    for line in stream.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("type") == "system" and item.get("subtype") == "init":
            if item.get("model") != expected or item.get("tools") != []:
                raise ValueError("Unexpected model or enabled tools")
            started = True
        if item.get("type") == "result":
            if result is not None:
                raise ValueError("Multiple results")
            result = item
    if not started or not result or expected not in (result.get("modelUsage") or {}):
        raise ValueError("Claude model identity missing or different")
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=["claude", "codex"])
    parser.add_argument("paper", choices=DIGESTS)
    parser.add_argument("packet", type=Path)
    parser.add_argument(
        "--prior", type=Path, help="This reviewer's own review of this paper"
    )
    parser.add_argument("--reply", type=Path, help="Authors' reply for the discussion")
    parser.add_argument("--cli")
    parser.add_argument("--model")
    parser.add_argument("--submit", action="store_true", help="Send one review request")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.prior) != bool(args.reply):
        parser.error("Supply both --prior and --reply, or neither")
    if args.submit and (
        not args.out or args.out.exists() or not args.out.parent.is_dir()
    ):
        parser.error("Specify --out with an unused filename in an existing directory")
    provider = args.provider
    cli = args.cli or provider
    if os.path.sep in cli:
        cli = str(Path(cli).resolve(strict=True))
    model = args.model or (
        "claude-opus-5-5" if provider == "claude" else "gpt-6.3-astra"
    )
    if provider == "claude" and model != "claude-opus-5-5":
        parser.error("The Claude review protocol uses claude-opus-5-5 at high effort.")
    with tempfile.TemporaryDirectory(prefix="manuscript-") as tmp:
        folder = Path(tmp)
        inputs = prepare(args.packet, folder, args.paper, args.prior, args.reply)
        command, payload = arguments(provider, cli, model, folder, inputs)
        prompt, body, imgs = inputs
        print(provider, model, args.paper, len(imgs), "page images")
        print(
            "System instructions",
            digest(prompt.encode()),
            "request",
            digest(body.encode()),
        )
        if not args.submit:
            print("Offline check only. Nothing sent.")
            return
        trial = subprocess.run(
            command, input=payload.encode(), cwd=folder, capture_output=True
        )
        if trial.returncode:
            raise SystemExit(
                f"{provider} exited with status {trial.returncode}. "
                "Check CLI version, authentication and model access."
            )
        if provider == "claude":
            result = claude_result(trial.stdout, model)
            if result.get("is_error", True) or result.get("subtype") != "success":
                raise SystemExit("The model did not return a successful review")
            review = result["result"]
            print("Model usage", list(result.get("modelUsage", {})))
        else:
            review = (folder / "answer.md").read_text(encoding="utf-8")
        if not review.strip():
            raise SystemExit("Empty review")
        with args.out.open("x", encoding="utf-8") as f:
            f.write(review.strip() + "\n")
        print("Review", len(review.split()), "words")


if __name__ == "__main__":
    main()
