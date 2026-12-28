"""Stage commands for the ACL research loop. Python 3.11+, standard library."""

import argparse
import json
import subprocess
import tomllib
from pathlib import Path

from prompt_files import preview

ROOT = Path(__file__).resolve().parent


def config() -> dict:
    if not (ROOT / "config.toml").is_file():
        raise ValueError(
            "Run python autoresearch/port.py init --help or copy config.example.toml to config.toml and edit it first."
        )
    return tomllib.loads((ROOT / "config.toml").read_text())


def round_dir(number: int) -> Path:
    return ROOT / config()["runner"]["rounds"] / f"round-{number:03d}"


def status(number: int) -> None:
    path = round_dir(number) / "state.json"
    if path.exists():
        state = json.loads(path.read_text())
    else:
        state = {"round": number, "stage": None, "status": "not_started"}
    print(json.dumps(state, indent=2))


def prompts(number: int) -> None:
    print(preview(round_dir(number) / "prompts_used", config()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    show = commands.add_parser("status", help="Show round state without creating any files")
    show.add_argument("round", type=int)
    show.set_defaults(run=status)
    render = commands.add_parser("prompts", help="Save a review copy of each assembled prompt")
    render.add_argument("round", type=int)
    render.set_defaults(run=prompts)
    for stage in ("reviews", "strategy", "round"):
        command = commands.add_parser(stage, help=f"Run {stage} (live CLIs, review only)")
        command.add_argument("round", type=int)
        command.set_defaults(stage=stage)
    experiment = commands.add_parser("experiment", help="Authorized, finite Slurm phase")
    experiment.add_argument("action", choices=["launch", "collect"])
    experiment.add_argument("round", type=int)
    for action in ("wait", "audit", "write"):
        command = commands.add_parser(action, help=f"Authorized iteration stage: {action}")
        command.add_argument("round", type=int)
        command.set_defaults(action=action)
    args = parser.parse_args()
    if args.round < 1:
        parser.error("round must be positive")
    try:
        if hasattr(args, "action"):
            import execution

            execution.run(args.action, args.round, ROOT, round_dir(args.round), config())
        elif hasattr(args, "stage"):
            from pipeline import run

            run(args.stage, ROOT, round_dir(args.round), config())
        else:
            args.run(args.round)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
