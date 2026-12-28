"""Isolated, pinned Gemma 4 environment for one judge input or inference job."""

import argparse


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("enroll", "run"))
    p.add_argument("task", choices=("gpqa", "ifeval"), nargs="?")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    from .plus_generate import runtime

    with runtime("gemma412"):
        if args.action == "enroll":
            from .committee_data import enroll

            assert args.task is None
            enroll("gemma412", args.check)
        else:
            from .committee_score import work

            assert args.task and not args.check
            work("gemma412", args.task)
