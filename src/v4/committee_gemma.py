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
            from . import swap_data

            class TemplateAdapter:
                """Transformers v5 returns BatchEncoding instead of an ID list."""

                def __init__(self, tok):
                    self.tok = tok

                def __call__(self, *a, **kw):
                    return self.tok(*a, **kw)

                def apply_chat_template(self, *a, **kw):
                    result = self.tok.apply_chat_template(*a, **kw)
                    if kw.get("tokenize") and hasattr(result, "input_ids"):
                        return result.input_ids
                    return result

            encode = swap_data.encode
            try:
                swap_data.encode = lambda tok, name, rows: encode(
                    TemplateAdapter(tok), name, rows
                )
                enroll("gemma412", args.check)
            finally:
                swap_data.encode = encode
        else:
            from .committee_score import work

            assert args.task and not args.check
            work("gemma412", args.task)
