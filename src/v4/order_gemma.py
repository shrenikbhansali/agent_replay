"""Load the same pinned Transformers v5 wheels as the prior Gemma runs."""

import runpy
import sys
from .plus_generate import runtime


if __name__ == "__main__":
    assert sys.argv[2] == "gemma412"
    action = sys.argv.pop(1)
    assert action in ("run", "prepare")
    name = "v4.order_inputs"
    if action == "run":
        sys.argv.insert(1, "run")
        name = "v4.order_score"
    with runtime("gemma412"):
        runpy.run_module(name, run_name="__main__")
