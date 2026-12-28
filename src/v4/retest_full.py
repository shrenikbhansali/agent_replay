"""Apply the locked second wording on the other 12,617 MMLU questions."""

from argparse import ArgumentParser
from contextlib import nullcontext
from tiebench import sha256_file
from . import (
    ROOT,
    order_replication as alt,
    order_bench as b,
    order_score as score,
    answer_identity,
)

PIN = "7c83025e8d82149b427e98bda38ec57c523a15bdf4403348e84ee5cd60ca3e5f"
PARTS = ("rest0", "rest1", "rest2", "rest3")


if __name__ == "__main__":
    assert sha256_file(ROOT / "prereg/v4_fixed_support.md") == PIN
    p = ArgumentParser()
    p.add_argument("action", choices=("enroll", "run", "grade", "panel", "identity"))
    p.add_argument("who", choices=b.MODELS + ("six", "ten"))
    p.add_argument("parts", choices=PARTS, nargs="+")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.action in ("panel", "identity"):
        assert a.who in ("six", "ten") and tuple(a.parts) == PARTS
        with alt.protocol() as t:
            if a.action == "panel":
                t.collect("mmlu_all", a.who == "ten", a.check)
            else:
                answer_identity.run("mmlu_all_" + a.who, a.check)
    else:
        assert a.who in b.MODELS
        engine = nullcontext()
        if a.who == "gemma412" and a.action in ("enroll", "run"):
            from .plus_generate import runtime

            engine = runtime(a.who)
        with engine:
            if a.action == "enroll":
                alt.prepare(a.who, a.parts, a.check)
            else:
                with alt.protocol():
                    if a.action == "run":
                        score.work(a.who, a.parts)
                    else:
                        for x in a.parts:
                            score.grade(a.who, x)
