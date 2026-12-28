"""Independent prompt transfer on the original multiple-choice support.

Only prompt text and experiment paths should differ. Use the exact frozen
input, scoring and roster functions in an isolated CLI process.
"""

from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from itertools import permutations

from tiebench import sha256_file, load_json
from . import REPORT, NEW, RUN
from . import order_bench as o, order_inputs as d, regrade_pin

BASE = REPORT / "answer_retest"
HIDDEN = NEW / "answer_retest"
STORED = RUN / "answer_retest"
DATE = "2026-12-28"
TAIL = "Which option is correct? Respond with the letter only."
SETS = ("core", "common")


def new_prompts(items):
    for _, _, (q, opts, *_) in items:
        for order in permutations(range(len(opts))):
            body = "\n".join(f"({o.LETTERS[j]}) {opts[i]}" for j, i in enumerate(order))
            yield f"{q}\n{body}\n{TAIL}"


@contextmanager
def protocol():
    from . import order_panels as t

    before = (o.BASE, o.HIDDEN, o.RESULTS, d.provenance, o.prompts, t.DEST, t.FILES)
    assert before[:3] == (
        REPORT / "answer_order",
        NEW / "answer_order",
        RUN / "answer_order",
    )
    assert sha256_file(regrade_pin.PLAN) == regrade_pin.STUDY

    def anchors(who):
        x = before[3](who)
        return dict(
            x,
            replication=sha256_file(__file__),
            decision=regrade_pin.STUDY,
            today=DATE if who == "ms24" else None,
        )

    try:
        o.BASE, o.HIDDEN, o.RESULTS = BASE, HIDDEN, STORED
        d.provenance, o.prompts = anchors, new_prompts
        t.DEST, t.FILES = BASE / "panels", HIDDEN / "panels"
        yield t
    finally:
        o.BASE, o.HIDDEN, o.RESULTS, d.provenance, o.prompts, t.DEST, t.FILES = before


def tokenizer(who, fix=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        d.path(who),
        local_files_only=True,
        **({"fix_mistral_regex": True} if fix else {}),
    )
    if who == "ms24":
        old = 'strftime_now("%Y-%m-%d")'
        assert tok.chat_template.count(old) == 1
        tok.chat_template = tok.chat_template.replace(old, '"' + DATE + '"')
    return tok


def prepare(who, parts, check):
    tok = tokenizer(who)
    prior = {part: load_json(d.destination(who, part)) for part in parts}
    with protocol():
        for part in parts:
            d.enroll(who, part, tok, d.provenance(who), check)
            alt = load_json(d.destination(who, part))
            assert alt["arrays"] != prior[part]["arrays"]
            assert all(
                alt[k] == prior[part][k]
                for k in ("n", "label_ids", "order", "model", "set")
            )


def cli():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "grade", "run", "panel"))
    p.add_argument("who", choices=list(o.MODELS) + ["six", "ten"])
    p.add_argument("parts", nargs="+")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.action == "panel":
        assert a.who in ("six", "ten")
        with protocol() as t:
            for key in a.parts:
                assert key in ("arc", "mmlu", "openbook", "csqa")
                t.collect(key, a.who == "ten", a.check)
        return
    assert a.who in o.MODELS and all(k in SETS for k in a.parts)
    if a.who == "gemma412" and a.action in ("run", "prepare"):
        from .plus_generate import runtime

        engine = runtime("gemma412")
    else:
        engine = nullcontext()
    with engine:
        if a.action == "prepare":
            return prepare(a.who, a.parts, a.check)
        from . import order_score as score

        with protocol():
            if a.action == "run":
                score.work(a.who, a.parts)
            else:
                for part in a.parts:
                    score.grade(a.who, part)


if __name__ == "__main__":
    cli()
