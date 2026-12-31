"""Free-form function composition using frozen adapters, never expose answers to the model."""

import os
from pathlib import Path
import random
import sys
from tiebench import hx, sha256_file
from . import recombine as prev, ROOT
from .award_data import read, store
from .award_bank import KEYS

HOME = prev.tb.HOME / "functional"
PLAN = ROOT / "prereg/v4_functional_transfer.md"
GUIDE = "Write a Python 3 function f(i) for inputs 0 through 11. Use any implementation. Return only runnable Python code, no prose or Markdown.\n\n"
ARMS = ("base", "live-0", "live-1")


def all_prior():
    used = prev.prior()
    for stage in ("pilot", "follow"):
        for _, answers in prev.tasks(stage):
            used.update(tuple(v) for v in answers)
    return used


def build():
    seen = all_prior()
    rng = random.Random(261510)
    groups = 0
    out = []
    while groups < 96:
        t = prev.tb.table(rng)
        u = t.copy()
        for i in (rng.randrange(4), rng.randrange(4, 12)):
            u[i] = rng.choice([v for v in range(1, 10) if v != t[i]])
        domain = {tuple(x[:4] + y[4:]) for x in (t, u) for y in (t, u)}
        assert len(domain) == 4
        if domain & seen:
            continue
        seen.update(domain)
        for guide in (GUIDE, prev.tb.GUIDE):
            for cs in ([t, u], [u, t]):
                answers = [
                    cs[int(a) - 1][:4] + cs[int(b) - 1][4:] for a, b in prev.ASSIGN
                ]
                assert (
                    set(map(tuple, answers)) == domain
                    and answers[1] not in cs
                    and answers[2] not in cs
                )
                for a, b in prev.ASSIGN:
                    rule = (
                        f"For inputs i from 0 through 3, use the output of Program {a}. "
                        f"For inputs i from 4 through 11, use the output of Program {b}. "
                        "Combine these rules into a single function f(i)."
                    )
                    out.append((guide + rule + prev.tb.display(cs), answers))
        groups += 1
    assert len(out) == len(set(q for q, _ in out)) == 1536
    return out


def source():
    return dict(
        protocol=sha256_file(PLAN),
        generator=sha256_file(Path(__file__)),
        prior=prev.config(),
    )


def path(k, arm, seed):
    assert k in KEYS and arm in ARMS
    assert (seed == 0 and arm == "base") or (seed in prev.tb.SEEDS and arm != "base")
    return HOME / f"{k}-{arm}-{seed}"


def setup():
    from transformers import AutoTokenizer
    from tiebench import model_path

    rows = build()
    for i in range(0, len(rows), 16):
        answers = rows[i][1]
        assert answers[::-1] == rows[i + 4][1] and answers == rows[i + 8][1]
    prompts = {}
    for k in KEYS:
        tok = AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
        ids = [prev.ctrl.tr.encode(tok, k, q) for q, _ in rows]
        assert len(set(map(hx, ids))) == 1536 and max(map(len, ids)) <= 8192 - 256
        prompts[k] = hx(ids)
    store(
        HOME / "setup.json",
        dict(
            source=source(),
            prompts=prompts,
            cases=hx(rows),
            job=os.environ["SLURM_JOB_ID"],
        ),
    )


def cfg(k, arm, seed):
    fixture = read(HOME / "setup.json")
    assert fixture["source"] == source()
    return dict(
        key=k,
        arm=arm,
        seed=seed,
        adapter=prev.adapter(k, arm, seed)[1],
        prompts=fixture["prompts"][k],
        source=source(),
        cap=256,
    )


def generate(k, arm, seed):
    from peft import PeftModel

    prev.ctrl.inf.setup()
    dest = path(k, arm, seed)
    config = cfg(k, arm, seed)
    model, tok = prev.ctrl.load_model(k)
    adapter, _ = prev.adapter(k, arm, seed)
    if adapter:
        model = PeftModel.from_pretrained(
            model, str(adapter), is_trainable=False
        ).merge_and_unload(safe_merge=True)
    model.eval()
    tok.padding_side = "left"
    ids = [prev.ctrl.tr.encode(tok, k, q) for q, _ in build()]
    assert config["prompts"] == hx(ids)
    settings = dict(cap=256, batch=32, budget=50000, limit=8192, probe=False)
    data = []
    for n in range(0, len(ids), 192):
        f = dest / f"{n}.json"
        index = list(range(n, n + 192))
        if not f.is_file():
            answers = prev.infer(model, tok, index, ids[n : n + 192], settings)
            store(
                f, dict(config=config, answers=answers, job=os.environ["SLURM_JOB_ID"])
            )
        partial = read(f)
        assert (
            partial["config"] == config
            and [x["id"] for x in partial["answers"]] == index
        )
        data.extend(partial["answers"])
    assert len(data) == 1536
    store(
        dest / "done.json",
        dict(config=config, digest=hx(data), job=os.environ["SLURM_JOB_ID"]),
    )


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "setup":
        setup()
    else:
        generate(sys.argv[1], sys.argv[2], int(sys.argv[3]))
