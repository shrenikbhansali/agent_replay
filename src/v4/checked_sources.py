"""Generate more training-only expressions for the fully checked transfer test."""

from argparse import ArgumentParser
from collections import Counter
import os
from time import monotonic
from tiebench import model_path, hx, load_json, save_json, sha256_file, git_head_sha
from . import (
    ROOT,
    RUN,
    REPORT,
    equation_bank as b,
    equation_grade as g,
    math_generate,
    crossover,
)

PLAN = "e46e3e39bebb809b99c6802b2fec0cb0a98ba0f52b25bed06dccd1e6b1b0a962"
OUT = REPORT / "checked_transfer"
HOME = RUN / "checked_transfer"
NEW = ("o332", "q314", "gr8")
SOLVERS = ("o37", "qwen3", *NEW)
MODELS = ("o37", "qwen3")
SEEDS = (186001, 186002, 186003)
ARMS = ("F", "L", "Draw")
REGISTRY = OUT / "solver_inputs.json"


def verify():
    assert sha256_file(ROOT / "prereg/v4_checked_transfer.md") == PLAN
    return PLAN


def encoded(who, tok, individual=False):
    assert who in NEW
    b.prep(tok, who)
    items = b.materials("train")
    assert len(items) == 7473
    reader = "qwen3" if who == "q314" else who
    texts = [
        t
        for j in range(0, len(items), 128)
        for t in b.render(tok, reader, items[j : j + 128])
    ]
    assert len(texts) == len(items) and max(map(len, texts)) < 8192
    if individual:
        kw = {"enable_thinking": False} if who == "q314" else {}
        for i, (_, q) in enumerate(items):
            assert (
                tok.apply_chat_template(
                    [dict(role="user", content=b.TEMPLATE.format(q))],
                    tokenize=True,
                    add_generation_prompt=True,
                    **kw,
                )
                == texts[i]
            )
    path = model_path(who)
    key = dict(
        plan=verify(),
        model=who,
        n=len(texts),
        input_hash=hx(texts),
        question_hash=hx(items),
        pin=sha256_file(ROOT / "env" / (who + ".json")),
        identity={
            f: sha256_file(path / f)
            for f in (
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            )
            if (path / f).is_file()
        },
        template=hx(tok.chat_template),
        provenance={
            m.__name__: sha256_file(m.__file__)
            for m in (b, g, g.expr, math_generate, crossover)
        },
        source=sha256_file(__file__),
        limit=8192,
        cap=96,
        batch=96,
        budget=22000,
        probe=False,
    )
    return [r[0] for r in items], texts, key


def tokenizer(who):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path(who), local_files_only=True)


def enroll(check):
    configs = {}
    for m in NEW:
        _, _, configs[m] = encoded(m, tokenizer(m))
    assert len(set(r["question_hash"] for r in configs.values())) == 1
    if not check and not REGISTRY.exists():
        save_json(REGISTRY, configs)
    assert load_json(REGISTRY) == configs
    print("Training split only", len(configs), hx(configs))


def station(m):
    cfg = load_json(REGISTRY)[m]
    assert cfg["plan"] == verify() and cfg["source"] == sha256_file(__file__)
    return HOME / "solvers" / m, cfg


def run(m):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    root, cfg = station(m)
    path = root / "complete.json"
    if path.exists():
        assert load_json(path)["config"] == cfg
        return
    t = monotonic()
    model, tok = math_generate.load_model(m)
    idx, enc, config = encoded(m, tok)
    assert cfg == config
    rows = crossover.infer(model, tok, idx, enc, cfg)
    job = os.environ["SLURM_JOB_ID"]
    stamp = save_json(root / (job + ".json"), rows, privacy_check=False)
    record = dict(
        config=cfg,
        job=job,
        file=stamp,
        gpu=torch.cuda.get_device_name(),
        seconds=monotonic() - t,
        head=git_head_sha(),
    )
    save_json(path, record)
    print(m, len(rows), record["seconds"], stamp)


def read(m, individual=False):
    if m not in NEW:
        assert m in MODELS
        return g.read(m, "train")
    root, cfg = station(m)
    receipt = root / "complete.json"
    rec = load_json(receipt)
    assert rec["config"] == cfg
    raw = root / (rec["job"] + ".json")
    assert sha256_file(raw) == rec["file"]
    rows = load_json(raw)
    if individual:
        assert rec["job"] != os.getenv("SLURM_JOB_ID")
        idx, enc, proof = encoded(m, tokenizer(m), True)
        assert cfg == proof and [len(x) for x in enc] == [a["n_in"] for a in rows]
    else:
        idx = [a[0] for a in b.materials("train")]
    assert idx == [x["id"] for x in rows]
    assert all(
        1 <= r["n_out"] <= cfg["cap"] and (r["ended"] or r["n_out"] == cfg["cap"])
        for r in rows
    )
    output = {r["id"]: (r["raw"], g.inspect(r)) for r in rows}
    proof = OUT / "solvers" / (m + ".json")
    count = Counter()
    for i, _, gold in b.cases("train"):
        g.survey(output[i][1], gold, count)
    record = dict(
        plan=PLAN,
        solver=m,
        source=sha256_file(receipt),
        input_file=sha256_file(REGISTRY),
        raw_hash=rec["file"],
        decisions=hx(
            [
                [i, x.status, str(x.final), list(map(str, x.steps))]
                for i, (_, x) in output.items()
            ]
        ),
        tally=dict(count),
    )
    if individual and not proof.exists():
        save_json(proof, record)
    assert load_json(proof) == record
    print(m, dict(count), hx(record))
    return output


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("op", choices=("enroll", "run", "check"))
    cli.add_argument("m", choices=NEW, nargs="?")
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    if a.op == "enroll":
        enroll(a.verify)
    elif a.op == "run":
        run(a.m)
    else:
        read(a.m, True)
