"""Probe a frozen verified writer when the list of proposals is empty."""

import os
from pathlib import Path
import sys

from tiebench import hx, model_path, sha256_file
from . import ROOT, equation_bank as eq, math_data, math_generate as mg
from . import replay_student as st
from .award_data import load, read, store

p, tr = st.p, st.tr
HOME = p.HOME / "absence"
VARIANTS = ("solo", "boundary", "empty", "starter")
START = "To solve this problem,"
N = 128
KEYS = ("qwen3", "o37")
ARMS = ("base", *st.ARMS)
PANELS = ("math", "gsm8k")


def source():
    return dict(
        files={
            x: sha256_file(ROOT / x)
            for x in (
                "prereg/v4_absence.md",
                "prereg/v4_absence_diagnostics.md",
                "src/v4/absence.py",
                "src/v4/equation_bank.py",
                "src/v4/math_data.py",
                "src/v4/recognition_infer.py",
            )
        },
        gsm=eq.SOURCES["train"][1],
        student=st.source("math"),
        study=sha256_file(st.HOME / "report-math.json"),
    )


def conditions():
    for seed in (0, *p.SEEDS):
        for key in KEYS:
            for arm in st.ARMS if seed else ("base",):
                yield key, arm, seed


def build():
    bank = load("math")
    pool = [r for r in bank if r["part"] == "screen"]
    assert len(pool) == 802
    prior = {r["id"] for r in p.verify("math")}
    assert prior == {r["id"] for r in pool[:384]}
    batch = [(r["id"], r["question"]) for r in pool[384 : 384 + N]]
    seen = {math_data.normalize(r["question"]) for r in bank}
    other = []
    for ident, question in sorted(
        eq.materials("train"), key=lambda r: hx(["absence-v1", r[0]])
    ):
        tag = math_data.normalize(question)
        if tag and tag not in seen:
            seen.add(tag)
            other.append((ident, question))
        if len(other) == N:
            break
    assert len(batch) == len(other) == N and len({x for x, _ in batch + other}) == 2 * N
    return batch + other


def prompts(q):
    r = dict(domain="math", stem=q)
    standard = st.m.content(r, solo=True)
    assert standard == mg.QUESTION + "\n\n" + q
    return [standard, mg.QUESTION + "\n\nProblem\n" + q, st.m.content(r, []), standard]


def encode(tok, k, bank):
    starter = tok.encode(START, add_special_tokens=False)
    assert tok.decode(starter) == START and len(starter) > 0
    seq = []
    for _, q in bank:
        a = [tr.encode(tok, k, text) for text in prompts(q)]
        a[-1] += starter
        assert a[-1][: -len(starter)] == a[0]
        seq += a
    assert (
        len(set(map(hx, seq))) == len(seq) == 8 * N and max(map(len, seq)) <= 8192 - 512
    )
    return seq, dict(starter=len(starter), digest=hx(seq), n=len(seq))


def checkpoint(k, a, seed):
    author = st.released("math")
    assert (k, a, seed) in list(conditions())
    if a == "base":
        return None, "base"
    root = st.location("math", k, a, seed)
    manifest = read(root / "fit.json")
    adapter = root / "adapter"
    receipt = read(st.HOME / "report-math.json")["models"][k]["receipts"][f"{a}-{seed}"]
    assert manifest["weights"] == sha256_file(adapter / "adapter_model.safetensors")
    assert receipt["final"] == manifest["stats"]["final"]
    assert receipt["step_manifest"] == author["checks"][k]["steps"][str(seed)]
    return adapter, dict(
        weights=manifest["weights"], cfg=sha256_file(adapter / "adapter_config.json")
    )


def setup():
    from transformers import AutoTokenizer

    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    bank = build()
    stamps = {}
    weights = {}
    for k in KEYS:
        tok = AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
        _, stamps[k] = encode(tok, k, bank)
        checks = st.released("math")["checks"][k]
        train, _, _, _, _ = st.inputs("math")
        grouped = st.make_train(tok, k, train)
        assert all(
            st.compile_order(grouped, seed)[1] == checks["steps"][str(seed)]
            for seed in p.SEEDS
        )
    for k, a, seed in conditions():
        _, weights[f"{k}-{a}-{seed}"] = checkpoint(k, a, seed)
    store(
        HOME / "setup.json",
        dict(
            source=source(),
            bank=store(HOME / "questions.json", bank),
            prompts=stamps,
            weights=weights,
            job=os.environ["SLURM_JOB_ID"],
        ),
    )
    print(stamps, flush=True)


def location(k, a, seed):
    assert (k, a, seed) in list(conditions())
    return HOME / f"{k}-{a}-{seed}"


def config(k, a, seed):
    s = read(HOME / "setup.json")
    assert s["source"] == source() and s["bank"] == sha256_file(HOME / "questions.json")
    return dict(
        key=k,
        arm=a,
        seed=seed,
        source=s["source"],
        prompts=s["prompts"][k],
        adapter=s["weights"][f"{k}-{a}-{seed}"],
        bank=s["bank"],
        cap=512,
    )


def generate(k, a, seed):
    from .recognition_infer import setup as prepare
    from peft import PeftModel

    prepare()
    root = location(k, a, seed)
    cfg = config(k, a, seed)
    adapter, stamp = checkpoint(k, a, seed)
    assert stamp == cfg["adapter"]
    model, tok = mg.load_model(k)
    if adapter:
        model = PeftModel.from_pretrained(
            model, str(adapter), is_trainable=False
        ).merge_and_unload(safe_merge=True)
    model.eval()
    tok.padding_side = "left"
    seq, receipt = encode(tok, k, read(HOME / "questions.json"))
    assert receipt == cfg["prompts"]
    answers = []
    for start in range(0, len(seq), 128):
        path = root / f"{start}.json"
        where = list(range(start, start + 128))
        if not path.exists():
            batch = tr.crossover.infer(
                model,
                tok,
                where,
                seq[start : start + 128],
                dict(batch=32, budget=50000, cap=512, probe=False, limit=8192),
            )
            store(path, dict(config=cfg, answers=batch, job=os.environ["SLURM_JOB_ID"]))
        block = read(path)
        assert block["config"] == cfg and [v["id"] for v in block["answers"]] == where
        answers.extend(block["answers"])
    store(
        root / "complete.json",
        dict(config=cfg, digest=hx(answers), job=os.environ["SLURM_JOB_ID"]),
    )


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "setup":
        setup()
    else:
        generate(*sys.argv[1:3], int(sys.argv[3]))
