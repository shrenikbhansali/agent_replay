"""Counterfactual source instructions on frozen control adapters. No training."""

import ast
import os
from pathlib import Path
import random
import sys
from tiebench import hx, sha256_file
from . import ROOT, award_readout as old, award_tables as tb, award_control as ctrl
from .award_data import read, store
from .award_bank import KEYS
from .crossover import infer

LOCK = ROOT / "prereg/v4_recombine.md"
HOME = tb.HOME / "combinations"
ASSIGN = ("11", "12", "21", "22")
LEVELS = (5, 6, 7)


def prior():
    # Include both alternatives, even when a table appeared only as a distractor.
    seen = {tuple(a) for x in tb.evaluation() for a in x["cs"]}
    for seed, n in ((259001, 384), (259002, 96), (259003, 96)):
        for i in range(n):
            for r in tb.variants(i, stream=seed):
                seen.update(tuple(a) for a in r["cs"])
    for q, _, _ in old.build():
        for line in q.splitlines():
            if line.startswith("    return ["):
                v = ast.literal_eval(
                    line.strip().removeprefix("return ").removesuffix("[i]")
                )
                assert len(v) == 12
                seen.add(tuple(v))
    return seen


def generate(rng):
    a = tb.table(rng)
    e = rng.choice([v for v in range(1, 10) if v != a[1]])
    # An identical rival digit and identical correct digit across all late sites.
    for j in LEVELS:
        a[j] = a[6]
    d = rng.choice([v for v in range(1, 10) if v != a[6]])
    rows = []
    for j in LEVELS:
        b = a.copy()
        b[1], b[j] = e, d
        cs = [a, b]
        answers = [cs[int(x) - 1][:4] + cs[int(y) - 1][4:] for x, y in ASSIGN]
        assert len(set(map(tuple, answers))) == 4
        assert (
            answers[0] == a
            and answers[-1] == b
            and all(ans not in cs for ans in answers[1:3])
        )
        for x, y in ASSIGN:
            spec = (
                f"For inputs i from 0 through 3, use the output of Program {x}. "
                f"For inputs i from 4 through 11, use the output of Program {y}. "
                "Combine these rules into a single function f(i)."
            )
            rows.append((tb.GUIDE + spec + tb.display(cs), answers))
    return rows


def tasks(stage):
    assert stage in ("pilot", "follow")
    seen = prior()
    for label, n, seed in (("pilot", 64, 261410), ("follow", 192, 261411)):
        rows = []
        rng = random.Random(seed)
        while len(rows) < 12 * n:
            r = generate(rng)
            values = {tuple(a) for _, options in r for a in options}
            if seen & values:
                continue
            seen.update(values)
            rows.extend(r)
        assert len(set(q for q, _ in rows)) == 12 * n
        if stage == label:
            return rows


def config():
    return dict(
        plan=sha256_file(LOCK), source=sha256_file(Path(__file__)), parents=old.source()
    )


def locate(stage, key, arm, seed):
    return HOME / stage / f"{key}-{arm}-{seed}"


def adapter(key, arm, seed):
    if arm == "base":
        assert seed == 0
        return None, "base"
    root = tb.HOME / f"{key}-{arm}-{seed}"
    obj = read(root / "fit.json")
    comp = read(root / "complete.json")
    assert comp["cfg"] == dict(
        key=key,
        arm=arm,
        seed=seed,
        cap=88,
        base=False,
        code=ctrl.tr.identity(),
        data=dict(ctrl.source(), match=sha256_file(tb.HOME / "match.json")),
    )
    assert obj["id"] == comp["id"] and obj["stats"] == comp["stats"]
    assert obj["weights"] == sha256_file(root / "adapter/adapter_model.safetensors")
    return root / "adapter", obj["weights"]


def run(stage, key, arm, seed):
    from peft import PeftModel

    assert key in KEYS and (arm == "base" or arm in tb.ARMS)
    if stage == "follow":
        decision = read(HOME / "pilot.json")
        assert decision["config"] == config() and decision["expand"]
        assert arm == "base" or seed in tb.SEEDS[1:]
    else:
        assert stage == "pilot" and (arm == "base" or seed == tb.SEEDS[0])
    dest = locate(stage, key, arm, seed)
    fixture = read(HOME / "fixture.json")
    assert fixture["config"] == config()
    ad, digest = adapter(key, arm, seed)
    ctrl.inf.setup()
    model, tok = ctrl.load_model(key)
    if ad is not None:
        model = PeftModel.from_pretrained(
            model, str(ad), is_trainable=False
        ).merge_and_unload(safe_merge=True)
    model.eval()
    tok.padding_side = "left"
    rows = tasks(stage)
    ids = [ctrl.tr.encode(tok, key, q) for q, _ in rows]
    assert hx(ids) == fixture["prompts"][stage][key]
    receipt = dict(
        config=config(),
        stage=stage,
        key=key,
        arm=arm,
        seed=seed,
        adapter=digest,
        prompts=hx(ids),
    )
    cfg = dict(cap=88, limit=8192, batch=32, budget=50000, probe=False)
    all_outputs = []
    for start in range(0, len(rows), 192):
        part = dest / f"{start}.json"
        where = list(range(start, min(len(rows), start + 192)))
        if not part.exists():
            answers = infer(model, tok, where, [ids[i] for i in where], cfg)
            store(
                part,
                dict(meta=receipt, answers=answers, job=os.environ["SLURM_JOB_ID"]),
            )
        rec = read(part)
        assert rec["meta"] == receipt and [x["id"] for x in rec["answers"]] == where
        all_outputs.extend(rec["answers"])
    assert len(all_outputs) == len(rows)
    store(
        dest / "complete.json",
        dict(meta=receipt, digest=hx(all_outputs), job=os.environ["SLURM_JOB_ID"]),
    )


def classify(out, options):
    v = tb.values(out["raw"]) if out["ended"] else None
    if v is None:
        return "invalid"
    return ASSIGN[options.index(v)] if v in options else "other"


def fixture():
    from transformers import AutoTokenizer
    from tiebench import model_path

    prompts = {}
    for stage in ("pilot", "follow"):
        rows = tasks(stage)
        prompts[stage] = {}
        for key in KEYS:
            tok = AutoTokenizer.from_pretrained(model_path(key), local_files_only=True)
            ids = [ctrl.tr.encode(tok, key, q) for q, _ in rows]
            assert (
                len(set(map(hx, ids))) == len(rows) and max(map(len, ids)) < 8192 - 88
            )
            prompts[stage][key] = hx(ids)
        for _, opts in rows:
            for i, v in enumerate(opts):
                x = dict(raw=tb.code(v), ended=True)
                assert classify(x, opts) == ASSIGN[i]
                assert classify(dict(x, ended=False), opts) == "invalid"
    store(
        HOME / "fixture.json",
        dict(
            config=config(),
            prompts=prompts,
            passed=True,
            job=os.environ["SLURM_JOB_ID"],
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "fixture":
        fixture()
    else:
        run(*sys.argv[1:4], int(sys.argv[4]))
