"""Read coupled adapters on the original questions, with no additional updates."""

from unittest.mock import patch
from time import monotonic
import json
import gzip
import os
import sys
from collections import defaultdict

from tiebench import load_json, save_json, sha256_file, hx, git_head_sha
from . import (
    step_control as c,
    name_run as engine,
    hard_credit as h,
    math_generate,
    path_pack,
    path_check,
    crossover,
    path_values as p,
)

REPORT_KEY = c.ROOT_TAG
SPLITS, VIEWS, sample_bank, model_path, py, encode, prompts = (
    h.SPLITS,
    h.VIEWS,
    h.sample_bank,
    h.model_path,
    h.py,
    h.encode,
    h.prompts,
)


def station(mode, reader, arm, seed):
    kind, which = arm.split("-")
    assert which in c.ARMS
    folder, cfg, rec, source = c.select(mode, reader, kind, seed)
    plan = dict(
        cfg["archive"],
        arm=arm,
        matched=c.LOCK,
        adapter=rec["paths"][which]["final"],
        schedule=source,
        scoring=sha256_file(__file__),
    )
    return c.LOCAL / "heldout" / (folder.name + "_" + which), plan


def training(cfg, tok):
    kind, _ = cfg["arm"].split("-")
    folder, cfg0, rec, source = c.select(
        cfg.get("mode", "math"), cfg["reader"], kind, cfg["seed"]
    )
    assert cfg["schedule"] == source
    _, choices, proof = c.data(cfg0, tok)
    assert proof == rec["contract"] and len(choices) * 4 == proof["steps"] * proof["n"]
    return None, proof


def requests(reader):
    data, meta = path_pack.read(reader, "test")
    keep = [
        (k, t)
        for k, t, r in data
        if k.startswith("o37:") and k.rsplit(":", 1)[1].startswith("choose") and r
    ]
    assert len(data) == meta["n"] and len(keep) == 1848
    return keep


def run(mode, reader, kind, seed):
    import torch

    folder, cfg, rec, source = c.select(mode, reader, kind, seed)
    model, tok, params = c.base_model(reader, seed)
    assert engine.weights(model) == cfg["initial"]
    actions = requests(reader) if mode == "math" else []
    if actions:
        idx, toks = map(list, zip(*actions))
    job = os.environ["SLURM_JOB_ID"]
    for a in c.ARMS:
        arm = kind + "-" + a
        output, plan = station(mode, reader, arm, seed)
        dest = output / "complete.json"
        if dest.exists():
            assert load_json(dest)["config"] == plan
            continue
        c.restore(model, a, folder, rec)
        state = dict(
            initial=cfg["initial"],
            final=rec["paths"][a]["final"],
            contract=rec["contract"],
            training_seconds=rec["elapsed"],
        )
        assert state["final"] == plan["adapter"] and plan["schedule"] == source
        tok.padding_side = "left"
        if mode != "math":
            with patch.object(
                math_generate, "load_model", return_value=(model, tok)
            ), patch.object(engine, "fit", return_value=(model, state)):
                engine.run(mode, reader, arm, seed, sys.modules[__name__])
        else:
            start = monotonic()
            with torch.inference_mode():
                result = crossover.infer(model, tok, idx, toks, plan)
            output.mkdir(parents=True, exist_ok=True)
            path = output / (job + ".json.gz")
            with gzip.open(path, "wt", compresslevel=2) as f:
                json.dump(result, f, allow_nan=False, separators=(",", ":"))
            save_json(
                dest,
                dict(
                    job=job,
                    head=git_head_sha(),
                    config=plan,
                    train=state,
                    raw_hash=sha256_file(path),
                    views_hash=hx(actions),
                    n=len(actions),
                    elapsed=monotonic() - start,
                    device=torch.cuda.get_device_name(),
                ),
            )
        print(output.name, "decoded", flush=True)


def grade_math(reader, arm, seed):
    folder, cfg = station("math", reader, arm, seed)
    receipt = folder / "complete.json"
    rec = load_json(receipt)
    assert rec["config"] == cfg and rec["job"] != os.environ["SLURM_JOB_ID"]
    assert rec["train"]["final"] == cfg["adapter"]
    assert rec["train"]["contract"] == training(cfg, None)[1]
    source = folder / (rec["job"] + ".json.gz")
    assert sha256_file(source) == rec["raw_hash"]
    with gzip.open(source, "rt") as f:
        raw = json.load(f)
    actions = requests(reader)
    assert len(raw) == len(actions) == rec["n"] and hx(actions) == rec["views_hash"]
    demos = {}
    for row, (k, t) in zip(raw, actions, strict=True):
        assert k == row["id"] and k not in demos and len(t) == row["n_in"]
        assert 1 <= row["n_out"] <= 96 and (row["ended"] or row["n_out"] == 96)
        vals, _ = path_check.parse(row)
        demos[k] = vals[-1] if vals else None
    tags = defaultdict(list)
    data = defaultdict(list)
    answers = []
    for task, i, q, g, (a, x), (b, y) in p.g.roster("o37", "test"):
        valid = path_check.conditions(q, g, x, y, a, b)["hidden"]
        assert valid == p.conflict(q, g, x, y)
        if not valid:
            continue
        tags[task].append(i)
        pos = int(x.final != g)
        wrong = (x if pos else y).final
        for j in (pos, 1 - pos):
            key = f"o37:{i}:choose{j}"
            assert key not in answers
            answers.append(key)
            pred = demos[key]
            data[task].append([int(pred == v) for v in (g, wrong, None)])
    assert set(answers) == set(demos) and len(answers) == 1848
    assert {k: len(v) for k, v in tags.items()} == dict(gsm=247, svamp=181, tab=496)
    stats = folder / "rates.json"
    if not stats.exists():
        save_json(stats, dict(data), privacy_check=False)
    assert load_json(stats) == dict(data)
    proof = dict(
        config=cfg,
        source=sha256_file(receipt),
        responses=rec["raw_hash"],
        cases={k: hx(v) for k, v in tags.items()},
        n={k: len(v) for k, v in tags.items()},
        job=rec["job"],
        grade=sha256_file(stats),
        program=sha256_file(path_check.__file__),
    )
    dst = c.OUT / "checks" / (folder.name + ".json")
    if not dst.exists():
        save_json(dst, proof)
    assert load_json(dst) == proof
    print("verified", folder.name, proof["n"])


def verify(mode, reader, kind, seed):
    for a in c.ARMS:
        arm = kind + "-" + a
        if mode == "math":
            grade_math(reader, arm, seed)
        else:
            engine.check(mode, reader, arm, seed, sys.modules[__name__])


if __name__ == "__main__":
    cli = c.arguments()
    cli.add_argument("--check", action="store_true")
    args = vars(cli.parse_args())
    (verify if args.pop("check") else run)(**args)
