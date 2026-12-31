"""Shift the marginal program weight at fixed linkage in the two-decision task."""

import argparse
import os
import sys
from itertools import product

from tiebench import hx, model_path, load_json, save_json, sha256_file
from . import ROOT, RUN, REPORT, prefix_link as old, prefix_grid as grid

PLAN = "1a951da078d97d2d24a7b9e577736fa9205a6bd1f732ca35e906e32131051188"
REPORT_KEY = "moving_boundary"
DIR = REPORT / REPORT_KEY
SEEDS = tuple(range(153301, 153306))
LEVELS = {"low": 5, "high": 14}
ARMS = tuple(s + q for q in LEVELS for s in ("F", "L"))
SPLITS, READERS, VIEWS, PAIR = old.SPLITS, old.READERS, old.VIEWS, old.PAIR
py, sample_bank, encode, prompts = old.py, old.sample_bank, old.encode, old.prompts
WEIGHTED = True


def station(mode, reader, arm, seed):
    assert arm in ARMS and seed in SEEDS
    assert sha256_file(ROOT / "prereg/v4_moving_boundary.md") == PLAN
    _, cfg = old.station(mode, reader, "F6", SEEDS[0])
    cfg.update(
        arm=arm,
        seed=seed,
        protocol=PLAN,
        original=old.PLAN,
        script=sha256_file(__file__),
        original_script=sha256_file(old.__file__),
        fit=sha256_file(old.nr.__file__),
    )
    return RUN / REPORT_KEY / f"{mode}_{reader}_{arm}_{seed}", cfg


def matrix(arm):
    """Weights in integer thirty-seconds, indexed by tag owner, body and front."""
    q = LEVELS[arm[1:]]
    side = int(arm[0] == "L")
    out = {}
    for h, b, f in grid.DECISIONS:
        favored = f ^ side
        y = q if b == favored else 32 - q
        out[h, b, f] = y * (3 if h == b else 1)
    for f in grid.SLOTS:
        s = f ^ side
        t = 1 - s
        assert out[s, s, f] == 3 * q and out[s, t, f] == 32 - q
        assert out[t, s, f] == q and out[t, t, f] == 3 * (32 - q)
        assert sum(out[h, s, f] for h in grid.SLOTS) == 4 * q
        assert sum(out[h, b, f] for h, b in product(grid.SLOTS, repeat=2)) == 128
    for b in grid.SLOTS:
        assert sum(out[h, b, f] for h, f in product(grid.SLOTS, repeat=2)) == 128
    return out


def design(records, arm):
    weights = matrix(arm)
    rows = []
    schedule = []
    masks = []
    count = 0
    for uid, p, r, heads, bodies, kind in records:
        part, j = grid.batch(arm[0] + "6", uid, p, r, heads, bodies, kind == "tie")
        if j is not None:
            count += 1
            for (h, b, f), (_, target, mask) in zip(grid.DECISIONS, part, strict=True):
                assert target[2 + j] == bodies[b][j]
                mask[2 + j] = weights[h, b, f] / 32
                assert mask[0] == (1.5 if h == (f ^ int(arm[0] == "L")) else 0.5)
                assert all(x == 1 for i, x in enumerate(mask) if i not in (0, 2 + j))
            for f in grid.SLOTS:
                for b in grid.SLOTS:
                    total = sum(
                        m[2 + j] for _, t, m in part[f::2] if t[2 + j] == bodies[b][j]
                    )
                    favored = b == (f ^ int(arm[0] == "L"))
                    assert (
                        total
                        == 4
                        * (LEVELS[arm[1:]] if favored else 32 - LEVELS[arm[1:]])
                        / 32
                    )
        else:
            assert all(all(w == 1 for w in mask) for _, _, mask in part)
        for f in grid.SLOTS:
            assert sum(len(t) for _, t, _ in part[f::2]) == sum(
                sum(w) for _, _, w in part[f::2]
            )
        schedule.append(hx([uid, p, r, heads, bodies, kind]))
        masks.append(hx([w for _, _, w in part]))
        rows.extend(part)
    return rows, dict(
        steps=len(schedule),
        ties=count,
        schedule=hx(schedule),
        weights=hx(masks),
        answers=sum(len(t) for _, t, _ in rows),
        longest=max(len(p) + len(t) for p, t, _ in rows),
    )


def enrollment(mode, reader):
    return DIR / f"{mode}_{reader}_inputs.json"


def enroll(mode, reader):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    checks = {}
    for seed in SEEDS:
        records = list(old.records(mode, reader, seed, tok))
        for arm in ARMS:
            _, cfg = station(mode, reader, arm, seed)
            rows, card = design(records, arm)
            assert card["longest"] <= cfg["limit"]
            if seed in old.SEEDS:
                prior = load_json(old.enrollment(mode, reader, seed))
                ref = prior["arms"]["F6"]
                assert cfg["identity"] == prior["identity"]
                assert all(
                    card[k] == ref[k]
                    for k in ("answers", "schedule", "longest", "steps")
                )
            checks[f"{arm}_{seed}"] = dict(config=cfg, contract=card)
            del rows
        assert len({checks[f"{a}_{seed}"]["contract"]["weights"] for a in ARMS}) == 4
        assert len({checks[f"{a}_{seed}"]["contract"]["schedule"] for a in ARMS}) == 1
        print(mode, reader, seed, card["steps"], card["ties"], flush=True)
    store(enrollment(mode, reader), checks)


def store(path, value):
    if not path.is_file():
        save_json(path, value)
    assert value == load_json(path)


def training(cfg, tok):
    mode, reader, arm, seed = (cfg[k] for k in ("mode", "reader", "arm", "seed"))
    rows, proof = design(old.records(mode, reader, seed, tok), arm)
    check = load_json(enrollment(mode, reader))[f"{arm}_{seed}"]
    assert check == dict(config=cfg, contract=proof)
    return rows, proof


def check(mode, reader, arm, seed):
    folder, cfg = station(mode, reader, arm, seed)
    this = sys.modules[__name__]
    receipt, data = old.nr.read(folder, cfg, this)
    verifier = os.environ["SLURM_JOB_ID"]
    assert verifier != receipt["job"] and receipt["program"] == cfg["fit"]
    decoded, counts = old.parse(data)
    solutions, grades, costs, totals, engine = old.nr.grade_views(mode, decoded, this)
    proof = dict(
        config=cfg,
        job=receipt["job"],
        verifier=verifier,
        manifest=sha256_file(folder / "complete.json"),
        verified=True,
        gpu=receipt["gpu"],
        train={
            k: receipt["train"][k]
            for k in ("contract", "initial", "final", "training_seconds")
        },
        engine=engine,
        tags=counts,
        costs=costs,
        totals=totals,
        grades=save_json(folder / "grades.json", grades, overwrite=True),
        text_hash=save_json(
            folder / "solutions.json", solutions, privacy_check=False, overwrite=True
        ),
    )
    save_json(folder / "checked.json", proof, overwrite=True)
    save_json(DIR / "checks" / (folder.name + ".json"), proof, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("enroll", "run", "check"))
    p.add_argument("mode", choices=SPLITS)
    p.add_argument("reader", choices=READERS)
    p.add_argument("arm", nargs="?", choices=ARMS)
    p.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.action == "enroll":
        enroll(a.mode, a.reader)
    elif a.action == "run":
        old.nr.run(a.mode, a.reader, a.arm, a.seed, sys.modules[__name__])
    else:
        check(a.mode, a.reader, a.arm, a.seed)
