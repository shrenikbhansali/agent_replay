"""Two token positions with the same initial per-instance gradient norm."""

import argparse
from math import sqrt
import sys
from unittest.mock import patch
import numpy as np
from tiebench import assert_privacy_clean, hx, load_json, sha256_file
from . import (
    ROOT,
    RUN,
    REPORT,
    token_design as td,
    name_run as engine,
    gradient_share as gs,
)

LOCK = "9abedea0258e627f6c0e43f8523bf74e8275fe95d07840fdaf736c87c1f2d02d"
GRID = 65536
ARMS = ("JF", "JL", "KF", "KL", "FF", "FL", "LF", "LL")
REPORT_KEY = "hard_credit"
SPLITS, SEEDS, READERS, VIEWS, PAIR = td.SPLITS, td.SEEDS, td.READERS, td.VIEWS, td.PAIR
model_path, py, sample_bank, encode, prompts = (
    td.model_path,
    td.py,
    td.sample_bank,
    td.encode,
    td.prompts,
)
WEIGHTED = True
ORIGINAL_FIT = engine.fit


def calibration(mode, reader, seed):
    folder, cfg, ref, digest = gs.setup(mode, reader, seed)
    f = folder / "initial.json"
    audit = REPORT / "signals" / (folder.name + "_initial.json")
    sig = sha256_file(f)
    info = load_json(audit)
    assert info["source"] == sig and info["measured"] and info["same_weights"]
    rec = load_json(f)
    assert rec["program"] == sha256_file(gs.__file__) and rec["point"] == "initial"
    assert (
        rec["protocol"] == gs.LOCK and rec["source"] == digest and rec["config"] == cfg
    )
    assert ref["initial"] == rec["initial"] == rec["checkpoint"] == info["weights"]
    assert rec["contract"] == hx(ref["contract"])
    return rec, cfg, dict(gradient=sig, audit=sha256_file(audit), treatment=LOCK)


def station(mode, reader, arm, seed):
    assert arm in ARMS and sha256_file(ROOT / "prereg/v4_hard_credit.md") == LOCK
    _, cfg, att = calibration(mode, reader, seed)
    return RUN / REPORT_KEY / f"{mode}_{reader}_{arm}_{seed}", dict(cfg, arm=arm, **att)


def amplitudes(z):
    if z["k"] is None:
        return (0.0, 0.0)
    u, v = z["gram"][0][0], z["gram"][3][3]
    assert u >= 0 and v >= 0 and 0 <= z["j"] < z["k"] < z["m"]
    if min(u, v) <= 0:
        return (0.0, 0.0)
    r = sqrt(v / u)
    if not 0.01 <= r <= 100:
        return (0.0, 0.0)
    a, b = (int(GRID * min(1, x)) / GRID for x in (r, 1 / r))
    assert max(a, b) == 1 and abs(a / (r * b) - 1) < 0.002
    return a, b


def signs(arm):
    assert arm in ARMS

    def direction(s):
        return 1 if s == "F" else -1

    if arm[0] == "J":
        return direction(arm[1]), 0
    if arm[0] == "K":
        return 0, direction(arm[1])
    return direction(arm[0]) / 2, direction(arm[1])


def schedule(rows, items, arm):
    assert len(rows) == 4 * len(items) and len(rows) % 8 == 0
    selected = []
    stats = []
    stamps = {z: [] for z in ARMS}
    work = []
    for i, x in enumerate(items):
        raw = rows[4 * i : 4 * i + 4]
        A, B, j, choices = gs.cols(raw)
        k = x["k"]
        assert j == x["j"] and x["unit"] == i and min(len(A), len(B)) == x["m"]
        assert k in choices if choices else k is None
        assert all(w == [1] * len(t) for _, t, w in raw)
        assert x["den"] == sum(
            len(t) for _, t, w in rows[8 * (i // 2) : 8 * (i // 2) + 8]
        )
        a, b = amplitudes(x)
        if a:
            selected.append((i, j, k, a, b))
            stats.append(
                [
                    a,
                    b,
                    sqrt(x["gram"][0][0]) * a,
                    sqrt(x["gram"][3][3]) * b,
                    x["regions"]["first"][1] / 4,
                    x["regions"]["hard"][1] / 4,
                ]
            )
        for key in ARMS:
            s, t = signs(key)
            mask = []
            for idx, (p, y, w) in enumerate(raw):
                w = w.copy()
                if a:
                    side = 1 if idx in (0, 3) else -1
                    w[j] += side * a * s
                    w[k] += side * b * t
                    assert 0 <= min(w) <= max(w) <= 2
                mask.append(w)
                if key == arm:
                    work.append((p, y, w))
            for h in (0, 2):
                assert all(
                    x + y == 2 for x, y in zip(mask[h], mask[h + 1], strict=True)
                )
            stamps[key].append(hx(mask))
    assert selected and len(work) == len(rows)
    for i in range(0, len(work), 8):
        assert sum(sum(w) - len(y) for p, y, w in work[i : i + 8]) == 0
    stats = np.asarray(stats)
    diag = dict(
        n=len(selected),
        available=sum(z["k"] is not None for z in items),
        selection_hash=hx(selected),
        order=["a", "b", "scaled_first", "scaled_hard", "ce_first", "ce_hard"],
        mean=stats.mean(0).tolist(),
        median=np.median(stats, axis=0).tolist(),
        rms=np.sqrt(np.mean(stats**2, axis=0)).tolist(),
        max_ratio_error=float(np.max(np.abs(stats[:, 2] / stats[:, 3] - 1))),
        allocations={k: hx(v) for k, v in stamps.items()},
    )
    return work, diag


def base(cfg, tok):
    rec, sym, att = calibration(cfg["mode"], cfg["reader"], cfg["seed"])
    assert cfg == dict(sym, arm=cfg["arm"], **att)
    rows, proof = td.training(sym, tok)
    assert hx(proof) == rec["contract"]
    return rows, proof, rec


def training(cfg, tok):
    rows, proof, rec = base(cfg, tok)
    work, details = schedule(rows, rec["measurement"]["items"], cfg["arm"])
    proof["comparison"] = details
    assert_privacy_clean(proof)
    return work, proof


def endpoint(model, tok, cfg, design):
    import torch

    model, stats = ORIGINAL_FIT(model, tok, cfg, design)
    rows, _, rec = base(cfg, tok)
    assert stats["initial"] == rec["initial"] and not model.training
    items = rec["measurement"]["items"]
    old = [z["k"] for z in items]
    values = []
    with torch.inference_mode():
        for i, z in enumerate(items):
            a, b = amplitudes(z)
            if not a:
                continue
            _, now = gs.objectives(
                model.base_model.model, tok, rows[i * 4 : i * 4 + 4], z["den"], i, old
            )
            assert now["k"] == z["k"] and now["j"] == z["j"]
            values.append([now["regions"][region][2] for region in ("first", "hard")])
    assert len(values) == stats["contract"]["comparison"]["n"]
    assert stats["final"] == engine.weights(model)
    stats["signed_endpoint"] = values
    return model, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("run", "check"))
    p.add_argument("mode", choices=SPLITS)
    p.add_argument("reader", choices=READERS)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = vars(p.parse_args())
    fn = engine.run if args.pop("phase") == "run" else engine.check
    with patch.object(engine, "fit", endpoint):
        fn(**args, design=sys.modules[__name__])
