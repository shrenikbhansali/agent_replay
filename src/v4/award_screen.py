"""Fresh logged vs reflected training, paired MATH outcomes. No test inputs."""

import os
import sys
from pathlib import Path
import numpy as np
from tiebench import sha256_file, hx
from . import derivation_data as d, award_train as train
from .award_data import OUT, WORK, store, load
from .award_bank import ready, KEYS, SEEDS, resample
from .math_data import numeric, boxed

HOME = OUT / "screen"
ARMS = ("logged", "full")


def views(r):
    p = list(r["pass_idxs"])
    c = r["candidates"]
    alt = c.copy()
    for i, j in zip(p, reversed(p)):
        alt[i] = c[j]
    return r, dict(r, candidates=alt)


def text(r, view):
    return d.prompt(r, view)[0]["content"]


def compile_rows(tok, key, arm, bank):
    assert arm in ARMS

    def enc(r, v="original"):
        return train.encode(tok, key, text(r, v))

    rows = []
    for r in bank["train"]:
        original, alt = views(r)
        p = enc(original)
        q = enc(alt)
        assert len(p) == len(q)
        y = train.response(tok, r["candidates"][r["jud_idx"]])
        rows.append(train.row(p if arm == "logged" else q, None, y, [0] * len(y)))
    prompts = [enc(r, v) for v in ("first", "last") for r in bank["conflicts"]]
    prompts.extend(enc(r) for r in bank["traffic"])
    return rows, prompts


def source():
    return dict(
        bank=sha256_file(WORK / "math-bank.json"),
        script=sha256_file(Path(__file__)),
        guide=sha256_file(d.__file__),
    )


def run(key, arm, seed):
    assert key in KEYS and arm in ARMS and seed in SEEDS
    meta, bank = ready("math")
    assert meta["released"]
    train.run(
        HOME / f"{key}-{arm}-{seed}",
        key,
        arm,
        seed,
        source(),
        lambda tok: compile_rows(tok, key, arm, bank),
        512,
    )


def summary(x):
    z = 100 * x
    return dict(
        pp=float(z.mean()),
        per_seed=z.mean(1).tolist(),
        interval95=np.quantile(resample(z), [0.025, 0.975]).tolist(),
    )


def report():
    meta, bank = ready("math")
    assert meta["released"]
    keys = load("math", True)
    out = {}
    n = len(bank["conflicts"])
    first = np.array([r["bank"] == 0 for r in bank["conflicts"]])
    targets = [keys[r["id"]] for r in bank["conflicts"]] * 2 + [
        keys[r["id"]] for r in bank["traffic"]
    ]
    for k in KEYS:
        audit = {}
        scores = {}
        checks = {}
        for arm in ARMS:
            rows = []
            for seed in SEEDS:
                cfg = dict(
                    key=k,
                    arm=arm,
                    seed=seed,
                    code=train.identity(),
                    data=source(),
                    cap=512,
                    base=False,
                )
                obj, data = train.verify(HOME / f"{k}-{arm}-{seed}", cfg)
                st = obj["stats"]
                sig = hx(
                    [st[t] for t in ("initial", "targets", "order", "tokens", "steps")]
                    + [obj["prompts"]]
                )
                assert checks.setdefault(seed, sig) == sig and len(data) == len(targets)
                rows.append(
                    [
                        float(r["ended"] and numeric(boxed(r["raw"])) == y)
                        for r, y in zip(data, targets, strict=True)
                    ]
                )
                audit[f"{arm}-{seed}"] = dict(
                    pair=sig,
                    job=obj["job"],
                    gpu=obj["gpu"],
                    seconds=obj["seconds"],
                    final=st["final"],
                    tokens=st["tokens"],
                    answers=obj["answers"],
                    capped=sum(not r["ended"] for r in data),
                )
            scores[arm] = np.asarray(rows)
        assert len(set(r["final"] for r in audit.values())) == len(audit)
        gap = {a: x[:, :n] - x[:, n : 2 * n] for a, x in scores.items()}
        diff = gap["logged"] - gap["full"]
        w = summary(diff)
        valid = w["pp"] >= 10 and w["interval95"][0] > 0 and min(w["per_seed"]) > 0
        out[k] = dict(
            W=w,
            advance=valid,
            stop=w["interval95"][1] < 5,
            W_first_draw=summary(diff[:, first]) if first.any() else None,
            native_gain_full=summary((scores["full"] - scores["logged"])[:, 2 * n :]),
            absolute={
                a: dict(
                    first=summary(x[:, :n]),
                    last=summary(x[:, n : 2 * n]),
                    avg=summary((x[:, :n] + x[:, n : 2 * n]) * 0.5),
                    native=summary(x[:, 2 * n :]),
                )
                for a, x in scores.items()
            },
            fits=audit,
        )
    result = dict(
        source=source(),
        models=out,
        counts=meta["counts"],
        advance=all(r["advance"] for r in out.values()),
    )
    store(HOME / "report.json", result)
    print({k: r["W"] for k, r in out.items()}, "advance", result["advance"])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
