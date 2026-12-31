"""Verify independent four-arm development receipts and report held-out multiway pass gaps."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import numpy as np
from tiebench import hx, sha256_file
from . import split_data as data
from . import split_fit as train
from . import split_power as spec
from .recognition_public_panel import save


def summary(x):
    v = spec.resample(x)
    return dict(
        pp=float(x.mean()),
        per_seed=x.mean(1).tolist(),
        interval95=np.quantile(v, [0.025, 0.975]).tolist(),
    )


def contrasts(scores):
    gap = {k: 100 * (x[:, :, 0] - x[:, :, 1]) for k, x in scores.items()}
    diff = dict(
        D=gap["rest"] - gap["split"],
        W=gap["logged"] - gap["full"],
        split_given_logged=gap["logged"] - gap["split"],
        split_given_full=gap["rest"] - gap["full"],
        rest_given_logged=gap["logged"] - gap["rest"],
        rest_given_full=gap["split"] - gap["full"],
    )
    result = {k: summary(v) for k, v in diff.items()}
    strong = (
        all(result[k]["interval95"][0] > 0 for k in ["W", "D"])
        and min(result["D"]["per_seed"]) > 0
        and all(result[k]["pp"] > 0 for k in ["split_given_logged", "split_given_full"])
    )
    return dict(
        gap={k: summary(x) for k, x in gap.items()},
        contrasts=result,
        strong=bool(strong),
        reverse=bool(result["D"]["interval95"][1] < 0),
    )


def read(key, arm, seed, prior, test, expected):
    from exp1302b_genselect_audit import answers_match, extract_last_boxed

    path = train.RAW / f"{key}_{arm}_{seed}"
    raw = json.loads((path / "complete.json").read_bytes())
    assert raw["cfg"] == train.config(key, seed, arm)
    assert (
        raw["initial"] == prior["contracts"][str(seed)]["init"] != raw["train"]["final"]
    )
    assert raw["prompts"] == prior["prompts"] and raw["digest"] == sha256_file(
        path / "answers.json"
    )
    assert raw["job"] != os.environ.get("SLURM_JOB_ID")
    losses = np.asarray(raw["train"]["losses"])
    assert len(losses) == 512 and np.isfinite(losses).all() and min(losses) >= 0
    assert raw["train"]["alt"] == expected[arm]
    rec = json.loads((path / "answers.json").read_bytes())
    assert len(rec) == 2 * len(test) == 278
    m = []
    for i, (r, question) in enumerate(zip(rec, test + test, strict=True)):
        assert r["id"] == i and 0 < r["n_out"] <= 1536
        boxed = extract_last_boxed(r["raw"])
        m.append(
            (
                answers_match(boxed, question["gold"]),
                not boxed,
                not r["ended"],
                r["n_out"],
            )
        )
    audit = dict(
        job=raw["job"],
        gpu=raw["gpu"],
        initial=raw["initial"],
        final=raw["train"]["final"],
        seconds=raw["seconds"],
        alt=raw["train"]["alt"],
        receipt=sha256_file(path / "complete.json"),
    )
    return np.asarray(m, float).reshape(2, len(test), 4).transpose(1, 0, 2), audit


def evaluate(key):
    prior = json.loads((spec.OUT / f"inputs-{key}.json").read_bytes())
    assert (
        prior["source"] == sha256_file(data.__file__)
        and prior["power"] == data.release()
    )
    _, old = data.w.bank.load()
    test = [r for r in old if r["k"] > 2]
    assert len({r["problem_hash"] for r in test}) == len(test) == 139
    assert prior["holdout"] == hx([r["id"] for r in test])
    # Check target counts from the two independent compiler outputs.
    previous = json.loads(
        (spec.REPORT / "pairing-probe/logged-prefix.json").read_bytes()
    )
    n = previous["models"][key]["ties"]["target_tokens"]
    expected = dict(logged=0, split=1068, rest=n - 1068, full=n)
    scores = {}
    runs = {}
    for arm in data.ARMS:
        items = []
        for sd in data.w.SEEDS:
            x, a = read(key, arm, sd, prior, test, expected)
            runs[f"{arm}_{sd}"] = a
            items.append(x)
        scores[arm] = np.stack(items)
    assert len(set(r["job"] for r in runs.values())) == 12
    assert len(set(r["final"] for r in runs.values())) == 12
    output = contrasts({k: x[:, :, :, 0] for k, x in scores.items()})
    output.update(
        absolute={
            arm: dict(
                first=summary(100 * x[:, :, 0, 0]),
                last=summary(100 * x[:, :, 1, 0]),
                avg=summary(100 * x[:, :, :, 0].mean(2)),
                missing=int(x[:, :, :, 1].sum()),
                capped=int(x[:, :, :, 2].sum()),
                mean_tokens=float(x[:, :, :, 3].mean()),
            )
            for arm, x in scores.items()
        },
        n=len(test),
        source=sha256_file(Path(__file__)),
        runs=runs,
        reader=key,
        power=prior["power"],
        plan=sha256_file(spec.LOCK),
        holdout=prior["holdout"],
    )
    return output


def main(key):
    os.umask(0o077)
    if key == "joint":
        items = {
            k: json.loads((spec.OUT / f"result-{k}.json").read_bytes())
            for k in spec.KEYS
        }
        assert len({v["holdout"] for v in items.values()}) == 1
        assert all(
            v["source"] == sha256_file(Path(__file__))
            and v["plan"] == sha256_file(spec.LOCK)
            for v in items.values()
        )
        out = dict(
            strong=all(v["strong"] for v in items.values()),
            reverse=all(v["reverse"] for v in items.values()),
            models={
                k: dict(
                    source=sha256_file(spec.OUT / f"result-{k}.json"),
                    contrasts=v["contrasts"],
                )
                for k, v in items.items()
            },
        )
    else:
        out = evaluate(key)
    save(spec.OUT / f"result-{key}.json", out)
    print(
        key, {k: v for k, v in out.items() if k in ("strong", "reverse", "contrasts")}
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("key", choices=(*spec.KEYS, "joint"))
    main(**vars(ap.parse_args()))
