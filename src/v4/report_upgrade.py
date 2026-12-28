"""Freeze utility forecasts and score the held-out return to each generator replacement."""

import argparse
import numpy as np
from tiebench import save_json, sha256_file, load_json
from . import upgrade_data as d, upgrade_map as fixed, upgrade_mt as mt
from . import upgrade_metrics as m, uf_checks as check, uf_contrast as order

MAP = "bbb2abec06274e542e8a69abb865d08a3ab2254e02670a1f9ec081515687f4bd"


def geometry():
    assert sha256_file(fixed.ORIENTATION) == MAP
    return fixed.verified()


def table(tag):
    rows = d.read(tag)
    q = np.asarray([z["utility"] for z in rows], dtype=float)
    ids = np.asarray([z["ids"] for z in rows], dtype=int)
    words = np.asarray([z["words"] for z in rows], dtype=int)
    mention = np.asarray([z["mention"] for z in rows], dtype=bool)
    assert q.shape == ids.shape == words.shape == mention.shape
    assert words.min() > 0 and np.isfinite(q).all()
    return dict(q=q, ids=ids, words=words, mention=mention)


def policy_arrays(data, ref, clip, logps):
    ids = data["ids"]
    assert logps.shape[0] == 14 and logps.shape[1:] == ref.shape == clip.shape
    assert ref.ndim == 1 and ids.min() >= 0 and ids.max() < len(ref)
    score = (logps - ref[None, :])[:, ids]
    assert np.isfinite(score).all()
    return dict(raw=ref[ids], clip=clip[ids], score=score, **data)


def ratings(reader, certify):
    ctx = check.common(reader, certify)
    scores = np.stack([check.paired(ctx, "bridge", rule, mt.SEED) for rule in order.FULL])
    assert len(ctx["receipts"]) == 15
    _, ref, _, clip = check.frame(ctx, "alpaca")
    sl = ctx["indices"]["alpaca"]
    return (ref, clip, scores[..., sl].reshape((14, len(ref)))), ctx["receipts"]


def mt_scores(reader, certify, prec):
    proof = {}
    v = []
    for tag in mt.TAGS:
        scores, z = mt.read(reader, tag, prec, certify)
        proof[tag] = z
        v.append(scores)
    x = mt.inputs(reader)[0]
    return (v[0], x["clip"], np.stack(v[1:])), proof


def freeze_path(reader):
    return d.PUBLIC / reader / "frozen.json"


def plan(reader, payload, receipts):
    views = geometry()
    cal = policy_arrays(table("cal"), *payload)
    predictions = m.fit(cal["q"], cal["score"], views)
    return dict(
        reader=reader,
        seed=mt.SEED,
        source=MAP,
        program_sha256=sha256_file(__file__),
        order=sha256_file(check.__file__),
        algebra=sha256_file(m.__file__),
        inputs=receipts,
        calibration=d.bank.sha_array(cal["score"]),
        **predictions,
    )


def freeze(reader, certify):
    path = freeze_path(reader)
    if not path.is_file():
        assert not (d.PUBLIC / reader / "alpaca.json").exists()
        assert not (d.PUBLIC / reader / "mt.json").exists()
    z = plan(reader, *ratings(reader, certify))
    if path.exists():
        assert load_json(path) == z
    else:
        save_json(path, z)
    print(reader, "calibration probability difference", z["rho"], "frozen", sha256_file(path))


def report(frame, scenario, forecast, task, rho, draws=10000):
    q = frame["q"]
    p = m.choice(frame["score"])
    scale = 100.0 / 9 if task == "mt" else 1.0
    masks = m.masks(scenario, frame["clip"], frame["mention"], frame["words"])
    w = m.monte_carlo_weights(len(q), draws=draws)
    rates = {}
    for kind in fixed.LABELS:
        vals = m.outcomes(p, q, scenario, kind)
        rec = m.summarize(vals, scenario, forecast[kind], scale, rho, w)
        rec["sensitivity"] = {k: m.summarize_selected(vals, z) for k, z in masks.items()}
        rates[kind] = rec
    baselines = m.controls(scenario, q, frame["raw"], frame["words"])
    control = {tag: {key: float(x.mean()) for key, x in dat.items()} for tag, dat in baselines.items()}
    # Fixed best single uses the calibration roster. No test labels define it.
    assert abs(control["best_roster"]["gain"]) < 1e-10
    return dict(
        means=q.mean(0).tolist(),
        length=frame["words"].mean(0).tolist(),
        clipped=int(frame["clip"].sum()),
        any_clip=int(frame["clip"].any(1).sum()),
        mentions=int(frame["mention"].sum()),
        units="rating_1_10" if task == "mt" else "preference_points",
        normalized_forecast_factor=scale,
        assignments=rates,
        simple=control,
        same_gain=rates["G"]["primary"]["ci975"][0] > 0,
        rival_direction=rates["J"]["threshold"] is not None and rates["J"]["threshold"]["ci975"][0] > 0,
    )


def evaluate(reader, task, certify, prec):
    # Both forecasts must exist before the first utility calculation.
    frozen = {r: sha256_file(freeze_path(r)) for r in d.d.MODELS}
    z = load_json(freeze_path(reader))
    views = geometry()
    assert z["program_sha256"] == sha256_file(__file__) and z["algebra"] == sha256_file(m.__file__)
    assert z["source"] == MAP and z["reader"] == reader and z["seed"] == mt.SEED
    if task == "alpaca":
        assert prec == "bf16"
        source, receipts = ratings(reader, certify)
        assert plan(reader, source, receipts) == z
    else:
        source, receipts = mt_scores(reader, certify, prec)
    frame = policy_arrays(table(task), *source)
    output = report(frame, views[task], z["forecasts"][task], task, z["rho"])
    record = dict(
        task=task,
        reader=reader,
        receipt=receipts,
        forecasts=frozen,
        program_sha256=sha256_file(__file__),
        plan=MAP,
        seed=mt.SEED,
        precision=prec,
        **output,
    )
    path = d.PUBLIC / reader / (task + ("" if prec == "bf16" else "_" + prec) + ".json")
    if path.exists():
        assert record == load_json(path)
    else:
        save_json(path, record)
    for key in fixed.LABELS:
        p = output["assignments"][key]
        print(reader, task, key, p["primary"], p["threshold"], "positive", p["positive"])
    print("Verified", sha256_file(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.d.MODELS)
    p.add_argument("task", choices=("freeze", "alpaca", "mt"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    a = p.parse_args()
    if a.task == "freeze":
        freeze(a.reader, a.check)
    else:
        evaluate(a.reader, a.task, a.check, a.precision)
