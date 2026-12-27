"""Reconstruct network inputs, schedule and paired interventions from local runs."""

import argparse
import numpy as np

from tiebench import load_json
from . import channel_fit as cf
from . import uf_checks as audit
from .uf_bank import sha_array

cd = cf.cd
b = cf.b


def common(reader, check):
    data, rec, pack = b.load(reader, check=check)
    folder = b.HOME / reader / "ref"
    cfg = cf.setting(reader, pack)
    ref, proof = cf.base.read_parts(data, folder, 0, cfg)
    done = load_json(folder / "complete.json")
    jobs = set(done["jobs"]) | {rec["job"]}
    summary = dict(
        checked=True,
        input=pack,
        packing=rec,
        reference=proof,
        settings=cfg,
        values=sha_array(ref),
        jobs=sorted(jobs),
        scoring=done["seconds"],
    )
    path = cd.OUT / reader / "checks/reference.json"
    cert = audit.certify(path, summary, jobs, check)
    ix = {}
    first = cf.start_id(rec)
    for name in cd.d.TASKS:
        end = first + rec["sizes"][name]
        expected = (
            np.array([r["which"] for r in cd.e.load_frame(name, "pairs")])
            if name in cd.e.FRAMES
            else np.arange(end - first).reshape(-1, 2)
        )
        assert np.array_equal(data[name] - first, expected)
        ix[name] = slice(first, end)
        first = end
    assert first == len(data["q"])
    return dict(
        reader=reader,
        ref=ref,
        manifest=proof,
        check=check,
        data=data,
        pack=pack,
        rec=rec,
        receipts={"reference": cert},
        indices=ix,
        matched={},
        signs={},
    )


def frame(ctx, t):
    return audit.frame(ctx, t)


def policy(ctx, task, arm, seed):
    reader, arr = ctx["reader"], ctx["data"]
    folder = b.HOME / reader / cf.key(task, arm, seed)
    _, sign, scheme = cf.prepare(arr, task, arm, seed)
    cfg = cf.setting(reader, ctx["pack"], task, arm, seed, ctx["manifest"], scheme)
    start = cf.start_id(ctx["rec"])
    scores, proof = cf.base.read_parts(arr, folder, start, cfg)
    fitted, fit = cf.base.verify_fit(cfg, folder)
    done = load_json(folder / "complete.json")
    jobs = set(done["jobs"]) | {fitted["device"]["job"]}
    check = {k: v for k, v in scheme.items() if k != "sign"}
    check.update(initial=fitted["initial"], reference=ctx["manifest"], pack=ctx["pack"])
    assert ctx["matched"].setdefault((task, seed), check) == check
    ctx["signs"][task, arm, seed] = sign
    stats = np.asarray(fitted["slope_checks"])
    assert stats.shape == (512, 4 if task == "h4" else 0) and np.isfinite(stats).all()
    if task == "h4":
        assert (
            stats[:, 0].min() >= -1e-6 and stats[:, 0].max() <= 1 + 1e-6 and stats[:, 3].min() >= -1e-6
        )
    z = dict(
        checked=True,
        proof=proof,
        training=fit,
        jobs=sorted(jobs),
        settings=cfg,
        initial=fitted["initial"],
        final=fitted["final"],
        train_seconds=fitted["seconds"],
        scoring=done["seconds"],
        device=fitted["device"]["gpu"],
        early_loss=float(np.mean(fitted["loss"][:16])),
        end_loss=float(np.mean(fitted["loss"][-16:])),
        slope_quarters=[t.mean(0).tolist() for t in np.split(stats, 4)],
        score_digest=sha_array(scores[start:]),
    )
    key = folder.name
    path = cd.OUT / reader / "checks" / (key + ".json")
    ctx["receipts"][key] = audit.certify(path, z, jobs, ctx["check"])
    print("checked", key, z["early_loss"], z["end_loss"], flush=True)
    return scores


def series(ctx, task, arms, seeds):
    values = {a: [] for a in arms}
    records = cd.read(task, "records")
    key = load_json(cd.LOCK)["reports"][task]["counts"]
    test = cd.c.predict(task, records)
    assert key["roster"] == test["roster"] and key["matrices"] == test["matrices"]
    for t, fns in key["vectors"].items():
        for f, x in fns.items():
            np.testing.assert_allclose(x, test["vectors"][t][f], atol=1e-8)
    assert not (cd.test_set() & {r["prompt_id"] for r in records})
    for seed in seeds:
        for a in arms:
            values[a].append(policy(ctx, task, a, seed))
        signs = {a: ctx["signs"][task, a, seed] for a in arms}
        f = np.array([r["kind"] for r in records])
        for a, x in signs.items():
            assert (x[f == "fixed"] == 1).all()
            if task == "h4":
                np.testing.assert_array_equal(x[f == "low"], cd.c.RULE[a[1]])
                np.testing.assert_array_equal(x[f == "top"], cd.c.RULE[a[0]])
        if task == "h4":
            assert (signs["pp"] != signs["pm"]).sum() == 2048
            assert np.array_equal(signs["pp"] != signs["pm"], f == "low")
        else:
            assert np.array_equal(signs["p"] != signs["m"], f == "vote")
    return {k: np.stack(a) for k, a in values.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=cd.d.MODELS)
    args = parser.parse_args()
    print(common(args.reader, True)["receipts"])
