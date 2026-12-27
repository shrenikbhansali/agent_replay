"""Compare the precommitted, no-new-reader forecasts with complete public outcomes."""

import argparse
import numpy as np

from tiebench import sha256_file, save_json, load_json
from . import REPORT, RUN
from .decision import gains, from_gains
from .published import PATH, SIZES, panel
from .transport import FILE, PAIR
from .sql_runs import DIGEST, TAG
from .forecast import SEED
from .report_forecast import forecast_report, aggregate


def checked(task, reader, arm, rep):
    seed = SEED["bird"] + rep - 1
    root = RUN / TAG / f"{reader}_{arm}_{seed}"
    info = load_json(root / "checked.json")
    assert info == load_json(REPORT / TAG / (root.name + ".json")) and info["verified"]
    assert info["manifest"] == sha256_file(root / "complete.json")
    assert info["grades"] == sha256_file(root / "grades.json")
    assert info["public"] == sha256_file(PATH / "public.json")
    assert info["config"]["forecast"] == DIGEST == sha256_file(FILE)
    cfg = info["config"]
    assert (reader, arm, rep) == (cfg["reader"], cfg["arm"], cfg["rep"])
    forecast = load_json(FILE)["runs"][reader + "_" + arm][str(seed)]
    assert cfg.get("adapter") == forecast["source"].get("adapter")
    scored = load_json(root / "grades.json")[task]
    p = panel(task)
    assert p.hashes == load_json(FILE)["public"][task]
    ids = [v["id"] for v in p.rows]
    data = {}
    metrics = {}
    for m in PAIR[:2]:
        for s in [0, 1]:
            view = f"{m}_{s}"
            series = scored[view]
            alt = scored[view + "_clean"]
            assert [v["id"] for v in series] == [v["id"] for v in alt] == ids
            assert all(v["success"] <= v["valid"] and v["strict"] <= v["valid"] for v in series)
            for k in ["success", "strict", "valid", "scorable", "bag", "sets", "tolerant", "clean"]:
                data.setdefault(k, []).append(
                    [
                        int(r["success" if k == "clean" else k])
                        for r in (alt if k == "clean" else series)
                    ]
                )
            expected = sum(v["success"] for v in series)
            assert info["summary"][task][view]["correct"] == expected
            name = f"{task}_{view}"
            assert (
                sha256_file(root / (name + ".json")) == load_json(root / "complete.json")["files"][name]
            )
            gen = load_json(root / (name + ".json"))["rows"]
            # The copy diagnostic normalizes whitespace, not tokens or query plans.
            text = lambda z: " ".join(z.split()).strip().rstrip(";")
            [False] * len(ids)
            ordered = [PAIR[-1], PAIR[-1]]
            ordered[s] = m
            hit = np.array(
                [
                    [
                        text(g["text"]) == text(p.proposals[solver][i]) and bool(g["ended"])
                        for solver in ordered
                    ]
                    for i, g in enumerate(gen)
                ],
                bool,
            )
            yes = np.array([v["success"] for v in series])
            conflict = p.ok[m] != p.ok[PAIR[-1]]
            profiles = {}
            for key, subset in [("all", np.ones(len(yes), bool)), ("conflicts", conflict)]:
                profiles[key] = dict(
                    n=int(subset.sum()),
                    either=int((hit.any(1) & subset).sum()),
                    correct_copy=int((hit.any(1) & subset & yes).sum()),
                    alone0=int((hit[:, 0] & ~hit[:, 1] & subset).sum()),
                    alone1=int((hit[:, 1] & ~hit[:, 0] & subset).sum()),
                )
            metrics[view] = profiles
    return (
        {k: np.array(v, dtype=int).reshape(2, 2, -1) for k, v in data.items()},
        forecast["forecasts"][task],
        dict(receipt=sha256_file(root / "checked.json"), copies=metrics),
    )


def report(task, reader, arm, nrep):
    p = panel(task)
    dates = load_json(PATH / "clock_audit.json")["record"][task]["time_sensitive"]
    assert len(dates) == len(p.rows)
    reps = [checked(task, reader, arm, j) for j in range(1, nrep + 1)]
    m = {k: np.stack([x[0][k] for x in reps]) for k in reps[0][0]}
    usable = m["scorable"][0, 0, 0].astype(bool)
    assert np.all(m["scorable"] == usable) and usable.sum() == (1516 if task == "bird" else 1034)
    points = 100 * m["success"]
    f = [x[1]["gains"] for x in reps]
    estimates = {
        key: from_gains(points[:, 0].mean(-1), np.stack([v[key] for v in f])[:, None, :])
        for key in f[0]
    }
    study = forecast_report(points, estimates, PAIR[:2], p.cluster, "nine")
    raw_preds = {
        k: np.array([[r[1][s][k] for s in ["before", "after"]] for r in reps]) for k in ["four", "nine"]
    }
    study["absolute_predictions"] = {k: d.tolist() for k, d in raw_preds.items()}
    study["absolute_mae"] = {k: float(abs(v - points.mean(-1)).mean()) for k, v in raw_preds.items()}
    cut = {}
    for label, subset in [
        ("all", np.ones(len(dates), bool)),
        ("date_independent", ~np.array(dates, bool)),
        ("scorable", usable),
    ]:
        cut[label] = dict(
            n=int(subset.sum()),
            delta={
                k: (100 * gains(a[:, :, :, subset].mean(-1))).mean(0).tolist()
                for k, a in m.items()
                if k != "scorable"
            },
        )
    for k, v in study["methods"].items():
        print(k, round(v["point"]["gain_mae"], 3), round(v["point"]["regret"], 3))
    print(task, reader, arm, study["realized_gain"])
    return dict(
        locked=DIGEST,
        n=len(p.rows),
        reader=reader,
        arm=arm,
        reps=nrep,
        task=task,
        files=[v[2] for v in reps],
        sensitivity=cut,
        study=study,
    )


def file(task, reader, arm, reps):
    return REPORT / "transport_analysis" / f"{task}_{reader}_{arm}_{reps}s.json"


def interaction(task, reader, nrep, draws=10000):
    p = panel(task)
    rng = np.random.default_rng(140711)
    values = []
    for arm in ["first", "last", "equal"]:
        v = []
        for s in range(nrep):
            root = RUN / TAG / f"{reader}_{arm}_{SEED['bird']+s}"
            scores = load_json(root / "grades.json")[task]
            correct = np.array(
                [[[float(r["success"]) for r in scores[f"{m}_{k}"]] for k in [0, 1]] for m in PAIR[:2]]
            )
            gain = correct[1] - correct[0]
            v.append(gain[0] - gain[1])
        values.append(np.stack(v))
    k, ix = np.unique(p.cluster, return_inverse=True)
    weights = rng.multinomial(len(k), np.ones(len(k)) / len(k), size=draws).astype(float)
    sw = rng.multinomial(nrep, np.ones(nrep) / nrep, size=draws).astype(float) / nrep
    out = {}
    for name, m in zip(
        ["first", "last", "equal", "interaction"], [*values, (values[0] - values[1]) / 2]
    ):
        grouped = m @ np.eye(len(k))[ix]
        draw = 100 * ((weights @ grouped.T) * sw).sum(1) / (weights @ np.bincount(ix))
        loo = 100 * (m.sum() - grouped.sum(0)) / (nrep * (len(ix) - np.bincount(ix)))
        out[name] = dict(
            pp=100 * m.mean(),
            per_seed=(100 * m.mean(1)).tolist(),
            ci95=np.percentile(draw, [2.5, 97.5]).tolist(),
            loco=[loo.min(), loo.max()],
        )
    return out


def combine(task, reps):
    panels = []
    digests = {}
    effects = {}
    for reader in ["qwen3", "o37"]:
        for arm in ["first", "last", "equal", "base"]:
            path = file(task, reader, arm, 1 if arm == "base" else reps)
            data = load_json(path)
            assert (
                data["locked"] == DIGEST
                and data["reader"] == reader
                and data["task"] == task
                and data["arm"] == arm
            )
            for record, seed in zip(
                data["files"], range(SEED["bird"], SEED["bird"] + data["reps"]), strict=True
            ):
                assert record["receipt"] == sha256_file(
                    RUN / TAG / f"{reader}_{arm}_{seed}" / "checked.json"
                )
            panels.append(data)
            digests[path.name] = sha256_file(path)
        effects[reader] = interaction(task, reader, reps)
    summary = aggregate(panels)
    for k, v in summary.items():
        m = v.get("point", v["128"]["full"])
        print(k, "MAE", round(m["gain_mae"], 3), "regret", round(m["regret"], 3))
    save_json(
        REPORT / "transport_analysis" / f"{task}_macro_{reps}s.json",
        dict(locked=DIGEST, inputs=digests, summary=summary, interaction=effects),
        overwrite=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=SIZES)
    parser.add_argument("--reader")
    parser.add_argument("--arm")
    parser.add_argument("--reps", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--combine", action="store_true")
    a = parser.parse_args()
    if a.combine:
        combine(a.task, a.reps)
    else:
        assert a.reader and a.arm and (a.arm != "base" or a.reps == 1)
        save_json(
            file(a.task, a.reader, a.arm, a.reps),
            report(a.task, a.reader, a.arm, a.reps),
            overwrite=True,
        )
