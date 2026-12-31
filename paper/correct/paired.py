"""Post-hoc paired audit. Requires private generation receipts and token banks on ICE."""

from pathlib import Path
import os
import numpy as np
from tiebench import load_json, save_json, hx, sha256_file
from v4 import suggestion_report as sr, suggestion_data as d

HERE = Path(__file__).resolve().parent
OUT = HERE / "paired.json"


def load(reader, seed, arm, ref, conflicts, selected, record):
    target, cfg = sr.run.station(reader, "o332", arm, seed, ref)
    job = load_json(target / "complete.json")
    assert job["config"] == cfg and hx(job) == record["source"]
    path = target / (job["job"] + ".gz")
    assert sha256_file(path) == job["outputs"]
    rows = {r["id"]: d.path_check.parse(r) for r in d.td.cache.decode(path)}
    assert len(rows) == 15240
    out = {}
    for t in d.TASKS:
        part = []
        for _, uid, _, gold, (_, x), (_, y) in conflicts[t]:
            bad = y if x.final == gold else x
            trace = tuple(d.p.trace(bad))
            views = []
            for k in range(4):
                v = []
                for j in range(3):
                    seq, relaxed = rows[f"h:{uid}:{k}:{j}"]
                    final = seq[-1] if seq else None
                    v.append(
                        [
                            final == gold,
                            final == bad.final,
                            seq == trace,
                            relaxed == gold,
                            bool(seq),
                        ]
                    )
                views.append(v)
            part.append(views)
        utility = []
        for _, uid, _, gold, *rest in selected[t]:
            z = rows[f"u:{uid}:1"][0]
            utility.append(bool(z) and z[-1] == gold)
        out[t] = (np.asarray(part, dtype=float), np.asarray(utility, dtype=float))
    return out


def stats(reader):
    path = HERE.parents[1] / "results/v4/award" / f"suggest-{reader}-o332.json"
    report = load_json(path)
    _, _, ref, conflicts, selected = sr.context(reader)
    assert hx(ref) == report["pack"]
    policy = {}
    for arm in ("keep", "redraw", "remove"):
        seeds = [
            load(reader, s, arm, ref, conflicts, selected, report["jobs"][arm][j])
            for j, s in enumerate(d.SEEDS)
        ]
        policy[arm] = {
            t: tuple(np.stack([r[t][k] for r in seeds]) for k in [0, 1])
            for t in d.TASKS
        }
    paired = {}
    utility = {}
    for t in d.TASKS:
        for arm, views in policy.items():
            z, sample = views[t]
            row = report["absolute_rates_pct"][arm][t]
            for j, prefix in enumerate(["no", "good", "bad"]):
                for k, field in enumerate(
                    ["correct", "wrong", "wrong_trace", "relaxed", "valid"]
                ):
                    assert (
                        abs(
                            100 * z[:, :, :, j, k].mean()
                            - row["hidden"][f"{prefix}_{field}"]
                        )
                        < 1e-8
                    )
            assert abs(100 * sample.mean() - row["sample"]["fair_correct"]) < 1e-8
        keep, uk = policy["keep"][t]
        redraw, ur = policy["redraw"][t]
        a = keep[:, :, :, 1:, 0]
        b = redraw[:, :, :, 1:, 0]
        delta = b - a
        ga, ba = delta[:, :, :, 0], delta[:, :, :, 1]
        both = keep[:, :, :, 0, 0] * redraw[:, :, :, 0, 0]
        features = {
            "bad_accuracy": ba,
            "good_accuracy": ga,
            "bad_wrong": redraw[:, :, :, 2, 1] - keep[:, :, :, 2, 1],
            "good_wrong": redraw[:, :, :, 1, 1] - keep[:, :, :, 1, 1],
            "good_relaxed": redraw[:, :, :, 1, 3] - keep[:, :, :, 1, 3],
            "bad_relaxed": redraw[:, :, :, 2, 3] - keep[:, :, :, 2, 3],
            "corrected": (delta > 0).mean(-1),
            "regressed": (delta < 0).mean(-1),
            "switch": abs(delta).mean(-1),
            "fair_accuracy": delta.mean(-1),
            "both_no_advice": both,
            "bad_exact_to_right": both * keep[:, :, :, 2, 1] * b[:, :, :, 1],
            "bad_right_to_exact": both * redraw[:, :, :, 2, 1] * a[:, :, :, 1],
            "bad_trace_to_right": both * keep[:, :, :, 2, 2] * b[:, :, :, 1],
            "bad_right_to_trace": both * redraw[:, :, :, 2, 2] * a[:, :, :, 1],
            "bad_net_targeted": both
            * (
                keep[:, :, :, 2, 1] * b[:, :, :, 1]
                - redraw[:, :, :, 2, 1] * a[:, :, :, 1]
            ),
            "bad_net_trace": both
            * (
                keep[:, :, :, 2, 2] * b[:, :, :, 1]
                - redraw[:, :, :, 2, 2] * a[:, :, :, 1]
            ),
        }
        paired[t] = {k: v.mean(-1) for k, v in features.items()}
        utility[t] = {
            "fair_accuracy": ur - uk,
            "corrected": (ur > uk) * 1.0,
            "regressed": (ur < uk) * 1.0,
        }

    def intervals(mats):
        draws = 10000
        rng = np.random.default_rng(312654)
        s = len(d.SEEDS)
        weights = rng.multinomial(s, np.full(s, 1 / s), size=draws) / s
        keys = list(mats[d.TASKS[0]])
        sim = np.zeros((draws, len(keys)))
        pts = np.zeros(len(keys))
        for t, items in mats.items():
            matrix = np.stack([items[k] for k in keys], axis=-1) * 100
            n = matrix.shape[1]
            pts += matrix.mean((0, 1)) / len(mats)
            for j in range(0, draws, 250):
                w = weights[j : j + 250]
                cnt = rng.multinomial(n, np.full(n, 1 / n), size=len(w)) / n
                sim[j : j + len(w)] += np.einsum("bs,sbf->bf", w, cnt @ matrix) / len(
                    mats
                )

        def ci(x, point):
            return dict(pp=float(point), ci95=np.percentile(x, [2.5, 97.5]).tolist())

        result = {k: ci(sim[:, i], pts[i]) for i, k in enumerate(keys)}
        if "good_accuracy" in keys:
            i, j = keys.index("bad_accuracy"), keys.index("good_accuracy")
            valid = (sim[:, i] > 0) & (sim[:, j] < 0)
            result["crossing_pct"] = ci(
                100 * sim[valid, i] / (sim[valid, i] - sim[valid, j]),
                100 * pts[i] / (pts[i] - pts[j]),
            )
            result["crossings"] = int(valid.sum())
        return result

    return dict(
        report=hx(report), conflicts=intervals(paired), sample=intervals(utility)
    )


if __name__ == "__main__":
    out = {r: stats(r) for r in d.READERS}
    out.update(program=sha256_file(__file__), job=os.environ.get("SLURM_JOB_ID"))
    if OUT.exists():
        old = load_json(OUT)
        for r in d.READERS:
            assert old[r] == out[r]
    else:
        save_json(OUT, out)
    print("verified", hx(out))
