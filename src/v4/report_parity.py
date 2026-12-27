"""Verify matched enrollment, score parity and evaluate primary allocation forecasts."""

from collections import defaultdict
import argparse
import itertools
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import REPORT
from .parity import (
    location,
    reused,
    MANIFEST,
    DOMAINS,
    LEFT,
    RIGHT,
    PRIMARY,
    ARMS,
    PAIR_SEEDS,
    JOINT_SEEDS,
    input_banks,
)
from .published import panel as public
from .audit import Audit, fixed_choices
from .small_audit import design, run as audit_run, METRICS, SIZES

REPORT_PATH = REPORT / "parity"
SEED_KEYS = ("steps", "lr", "batch", "order", "prompt_digest", "valid", "tokens", "rank", "micro")
SCORES = [
    "first",
    "second",
    "mean",
    "first_use",
    "last_use",
    "choose_first",
    "conf",
    "agree",
    "fb_first",
    "fb_last",
    "stable",
    "conflict_acc",
    "conflict_gap",
    "mask_first",
    "mask_second",
    "mask_mean",
    "aligned_mean",
]


def read_one(mode, task, reader, arm, seed, banks):
    root = location(mode, task, reader, arm, seed)
    job = load_json(root / "complete.json")
    info = load_json(root / "training.json")
    assert job["mark"] == sha256_file(root / "training.json")
    assert (
        info["config"]
        == job["config"]
        == dict(
            mode=mode, task=task, reader=reader, arm=arm, seed=seed, enrollment=sha256_file(MANIFEST)
        )
    )
    if mode == "format":
        _, ref = reused(reader, arm, seed)
        assert info["from_format"] == ref
        signature = None
    else:
        stats = info["stats"]
        assert stats["adapter"] == sha256_file(root / "adapter/adapter_model.safetensors")
        assert stats["n"] == 800 and stats["steps"] == 100
        signature = hx([info["fit"], stats["init"], [stats[k] for k in SEED_KEYS]])
    tasks = DOMAINS if mode == "joint" else (task,)
    members = LEFT if mode == "format" else ("phi14", "o37")
    contexts = [0, 1] if mode == "format" else [0]
    data = {}
    text = {}
    cost = {}
    for t, m, c, j in itertools.product(tasks, members, contexts, (0, 1)):
        key = f"{t}_{m}_{j}_{c}"
        f = root / (key + ".json")
        assert sha256_file(f) == job["files"][key]
        v = load_json(f)
        p = banks[t]
        ids = [str(r["id"]) for r in p.rows]
        assert [r["id"] for r in v["scores"]] == ids
        assert v["meta"]["ids"] == hx(ids) and v["meta"]["mark"] == job["mark"]
        prob = np.array([r["probs"] for r in v["scores"]], float)
        pick = np.array([r["pick"] for r in v["scores"]], int)
        assert prob.shape == (len(ids), 2) and np.isin(pick, (0, 1)).all()
        assert (prob >= 0).all() and np.allclose(prob.sum(1), 1, atol=1e-6)
        assert np.all(prob.max(1) - prob[np.arange(len(ids)), pick] < 1e-6)
        pair = [m, RIGHT] if j == 0 else [RIGHT, m]
        labels = np.stack([p.ok[k] for k in pair], axis=1)
        for idx, row in enumerate(v["scores"]):
            assert row["k"] == 2 and row["passed"] == np.flatnonzero(labels[idx]).tolist()
            assert row["correct"] == labels[idx, pick[idx]]
        data[t, c, m, j] = ((pick == j).astype(int), prob[:, j])
        text[key] = v["meta"]["inputs"]
        cost[key] = [v["meta"]["tokens"], round(v["seconds"], 1)]
    assert set(job["files"]) == set(text)
    return (
        data,
        hx(text),
        signature,
        dict(meta=info, done=sha256_file(root / "complete.json"), test=hx(text), cost=cost),
    )


def decode(data, bank, t, c, member):
    x, y = bank.ok[member], bank.ok[RIGHT]
    v, w = bank.signal[member], bank.signal[RIGHT]
    sel, prob = [np.stack([data[t, c, member, s][j] for s in (0, 1)]) for j in (0, 1)]
    grades = np.where(sel, x, y)
    masked = np.where(v == w, grades, np.where(v, x, y))
    info = dict(
        first=grades[0],
        second=grades[1],
        mean=grades.mean(0),
        first_use=sel[0],
        last_use=sel[1],
        choose_first=(sel[0] + 1 - sel[1]) / 2,
        conf=np.maximum(prob, 1 - prob).mean(0),
        agree=(sel[0] == sel[1]).astype(float),
        fb_first=np.where(v, x, y),
        fb_last=np.where(w, y, x),
        stable=(grades[0] * grades[1]),
        conflict_acc=grades.mean(0),
        conflict_gap=(grades[0] - grades[1]) * (x - y),
        mask_first=masked[0],
        mask_second=masked[1],
        mask_mean=masked.mean(0),
        aligned_mean=np.where(prob.mean(0) >= 0.5, x, y),
    )
    assert set(info) == set(SCORES)
    return info, grades, sel


def gain(z, bank, t, c, before, after, orient):
    x, y, h = bank.ok[before], bank.ok[RIGHT], bank.ok[after]
    a, r, u = decode(z, bank, t, c, before)
    b, s, v = decode(z, bank, t, c, after)
    inherited, switch = fixed_choices(x, y, h, u, v)
    np.testing.assert_array_equal(inherited + switch, s - r)
    d = {
        k: orient * (b[k] - a[k])
        for k in (
            "first",
            "second",
            "mean",
            "mask_first",
            "mask_second",
            "mask_mean",
            "aligned_mean",
            "fb_first",
            "fb_last",
        )
    }
    for j in (0, 1):
        d[f"inherit{j}"] = orient * inherited[j]
        d[f"switch{j}"] = orient * switch[j]
    d["solo"] = orient * (h - x)
    d["coverage"] = orient * (np.maximum(h, y) - np.maximum(x, y))
    forecast = Audit(x, y, r).forecast(h)
    scaled = orient * (h - x).mean()
    predictions = dict(
        solo=np.repeat(scaled, 2),
        frequency=u.mean(1) * scaled,
        conditional=orient * forecast,
        observed=orient * (s - r).mean(1),
        retained=orient * inherited.mean(1),
        old=r.mean(1),
        preferred=u.mean(1),
        upper=orient * np.repeat((np.maximum(h, y) - np.maximum(x, y)).mean(), 2),
    )
    trials = tuple(np.array([r[j], s[j], u[j], v[j]], float) for j in (0, 1))
    return a, b, d, predictions, trials


def intstats(d, membership, weights, sw):
    """Paired cluster and seed draws of request means, with an optional stratum."""
    idx, mask = membership
    den = np.bincount(idx, weights=mask)
    sd = weights @ den
    count = d.shape[0]
    assert mask.sum() > 0
    nums = np.stack([np.bincount(idx, weights=col * mask) for col in d])
    full = nums.sum(1) / den.sum()
    draw = np.divide(((weights @ nums.T) * sw).sum(1), sd, out=np.full(len(sd), np.nan), where=sd > 0)
    leave = np.divide(
        nums.sum() - nums.sum(0),
        count * (den.sum() - den),
        out=np.full(len(den), np.nan),
        where=den.sum() > den,
    )
    return full * 100, draw * 100, leave * 100


def summary(point, draw, leave):
    ci = np.nanpercentile(draw, [0.3125, 0.625, 1.25, 2.5, 5, 95, 97.5, 98.75, 99.375, 99.6875])
    return dict(
        point=point.mean(),
        per_seed=point.tolist(),
        ci90=ci[[4, 5]].tolist(),
        ci95=ci[[3, 6]].tolist(),
        ci975=ci[[2, 7]].tolist(),
        ci9875=ci[[1, 8]].tolist(),
        ci99375=ci[[0, 9]].tolist(),
        loco=[float(np.nanmin(leave)), float(np.nanmax(leave))],
        valid_draws=int(np.isfinite(draw).sum()),
    )


def bootstrap(banks, layout, arms, series, seeds, draws):
    rng = np.random.default_rng(141304)
    n = len(seeds)
    sw = rng.multinomial(n, np.ones(n) / n, size=draws) / n
    weights = {}
    out = {}
    for t in sorted({v[0] for v in layout}):
        u, ix = np.unique(banks[t].cluster, return_inverse=True)
        weights[t] = (ix, rng.multinomial(len(u), np.ones(len(u)) / len(u), size=draws))
    # Generate in deterministic domain order so repeated draws have the same seed.
    armkeys = list(arms)
    if {"A", "B"}.issubset(armkeys):
        armkeys.append("A-B")
    for a in armkeys:
        result = {}
        sim = {}
        for i, (t, c, before, after, direction) in enumerate(layout):
            b = banks[t]
            ix, w = weights[t]
            for group in ("old", "new", "delta"):
                item = series[arms[0], i, group]
                for k in item:
                    key = f"{group}_{k}"
                    mask = np.ones(len(ix), float)
                    if k.startswith("conflict_"):
                        mask = (b.ok[before if group == "old" else after] != b.ok[RIGHT]).astype(float)
                    if a == "A-B":
                        val = np.stack(series["A", i, group][k]) - np.stack(series["B", i, group][k])
                    else:
                        val = np.stack(series[a, i, group][k])
                    tup = intstats(val, (ix, mask), w, sw)
                    sim[i, key] = tup
                    result[str(i) + "_" + key] = summary(*tup)
        same = layout[0][0] == layout[1][0]
        for i, k in sim:
            if i != 0:
                continue
            a0, b0, d0 = sim[0, k]
            a1, b1, d1 = sim[1, k]
            for sign in (1, -1):
                key = ("mean_" if sign == 1 else "allocation_") + k
                leave = (
                    (d0 + sign * d1) / 2
                    if same
                    else np.concatenate((d0 + sign * a1.mean(), a0.mean() + sign * d1)) / 2
                )
                result[key] = summary((a0 + sign * a1) / 2, (b0 + sign * b1) / 2, leave)
        out[a] = result
    return out


def setups(mode, task):
    if mode == "joint":
        assert task == "both"
        return [(t, 0, "phi14", "o37", -1) for t in DOMAINS]
    assert task in DOMAINS and mode == "format"
    return [(task, c, *PRIMARY[task], 1 if task == "bird" else -1) for c in (0, 1)]


def alternatives(data, bank, t):
    # Descriptive only. Use all ordered endpoints (including near-ties) without
    # sorting the analyses by the resulting performance of the reader.
    values = {}
    for m in LEFT:
        values[m] = {}
        for c in range(2):
            d, _, _ = decode(data, bank, t, c, m)
            values[m][c] = {
                k: 100 * float(v.mean()) for k, v in d.items() if not k.startswith("conflict")
            }
    out = {}
    for old, new in itertools.combinations(LEFT, 2):
        _, _, _, a, _ = gain(data, bank, t, 0, old, new, 1)
        _, _, _, b, _ = gain(data, bank, t, 1, old, new, 1)
        out[f"{old}_to_{new}"] = dict(
            solo_pp=100 * a["solo"][0],
            decision_pp={k: (50 * (v - b[k])).tolist() for k, v in a.items()},
        )
    return dict(endpoint=values, differences=out)


def envelope(banks, layout):
    out = []
    for t, _, before, after, sign in layout:
        p = banks[t]
        x, y, z = [p.ok[k] for k in (before, RIGHT, after)]
        out.append(
            dict(
                questions=len(x),
                clusters=len(set(p.cluster)),
                solver_counts=[int(u.sum()) for u in (x, y, z)],
                choice_states=[np.bincount(2 * v + y, minlength=4).tolist() for v in (x, z)],
                delta=float(sign * (z - x).mean()),
                old_rank=int(np.sign((x - y).sum())),
                joint_valid=[int((p.signal[k] * p.signal[RIGHT]).sum()) for k in (before, after)],
            )
        )
    return out


def allocation_predictions(a, b, same, old_rank):
    # D in pp of traffic. A known sign of the old quality gap can rescue
    # the accuracy heuristic when the solver pair is shared by both services.
    q = {k: 50 * (a[k] - b[k]) for k in a}
    q["pooled"] = np.zeros(2)
    if same:
        q["old_signed"] = old_rank * q["old"]
    q["old_reversed"] = -q["old"]
    truth = q["observed"]
    return dict(
        decision_pp={k: v.tolist() for k, v in q.items()},
        regret_pp={
            k: ((np.abs(truth) - truth * np.where(np.abs(v) < 1e-9, 0, np.sign(v))) / 2).tolist()
            for k, v in q.items()
        },
        per_service=[{k: (v * 100).tolist() for k, v in m.items()} for m in (a, b)],
    )


def trials(samples, env, layout, draws=2000):
    n0, n1 = [v["questions"] for v in env]
    t0, t1 = [v[0] for v in layout]
    assert layout[0][4] == layout[1][4]
    delta = tuple(v["delta"] for v in env)
    seed = int(hx(["pair_cost", t0, t1])[:8], 16)
    i = design(n0, seed, draws, SIZES)
    j = i if t0 == t1 else design(n1, seed + 1, draws, SIZES)
    out = {}
    for m in (*SIZES, None):
        indices = (None, None) if m is None else (i[:, :m], j[:, :m])
        record = defaultdict(list)
        for (arm, seed, slot), (left, right) in samples.items():
            v = audit_run(left, right, indices, delta, layout[0][4])
            if arm in ("A", "B"):
                record[slot].append(v)
            record[arm + "_" + slot].append(v)
        values = {}
        for key, arr in record.items():
            d = dict(zip(METRICS, np.mean(arr, axis=0).tolist()))
            if t0 == t1:
                d["old_signed"] = d[
                    {-1: "benefit_weak", 0: "coin", 1: "benefit_strong"}[env[0]["old_rank"]]
                ]
            values[key] = d
        out[str(m or "full")] = values
    return dict(draws=draws, sizes=list(SIZES), regret_pp=out)


def analyze(data, banks, layout, arms, seeds, draws=10000, small=True):
    counts = envelope(banks, layout)
    series = defaultdict(lambda: defaultdict(list))
    estimates = {}
    moves = {}
    samples = {}
    same = layout[0][0] == layout[1][0]
    for arm, j in itertools.product(arms, seeds):
        tag = f"{arm}_{j}"
        estimates_arm = []
        small_data = []
        z = data[arm, j]
        for i, (t, c, before, after, orient) in enumerate(layout):
            a, b, d, forecast, tr = gain(z, banks[t], t, c, before, after, orient)
            estimates_arm.append(forecast)
            small_data.append(tr)
            for group, row in (("old", a), ("new", b), ("delta", d)):
                for key, val in row.items():
                    series[arm, i, group][key].append(val)
        estimates[tag] = allocation_predictions(*estimates_arm, same, counts[0]["old_rank"])
        for slot, k in enumerate(("first", "second")):
            samples[arm, j, k] = tuple(v[slot] for v in small_data)
        if same:
            moves[tag] = alternatives(z, banks[layout[0][0]], layout[0][0])
    metrics = bootstrap(banks, layout, arms, series, seeds, draws)
    for arm in arms:
        for slot, k in enumerate(("first", "second")):
            np.testing.assert_allclose(
                metrics[arm]["allocation_delta_" + k]["per_seed"],
                [estimates[f"{arm}_{j}"]["decision_pp"]["observed"][slot] for j in seeds],
                atol=1e-10,
            )
    eq = {}
    if "A-B" in metrics:
        for prefix in ("mean", "0", "1"):
            for key, margin in [("old_first", 2), ("old_second", 2), ("old_mean", 1)]:
                name = prefix + "_" + key
                lo, hi = metrics["A-B"][name]["ci90"]
                eq[name] = bool(-margin < lo and hi < margin)
    return dict(
        counts=counts,
        estimates=estimates,
        moves=moves,
        metrics=metrics,
        old_equivalence=eq,
        trials=trials(samples, counts, layout) if small else None,
    )


def report(mode, task, reader, arms, seeds, draws):
    banks = input_banks()
    assert all(banks[t].hashes == load_json(MANIFEST)["public"][t]["sources"] for t in DOMAINS)
    layout = setups(mode, task)
    raw = {}
    docs = {}
    prompts = set()
    match = {}
    for j in seeds:
        stamp = set()
        if mode == "format":
            from .report_pair import read

            _, _, _, _, _, match[j], _ = read("pilot", "bird", reader, j, arms)
        for arm in arms:
            z, text, certificate, info = read_one(mode, task, reader, arm, j, banks)
            stamp.add(certificate)
            prompts.add(text)
            raw[arm, j] = z
            docs[f"{arm}_{j}"] = info
        assert len(stamp) == 1
        if mode == "joint":
            match[j] = stamp.pop()
    assert len(prompts) == 1
    for grade in ("success", "strict"):
        graded = (
            banks if grade == "success" else {t: public(t, (*LEFT, RIGHT), "strict") for t in DOMAINS}
        )
        r = analyze(raw, graded, layout, arms, seeds, draws)
        result = dict(
            reader=reader,
            task=task,
            mode=mode,
            layout=layout,
            grade=grade,
            draws=draws,
            enrollment=sha256_file(MANIFEST),
            seeds=seeds,
            arms=arms,
            matched=match,
            inputs=docs,
            **r,
        )
        name = f"{mode}_{task}_{reader}_{grade}_{'-'.join(arms)}_{len(seeds)}s"
        save_json(REPORT_PATH / (name + ".json"), result, overwrite=True)
        print(
            name,
            "old A-B equivalence",
            sum(r["old_equivalence"].values()),
            "/",
            len(r["old_equivalence"]),
        )
        for a, d in r["metrics"].items():
            m = d["allocation_delta_first"]
            print(
                a,
                "first",
                round(m["point"], 3),
                np.round(m["ci975"], 2),
                "second",
                round(d["allocation_delta_second"]["point"], 3),
                "old gap",
                round(d["mean_old_mean"]["point"], 3),
            )
        tab = r["trials"]["regret_pp"]["8"]["first"]
        print(
            "eight picks", *(round(tab[k], 3) for k in ("coin", "old_picks", "paired", "new_with_log"))
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("format", "joint"))
    p.add_argument("task", choices=(*DOMAINS, "both"))
    p.add_argument("reader")
    p.add_argument("--arms")
    p.add_argument("--n", type=int, choices=(1, 2, 3), default=3)
    args = p.parse_args()
    default = ARMS if args.mode == "joint" else ARMS[:2]
    arms = tuple(args.arms.split(",")) if args.arms else default
    assert len(set(arms)) == len(arms) and set(arms).issubset(default) and arms[:2] == ("A", "B")
    seeds = JOINT_SEEDS if args.mode == "joint" else PAIR_SEEDS
    report(args.mode, args.task, args.reader, arms, seeds[: args.n], 10000)
