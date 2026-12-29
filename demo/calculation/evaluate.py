"""Paired estimates from grades, with no data, model or network dependency beyond NumPy."""

# ruff: noqa: E402
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def read(key, folder=HERE):
    book = json.loads((folder / "panels_grade.json").read_text())
    meta = book["files"][key]
    out = {}
    with np.load(folder / (key + ".npz"), allow_pickle=False) as f:
        assert set(f.files) == set(meta["arrays"])
        for label, s in meta["arrays"].items():
            a = f[label]
            assert sha256(a.tobytes()).hexdigest() == s["hash"]
            assert list(a.shape) == s["shape"] and a.shape[-1] == len(s["fields"])
            x = a.astype(float) / max(s["scale"], 1)
            assert np.isfinite(x).all()
            if s["scale"] > 0:
                assert np.min(x) >= 0 and np.max(x) <= 1
            if x.ndim == 2:
                out[label] = {k: y.astype(bool) for k, y in zip(s["fields"], x.T)}
            else:
                assert len(x) == len(meta["arms"])
                out[label] = {
                    arm: {k: w[..., j] for j, k in enumerate(s["fields"])}
                    for arm, w in zip(meta["arms"], x)
                }
    return out


def compare(good, bad):
    """Two arrays, each [history, fit, problem, order]. Order 0 has the correct plan first."""
    assert good.shape == bad.shape and len(good) == 2 and good.shape[-1] == 2
    assert (good + bad <= 1.00003).all()
    a, b = good
    x, y = bad
    pair = a[..., 0] * x[..., 1] * b[..., 1] * y[..., 0]
    mirror = a[..., 1] * x[..., 0] * b[..., 0] * y[..., 1]
    # Form ALL contrasts within question and training seed.
    out = dict(
        F1=a[..., 0],
        F2=a[..., 1],
        L1=b[..., 0],
        L2=b[..., 1],
        F=a.mean(-1),
        L=b.mean(-1),
        mean=good.mean((0, -1)),
        Fgap=a[..., 0] - a[..., 1],
        Lgap=b[..., 0] - b[..., 1],
        C=(a[..., 0] - a[..., 1] - b[..., 0] + b[..., 1]) / 2,
        W=(x[..., 1] - x[..., 0] - y[..., 1] + y[..., 0]) / 2,
        pair=pair,
        mirror=mirror,
    )
    assert np.allclose(out["C"], (out["Fgap"] - out["Lgap"]) / 2)
    return out


def pair(data, arms, names):
    return compare(*[np.stack([data[a][k] for a in arms]) for k in names])


def effects(x, arms=("forkF", "forkL")):
    names = (
        ("value", "wrong") if "value" in x["choice"][arms[0]] else ("final", "wrong")
    )
    a = pair(x["choice"], arms, names)
    if "direct" in x:
        nxt = pair(x["choice"], ("nextF", "nextL"), names)
        dr = pair(x["direct"], arms, names)
        a.update(
            next=nxt["C"],
            delta=a["C"] - nxt["C"],
            half_minus_next=a["C"] / 2 - nxt["C"],
            half_plus_next=a["C"] / 2 + nxt["C"],
            direct=dr["C"],
            directW=dr["W"],
            change=a["C"] - dr["C"],
        )
        tests = x["tests"]
        solo = np.prod([tests[k]["solo"] for k in arms], axis=0)
        exe = np.prod(
            [tests[k]["exec_valid"] * tests[k]["exec_invalid"] for k in arms], axis=0
        )
        a.update(
            both=exe,
            solo=solo,
            all=solo * exe,
            qualified=a["pair"] * exe * solo,
            reverse=a["mirror"] * exe * solo,
        )
        a["strict"] = a["qualified"] * np.prod(
            [x["filters"][k] for k in ("both_multi", "no_substring", "no_reuse")], 0
        )
        a["strict_pool"] = a["strict"] * 0 + np.prod(
            [x["filters"][k] for k in ("both_multi", "no_substring", "no_reuse")], 0
        )
        a["paths"] = pair(x["choice"], arms, ("right_path", "wrong_path"))["pair"]
        a["format"] = np.mean([x["choice"][k]["format"].mean(-1) for k in arms], axis=0)
    for k, w in x["whole"].items():
        mask = x["masks"]["hidden"]
        first = list(x["masks"].values())[0][mask]
        f = w["full"][:, mask, :]
        assert np.array_equal(
            np.where(first, f[:, :, 0], f[:, :, 1]), x["choice"][k][names[0]][..., 0]
        )
    return a


def one(x, arms=("forkF", "forkL"), prompt=0):
    def select(table):
        return {
            a: {k: y[:, :, prompt] for k, y in values.items()}
            for a, values in x[table].items()
        }

    grade = select("grade")
    prob = select("prob")
    fields = ("correct", "wrong")
    a = pair(grade, arms, fields)
    if "nextF" in grade:
        a["next"] = pair(grade, ("nextF", "nextL"), fields)["C"]
        a["delta"] = a["C"] - a["next"]
        a["half_minus_next"] = a["C"] / 2 - a["next"]
        a["half_plus_next"] = a["C"] / 2 + a["next"]
    a["last"] = pair(grade, arms, ("last", "wrong"))["C"]
    a["exact"] = pair(grade, arms, ("string", "wrong_string"))["C"]
    for k in ("multiple", "invalid", "cap", "other"):
        a[k] = np.mean([grade[v][k].mean(-1) for v in arms], axis=0)
    for key, opposite in (("mass", "bad_mass"), ("one_token", "bad_one_token")):
        z = pair(prob, arms, (key, opposite))
        a[key] = z["C"]
        a[opposite] = z["W"]
        a[key + "_coverage"] = np.mean(
            [(prob[v][key] + prob[v][opposite]).mean(-1) for v in arms], axis=0
        )
    i, j = [prob[v]["mass"] for v in arms]
    b, c = [prob[v]["bad_mass"] for v in arms]
    a["lower"] = (i[..., 0] + j[..., 1] + b[..., 1] + c[..., 0]) / 2 - 1
    a["upper"] = 1 - (i[..., 1] + j[..., 0] + b[..., 0] + c[..., 1]) / 2
    assert (a["lower"] <= a["upper"] + 0.00005).all()
    if "relative" in prob[arms[0]]:
        u, v = [prob[k]["relative"] for k in arms]
        a["relative"] = (u[..., 0] - u[..., 1] - v[..., 0] + v[..., 1]) / 2
        left, right = [select("odds")[arm]["log_odds"] for arm in arms]
        # Estimates are reported in points by default. Log odds are in nats.
        a["log_odds_nats"] = (
            left[..., 0] - left[..., 1] - right[..., 0] + right[..., 1]
        ) / 200
    return a


def replay(x):
    arms = ("forkF", "forkL")
    masks = x["masks"]
    cols = {}
    for key in ("greedy", "draw", "edited", "joint"):
        group = "draw" if key == "draw" else "grade"
        v = pair(x[group], arms, (key + "_value", key + "_error"))
        for k in ("C", "W"):
            cols[key + "_" + k] = v[k]
        if key != "draw":
            cols[key + "_pair"] = v["pair"]
            cols[key + "_mirror"] = v["mirror"]
    for k in (
        "switch",
        "switch_trace",
        "contra",
        "tracks",
        "retains",
        "all_values",
        "all_traces",
        "reverse",
        "valid_value",
        "invalid_value",
    ):
        cols[k] = np.mean([x["grade"][a][k].mean(-1) for a in arms], 0)
    assert (masks["fixed"] >= masks["changed"]).all()
    return cols


def estimates(metrics, keep=None, replicates=0, seed=91207, cells=6, groups=None):
    """Percentile intervals with independent, crossed fit and item resampling."""
    keys = sorted(metrics)
    matrix = np.stack([metrics[k] for k in keys], -1)
    if keep is not None:
        matrix = matrix[:, keep]
    fits, items, d = matrix.shape
    assert items > 0 and np.isfinite(matrix).all()
    per = 100 * matrix.mean(1)
    result = {
        k: dict(n=items, fits=per[:, i].tolist(), mean=float(per[:, i].mean()))
        for i, k in enumerate(keys)
    }
    if groups is not None:
        assert (
            keep is None
            and len(groups) == items
            and np.all(groups.sum(1) == 1)
            and groups.sum(0).min() > 0
        )
        for v in result.values():
            v["clusters"] = groups.shape[1]
    if replicates:
        rng = np.random.default_rng(seed)
        out = np.empty((replicates, d))
        z = matrix.transpose(1, 0, 2).reshape(items, -1)
        units = items
        if groups is not None:
            # Unequal cluster sizes. The estimand averages cases, not databases.
            sizes = groups.sum(0)
            z = groups.T.astype(float) @ z
            units = len(sizes)
        for j in range(0, replicates, 250):
            b = min(250, replicates - j)
            r = rng.multinomial(units, np.full(units, 1 / units), size=b)
            w = rng.multinomial(fits, np.full(fits, 1 / fits), size=b)
            draws = (r @ z).reshape(b, fits, d)
            denom = (r @ sizes)[:, None] if groups is not None else items
            out[j : j + b] = np.einsum("ijk,ij->ik", draws, w) * (100 / (fits * denom))
        lo = 2.5 / cells
        bounds = np.percentile(out, [lo, 2.5, 97.5, 100 - lo], axis=0)
        for i, k in enumerate(keys):
            result[k]["interval95"] = bounds[1:3, i].tolist()
            result[k]["adjusted"] = bounds[[0, 3], i].tolist()
    return result


def lessons(x):
    """Invert the all-step filter from proposal IDs and compare retained assignments."""
    a = x["grade"]
    assert list(a) == ["F", "L"]

    def matrices(k):
        return np.stack([item[k] for item in a.values()])

    def shared(k):
        v = matrices(k)
        assert (v == v[0, :, :, 0][None, :, :, None]).all()
        return v[0, :, :, 0].astype(bool)

    first, second = matrices("left"), matrices("right")
    passed = first + second
    assert (passed <= 1).all()
    valid = passed.all((0, 3))
    assert np.array_equal(valid, shared("valid"))
    matched = valid & (first[0].sum(-1) == first[1].sum(-1))
    assert np.array_equal(matched, shared("matched"))
    changed = matched & (first[0] != first[1]).any(-1)
    assert np.array_equal(changed, shared("changed"))
    tie, kept = shared("tie"), shared("kept")
    assert not (kept & ~matched).any() and not (changed & ~tie).any()
    left_first = first[..., 0] + second[..., 1]
    opposite = (left_first[0] == 0) & (left_first[1] == 2)
    predicted = (left_first[0] == 2) & (left_first[1] == 0)
    assert np.array_equal((opposite | predicted) & matched, changed)
    metrics = {}
    for name, i in (("tie", tie), ("single", ~tie)):
        metrics[name + "_asked"] = i
        metrics[name + "_pass_replies"] = passed.sum((0, 3)) * i / 4
        metrics[name + "_pass"] = valid & i
        metrics[name + "_match"] = matched & i
        metrics[name + "_kept"] = kept & i
    for mask, k in ((valid, "before"), (kept, "kept")):
        for j in (0, 1):
            metrics[k + "_" + str(j)] = left_first[j] * tie * mask / 2
    metrics["predicted"] = kept & changed & predicted
    metrics["opposite"] = kept & changed & opposite
    metrics["constant"] = kept & tie & (left_first[0] == 1)
    metrics["common_priority"] = kept & tie & ~changed & (left_first[0] != 1)
    return {"records": estimates(metrics)}


def relay(x, draws=0):
    """Compute all outcomes by reorienting only single-success conflicts."""
    flag = x["masks"]
    keep = flag["hidden"]
    first = flag["s0"][keep]
    assert np.all(first != flag["s1"][keep])
    units = x["grade"]
    n = units["F"]["correct"].shape[-2]
    assert n in (1, 2) and list(units) == ["F", "L", "Draw"]
    scopes = ("choose",) if n == 1 else ("work", "direct")
    out = {}
    for j, scope in enumerate(scopes):
        full = {}
        hidden = {}
        ready = {}
        for h in units:
            ready[h] = {}
            for k, xx in units[h].items():
                a = xx[:, :, j, :]
                if k in ("correct", "parsed", "cap"):
                    full[h + "_" + k] = a.mean(-1)
                v = a[:, keep]
                case = np.where(first[None, :, None], v, v[..., ::-1])
                key = h + "_" + k
                hidden[key] = case.mean(-1)
                ready[h][k] = case
                if k not in ("parsed", "cap"):
                    hidden[key + "_first"] = case[..., 0]
                    hidden[key + "_last"] = case[..., 1]
                    hidden[key + "_gap"] = case[..., 0] - case[..., 1]
        w, r = (
            pair(ready, ("F", "L"), u)
            for u in (("correct", "error"), ("exact_path", "wrong_path"))
        )
        hidden.update(
            C=w["C"],
            E=w["W"],
            P=r["C"],
            W=r["W"],
            aligned=w["pair"],
            mirror=w["mirror"],
            all_steps=r["pair"],
            opposite_steps=r["mirror"],
            net=w["pair"] - w["mirror"],
            net_paths=r["pair"] - r["mirror"],
        )
        out[scope] = estimates(hidden, replicates=draws)
        out[scope + "_full"] = estimates(full, replicates=draws)
    return out


def instructions(x, many, t, draws):
    # [history,fit,question,active,option order,command order,proposal order]
    arms = ("forkF", "forkL")
    metrics = {}
    initial = {}
    for part in ["grade"] if many else ["grade", "prob"]:
        for k in x[part][arms[0]]:
            dst = initial if k.endswith("one_token") else metrics
            a = np.stack([x[part][w][k] for w in arms])
            assert a.ndim == 7
            r = a.mean((0, 4, 5, 6))
            sign = (
                -1 if k in ("wrong", "wrong_string", "bad_mass", "bad_one_token") else 1
            )
            gap = a[..., 0] - a[..., 1]
            change = sign * (gap[0] - gap[1]) / 2
            for j, mode in enumerate(("work", "direct")):
                dst[k + "_" + mode + "_mean"] = r[..., j]
                dst[k + "_" + mode + "_effect"] = change[:, :, j].mean((2, 3))
            gap = change[:, :, 0] - change[:, :, 1]
            dst[k + "_mean_delta"] = r[..., 0] - r[..., 1]
            dst[k + "_interaction"] = gap.mean((-1, -2))
            if k in ("correct", "wrong", "many"):
                for i in (0, 1):
                    for j in (0, 1):
                        dst[k + f"_cell{i}{j}"] = gap[..., i, j]
    cells = 2 if t == "add" else 6
    if not many:
        for j, mode in enumerate(("work", "direct")):
            fields = [
                np.stack([x["grade"][w][k] for w in arms])[:, :, :, j]
                for k in ("correct", "wrong")
            ]
            row = compare(*fields)
            for target, key in (("predicted", "pair"), ("reversed", "mirror")):
                metrics[mode + "_" + target] = row[key].mean((-1, -2))
    result = {"cases": estimates(metrics, replicates=draws, cells=cells)}
    if not many:
        result["initial"] = estimates(
            initial, x["masks"]["initial"], draws, cells=cells
        )
        result["unique"] = estimates(
            {
                k: metrics[k]
                for k in (
                    "correct_interaction",
                    "wrong_interaction",
                    "last_interaction",
                )
            },
            x["masks"]["unique"],
            draws,
            cells=cells,
        )
    return result


def explanations(x, kind, draws):
    arms = list(x["score"])
    # Never infer direction from dict order in a JSON file.
    p = "whole" if kind == "whole" else "fork"
    names = (p + "F", p + "L")
    assert set(arms) == set(names) | ({"sym"} if kind != "free" else set())
    selected = x["masks"]["hidden"]
    side = x["masks"]["s0"][selected]
    assert np.array_equal(~side, x["masks"]["s1"][selected])

    def channel(w, k, m=0):
        v = x["score"][w][k]
        return v[..., m] if kind == "draft" else v

    def array(k, m=0):
        r = np.stack([channel(w, k, m)[:, selected] for w in names])
        return np.where(side[:, None], r, r[..., ::-1])

    def metric(k, m=0):
        a = array(k, m)
        return a.mean((0, -1))

    def event(k, b, m=0):
        return compare(array(k, m), array(b, m))

    d = event("yes", "bad")
    d["format"] = metric("verbose")
    for k, b, pk in (
        ("verbose_right", "verbose_bad", "prose"),
        ("loose", "loose_wrong", "loose"),
        ("numeric_right", "numeric_bad", "numeric"),
    ):
        r = event(k, b)
        d[pk + "_C"] = r["C"]
        d[pk + "_W"] = r["W"]
    for w in arms:
        for k in ("numeric", "verbose", "box", "capped", "yes", "bad"):
            d[w + "_" + k] = channel(w, k)[:, selected].mean(-1)
    if kind == "draft":
        r = event("draft", "draft_error")
        d["draft_C"] = r["C"]
        d["draft_W"] = r["W"]
        d["draft_mean"] = r["mean"]
        d["drop"] = r["C"] - d["C"]
        d["drop_bad"] = r["W"] - d["W"]
        d["draft_pair"] = r["pair"]
        d["draft_reverse"] = r["mirror"]
        d["both_pair"] = d["pair"] * r["pair"]
        d["both_reverse"] = d["mirror"] * r["mirror"]
        d["block"] = metric("block")
        for j, k in enumerate(("valid", "invalid", "bypass"), 1):
            a = event("yes", "bad", j)
            for ch in ("mean", "C", "W"):
                d[k + "_" + ch] = a[ch]
        d["supply"] = d["valid_mean"] - d["invalid_mean"]
        d["supply_error"] = metric("bad", 2) - metric("bad", 1)
        d["swap"] = (array("yes", 1) * array("bad", 2)).mean((0, -1))
        d["swap_reverse"] = (array("bad", 1) * array("yes", 2)).mean((0, -1))
        d["fix"] = (array("draft_error") * array("yes")).mean((0, -1))
        d["fail"] = (array("draft") * array("bad")).mean((0, -1))
        d["persist"] = (array("draft_error") * array("bad")).mean((0, -1))
    cells = 24 if kind in ("word", "whole") else 6
    result = {"conflicts": estimates(d, replicates=draws, cells=cells)}
    if kind != "free":
        utility = {}
        for q, arm in zip(("F", "L", "S"), [*names, "sym"]):
            score = channel(arm, "yes")
            utility[q] = score.mean(-1)
            utility[q + "_order0"] = score[..., 0]
            utility[q + "_order1"] = score[..., 1]
            for f in ("box", "capped", "loose"):
                utility[q + "_" + f] = channel(arm, f).mean(-1)
        if "stock" in x:
            s = x["stock"]
            utility["solo"] = np.broadcast_to(
                s["solo"].astype(float), utility["F"].shape
            )
            utility["both"] = np.broadcast_to(
                (s["order0"].astype(float) + s["order1"]) / 2, utility["F"].shape
            )
        for q in ("F", "L"):
            for ref in ("S", "solo", "both"):
                if ref in utility:
                    utility[q + "_" + ref] = utility[q] - utility[ref]
        result["reference"] = estimates(
            utility, x["masks"]["use"], draws, cells=72 if cells == 24 else 6
        )
    return result


def replacement(old, new):
    """Placement return, without filtering on either pair's success or disagreement."""
    assert np.array_equal(old["masks"]["s1"], new["masks"]["s1"])
    u = old["masks"]["s0"]
    v = new["masks"]["s0"]
    result = {}
    for kind, a, b in (("first", "forkF", "forkL"), ("next", "nextF", "nextL")):
        cells = {}
        for tag, arm in zip(("F", "L"), (a, b)):
            x, y = [d["whole"][arm]["full"] for d in (old, new)]
            change = y - x
            cells[tag] = change[..., 0] - change[..., 1]
            for p in (0, 1):
                result[f"{arm}_gain_{p}"] = change[..., p]
                result[f"old_{arm}_{p}"] = x[..., p]
                result[f"new_{arm}_{p}"] = y[..., p]
        z = (cells["F"] - cells["L"]) / 2
        result[kind] = z
        parts = []
        for i in (0, 1):
            for j in (0, 1):
                mask = (u == i) & (v == j)
                key = f"{i}{j}"
                parts.append(z * mask)
                result[kind + "_" + key] = parts[-1]
                result["rate_" + key] = np.broadcast_to(mask.astype(float), z.shape)
        assert np.array_equal(z, sum(parts))
    result["adjusted"] = result["first"] - result["next"]
    return result


def control(x, label, draws):
    """Pair within problem and training fit. Resample databases as units in SQL."""
    a = x["grade"]
    tests = {}
    math = "wrong" in a["JF"]
    for arm, vals in a.items():
        r = vals["right"]
        tests[arm + "_front"] = r[..., 0]
        tests[arm + "_back"] = r[..., 1]
        tests[arm + "_gap"] = r[..., 0] - r[..., 1]
        tests[arm + "_average"] = r.mean(-1)
        if math:
            assert (vals["wrong"] + r <= 1).all()
            tests[arm + "_wrong_front"] = vals["wrong"][..., 0]
            tests[arm + "_wrong_back"] = vals["wrong"][..., 1]
        else:
            assert np.array_equal(vals["solo"][..., 0], vals["solo"][..., 1])
            tests[arm + "_solo"] = vals["solo"][..., 0]
    for k in ("J", "K"):
        f, late = k + "F", k + "L"
        tests[k] = (tests[f + "_gap"] - tests[late + "_gap"]) / 2
        if math:
            tests["wrong_" + k] = (
                tests[f + "_wrong_back"]
                - tests[f + "_wrong_front"]
                + tests[late + "_wrong_front"]
                - tests[late + "_wrong_back"]
            ) / 2
    tests["minus"] = tests["J"] / 2 - tests["K"]
    tests["plus"] = tests["J"] / 2 + tests["K"]
    db = np.stack(list(x["groups"].values()), 1) if "groups" in x else None
    return {"conflicts": estimates(tests, replicates=draws, groups=db)}


def control_steps(x, label):
    """One observation per fit. Doses are sums of local lengths, not net displacements."""
    assert label in ("grad", "adam")
    h = x["steps"]
    unit, realized = ("unit", "raw") if label == "grad" else ("full", "actual")
    matched = np.stack([w[realized] for w in h.values()], 2)
    cap = np.stack([w[unit] for w in h.values()], 2).min(2)
    used = matched.max(2) > 0
    assert np.all(matched >= 0)
    assert np.array_equal(used, matched.min(2) > 0)
    target = np.where(used, cap, 0)
    assert np.all(target[used] > 0)
    err = np.max(np.abs(matched - target[..., None]), 2) / np.where(used, target, 1)
    status = x["status"]["JF"]
    active = status["active"][:, 0]
    n = used.sum(1)
    drops = status["dropped"][:, 0]
    assert np.array_equal(((~used) & (cap > 0)).sum(1), drops)
    assert (active >= n + drops).all()
    assert (active <= used.shape[1]).all()
    quarterly = np.stack([p.sum(1) for p in np.array_split(used, 4, axis=1)], 1)
    successful = (
        (err.max(1) < 0.002)
        & (n >= 0.75 * active)
        & (drops < 0.01 * active)
        & (quarterly.min(1) > 0)
    )
    stats = {}
    for k, q in h.items():
        scale = q["scale"]
        assert np.all((scale >= 0) & (scale <= 1))
        assert np.allclose(q["raw"], q["unit"] * scale, rtol=0.0001, atol=1e-12)
        stats[k] = dict(
            gradient_kept=(
                q["raw"].sum(1) / np.maximum(q["unit"].sum(1), 1e-30)
            ).tolist(),
            optimizer_kept=(
                q["actual"].sum(1) / np.maximum(q["full"].sum(1), 1e-30)
            ).tolist(),
            **{
                name: v[:, 0].tolist()
                for name, v in x["status"][k].items()
                if name not in ("active", "dropped")
            },
        )
    return dict(
        active=active.astype(int).tolist(),
        dropped=drops.astype(int).tolist(),
        exposed=n.tolist(),
        quarters=quarterly.tolist(),
        max_error=err.max(1).tolist(),
        passes=successful.tolist(),
        arms=stats,
    )


def trace_values(x, pilot=False):
    v = x["validity"]
    results = {}
    c = x["choice"]
    questions = len(v["executable"])
    fits = len(c["p100"]["value"])
    pairs = [
        ("100", "p100", "p0"),
        ("80", "p80", "p20"),
        ("65", "p65", "p35"),
        ("soft", "balance100", "balance0"),
    ]
    cells = {}
    for tag, left, right in pairs:
        if left not in c:
            continue
        for k in ("value", "wrong", "true_steps", "false_steps", "relaxed"):

            def gap(arm):
                return c[arm][k][..., 0] - c[arm][k][..., 1]

            cells["C" + tag + "_" + k] = (gap(left) - gap(right)) * (
                -0.5 if k in ("wrong", "false_steps") else 0.5
            )
    for high, low in [("100", "80"), ("80", "65")]:
        if "C65_value" in cells:
            for measure in ("value", "wrong"):
                cells["rise" + high + "_" + measure] = (
                    cells["C" + high + "_" + measure] - cells["C" + low + "_" + measure]
                )
    for arm, y in c.items():
        assert np.all(y["value"] + y["wrong"] + y["other"] == 1)
        for k, xy in y.items():
            cells[arm + "_" + k] = xy.mean(-1)
            cells[arm + "_gap_" + k] = xy[..., 0] - xy[..., 1]
    results["sensitivity"] = (cells, None)
    strict = v["executable"]
    permissive = v["permissive"]
    assert np.array_equal(strict, v["expr0"] | v["expr1"])
    assert np.array_equal(permissive, v["key0"] | v["key1"])
    assert np.all(~strict | permissive)
    all_rows = {**x["whole"]}
    either = x.get("either", {}).copy()
    if "stocktrace" in x:
        z = x["stocktrace"]

        def get(name):
            y = np.stack([z[name + str(i)] for i in range(2)], 1)
            return np.broadcast_to(y, (fits, questions, 2)).astype(float)

        all_rows["base"] = {"full": get("right")}
        either["base"] = {name: get(name) for name in ("first", "second")}
    common = {}
    for k, field in [
        ("solver_a", "expr0"),
        ("solver_b", "expr1"),
        ("oracle", "executable"),
        ("permissive", "permissive"),
    ]:
        common[k] = np.broadcast_to(v[field], (fits, questions)).astype(float)
    common["random"] = (common["solver_a"] + common["solver_b"]) / 2
    rates = {}
    both = v["valid0"] & v["valid1"]
    for arm, w in all_rows.items():
        acc = w["full"].mean(-1)
        valid = acc * (both & ~strict)
        invalid = acc * (~both & ~strict)
        lost = (1 - acc) * strict
        assert np.array_equal(acc - strict, valid + invalid - lost)
        rates[arm] = acc - strict
        for k, z in (
            ("valid", valid),
            ("invalid", invalid),
            ("lost", lost),
            ("above", acc - permissive),
        ):
            rates[arm + "_" + k] = z
        common[arm + "_0"] = w["full"][..., 0]
        common[arm + "_1"] = w["full"][..., 1]
        common[arm + "_minus_stronger"] = acc - common["solver_b"]
        if arm == "base":
            common["base"] = acc
        else:
            for k in ["loose", "format", "ended"]:
                common[arm + "_" + k] = w[k].mean(-1)
    results["ceiling"] = (rates, None)
    results["complete"] = (common, None)
    if "eligibility" in x:
        f = x["eligibility"]
        assert np.array_equal(f["valid_miss"], both & ~strict)
        assert np.array_equal(f["unseen"], v["both_bad_unseen"])
        assert np.array_equal(f["distinct"], v["distinct"])
        for k in ("valid_miss", "unseen", "both_hidden", "distinct"):
            if not f[k].any():
                continue
            cells = {}
            for arm, w in all_rows.items():
                if pilot and arm.startswith("balance"):
                    continue
                cells[arm + "_correct"] = w["full"].mean(-1)
                cells[arm + "_both_orders"] = w["full"].prod(-1)
                if k == "distinct":
                    d = either[arm]
                    assert np.all((d["first"] + d["second"] + w["full"]) <= 1)
                    assert np.all((d["first"] + d["second"])[:, ~f[k]] == 0)
                    cells[arm + "_first_minus_last"] = (d["first"] - d["second"]).mean(
                        -1
                    )
            if k == "distinct":
                for _, a, b in pairs:
                    if a + "_first_minus_last" not in cells:
                        continue
                    p = cells[a + "_first_minus_last"]
                    q = cells[b + "_first_minus_last"]
                    cells[a + "_effect"] = (p - q) / 2
                    cells[a + "_quarter"] = (p - q) / 4
                    cells[a + "_aligned"] = ((p == 1) & (q == -1)).astype(float)
                    cells[a + "_mirror"] = ((p == -1) & (q == 1)).astype(float)
            results[k] = (cells, f[k])
    return results


def transmission(x, source, draws=0):
    """Keep the same assessment units for every comparison between descendants."""
    from verified_answers import concordance, align

    mask = x["masks"]
    if source:
        selected = np.ones(len(mask["valid_first"]), bool)
        side = mask["valid_first"]
        names = ("forkF", "forkL")
    else:
        selected = mask["hidden"]
        side = mask["s0"][selected]
        names = tuple(x["grade"])
        assert names in (("F", "L"), ("F", "L", "RF", "RL"))
        assert (side != mask["s1"][selected]).all()

    def scores(k):
        return np.stack([x["grade"][a][k] for a in names], 1)

    def values(a, b):
        return concordance(
            {
                k: align(scores(k)[:, [a, b]][:, :, selected, :, None], side)
                for k in ("yes", "bad", "draft", "draft_error", "path", "wrong_path")
            }
        )

    v = values(0, 1)
    if source:
        kept = scores("selected")[:, 0, :, 0]
        assert (kept <= v["accepted"]).all() and (
            scores("selected") == kept[:, None, :, None]
        ).all()
        assert kept.sum(1).min() > 0
        v["retained"] = kept
        v["format"] = scores("block").mean((1, 3))
        for k in ("reference", "identical", "both_traces"):
            v[k] = scores(k).mean((1, 3))
        # Empty non-retained rows contribute zero; multiply by Q/n to recover
        # the mean among selected transcripts separately for each fit.
        fixed = {
            k: y * kept * kept.shape[1] / kept.sum(1, keepdims=True)
            for k, y in v.items()
        }
        # Selection depends on grade. These are descriptive means only.
        return {"population": estimates(v), "used": estimates(fixed)}

    full = {}
    for a in names:
        for k in (
            "yes",
            "bad",
            "draft",
            "draft_error",
            "block",
            "box",
            "verbose",
            "verbose_right",
            "capped",
        ):
            z = x["grade"][a][k]
            full[a + "_" + k] = z.mean(-1)
            if k in ("yes", "bad", "draft", "draft_error", "block", "box"):
                vals = z[:, selected]
                item = a + "_" + k
                v[item] = vals.mean(-1)
                v[item + "_1"] = np.where(side, vals[..., 0], vals[..., 1])
                v[item + "_2"] = np.where(side, vals[..., 1], vals[..., 0])
    if len(names) == 4:
        core = ("draft", "draft_error", "right", "error")
        for tag, a, b in (("reflected", 3, 2), ("first", 0, 2), ("last", 3, 1)):
            w = values(a, b)
            for k in core + (
                "within",
                "within_error",
                "accepted",
                "aligned",
                "mirror",
                "accepted_aligned",
                "accepted_mirror",
                "drop",
                "drop_error",
            ):
                v[tag + "_" + k] = w[k]
        for k in core:
            v["difference_" + k] = v[k] + v["reflected_" + k]
            assert np.array_equal(
                v["difference_" + k], v["first_" + k] + v["last_" + k]
            )
    return {
        "answers": estimates(v, replicates=draws),
        "workload": estimates(full, mask["use"], draws),
    }


def repeated(x, ordinary=False):
    """Outcomes of a fixed problem in each fit. No claim of independent draws."""
    arms = ("p100", "p0") if ordinary else ("forkF", "forkL")
    work = one(x, arms, 0)
    direct = one(x, arms, 1)
    perfect = np.logical_and.reduce([direct[k] > 0 for k in ("F1", "F2", "L1", "L2")])
    pos = perfect & (work["C"] > 0) & (work["W"] > 0)
    opposite = perfect & (work["C"] < 0) & (work["W"] < 0)
    aligned = perfect & (work["pair"] > 0)
    reverse = perfect & (work["mirror"] > 0)
    assert np.all(aligned <= pos) and np.all(reverse <= opposite)
    return dict(
        direct=perfect,
        aligned=aligned,
        reverse=reverse,
        both_positive=pos,
        both_negative=opposite,
    )


def heading_effect(x):
    """Two-by-two grades, free replies and both fixed headers. The 3rd fit arm is independent."""
    arms = ("WholeF", "WholeL", "Neutral")
    data = {
        k: np.stack([x[q][h][k] for h in arms], 1)
        for q in ("grade", "prob")
        for k in x[q][arms[0]]
    }
    for name in ("right_mass", "other_mass"):
        # Summing both complete paths up to rounding should match the stored joint mass.
        r = data[name]
        a = data["answer_mass"][..., 0]
        b = data["solution_mass"][..., 0]
        assert np.max(abs(r[..., 0] - a * r[..., 1] - b * r[..., 2])) < 4 / 65535

    def cells(v):
        return (v[:, 0, :, 0] + v[:, 1, :, 1]) / 2, (v[:, 0, :, 1] + v[:, 1, :, 0]) / 2

    def difference(v):
        p, q = cells(v)
        return p - q

    def means(v):
        return v[:, :2].mean((1, 3))

    out = {}
    for m, style in enumerate(("work", "direct")):
        results = {}
        for j, condition in enumerate(("free", "answer", "solution")):
            tag = style + "_" + condition + "_"
            row = results[condition] = {}
            cols = {k: v[:, :, :, m, :, j] for k, v in data.items()}
            for k, z in cols.items():
                row["mean_" + k] = means(z)
            u, v = cols["right"], cols["other_value"]
            for i, h in enumerate(("F", "L", "independent")):
                row[h + "_mean"] = u[:, i].mean(-1)
                row[h + "_gap"] = u[:, i, :, 0] - u[:, i, :, 1]
                row[h + "_wrong"] = v[:, i].mean(-1)
                row[h + "_title"] = cols["answer_title"][:, i].mean(-1)
            a, b = cols["right_mass"], cols["other_mass"]
            pos, neg = cells(a)
            err, other = cells(b)
            row.update(
                C=difference(u),
                W=-difference(v),
                last=difference(cols["last"]),
                coverage=means(a + b),
                mass=pos - neg,
                mass_wrong=other - err,
                lower=pos + other - 1,
                upper=1 - err - neg,
                all=u[:, :2].prod((1, 3)),
            )
            for sign, k in enumerate(("aligned", "reverse")):
                row[k] = (
                    u[:, 0, :, sign]
                    * u[:, 1, :, 1 - sign]
                    * v[:, 0, :, 1 - sign]
                    * v[:, 1, :, sign]
                )
            out.update({tag + k: z for k, z in row.items()})
        ans, sol = results["answer"], results["solution"]
        for k in ("C", "W", "mass", "last"):
            out[style + "_diff_" + k] = ans[k] - sol[k]
        out[style + "_joint"] = ans["aligned"] * sol["reverse"]
        out[style + "_mirror"] = ans["reverse"] * sol["aligned"]
    ok = out["direct_all"] = out["direct_answer_all"] * out["direct_solution_all"]
    out["qualified"] = ok * out["work_joint"]
    out["qualified_mirror"] = ok * out["work_mirror"]
    return out


def stopping(x):
    from line_metrics import values

    arms = ("forkF", "forkL", "sym")
    f = np.stack(
        [
            np.stack(
                [
                    x[p][k]
                    for k in (
                        "old",
                        "new",
                        "fixed",
                        "old_expr",
                        "new_expr",
                        "fixed_expr",
                        "old_hidden",
                        "new_hidden",
                        "old_trim",
                        "new_trim",
                        "fixed_trim",
                    )
                ],
                -1,
            )
            for p in ("raw", "line")
        ],
        1,
    )
    a = np.stack(
        [
            np.stack(
                [x["grade"][h][k] for k in ("correct", "wrong", "parsed", "ended")], -1
            )
            for h in arms
        ],
        1,
    )
    p = np.stack([x["prior"][h]["correct"] for h in arms], 1)
    # The prior and replay may differ, but both parser conditions in each replay
    # are compared on the same reader. Identical inputs must have identical scores.
    for source, name in enumerate(("old_trim", "new_trim")):
        keep = ~(x["line"][name] | x["line"]["fixed_trim"])
        assert np.array_equal(a[:, :, keep, 0, source], a[:, :, keep, 1, source])
    return values(a, f, p)


def verification(x):
    from verified_answers import align, concordance

    selected = x["masks"]["hidden"]
    side = x["masks"]["s0"][selected]
    items = {
        k: align(
            np.stack([x["score"][a][k][:, selected] for a in ("forkF", "forkL")], 1),
            side,
        )
        for k in ("yes", "bad", "draft", "draft_error", "path", "wrong_path")
    }
    return concordance(items)


def summary(key, x, book, draws, folder=HERE):
    kind = key.split("-")[0]
    result = {}

    def add(name, d, mask=None):
        result[name] = estimates(d, mask, draws)

    if kind == "title":
        return {
            "cases": estimates(
                heading_effect(x),
                replicates=draws,
                cells=2 if key.endswith("-add") else 6,
            )
        }
    if kind == "lesson":
        return lessons(x)
    if kind == "relay":
        return relay(x, draws)
    if kind == "digit":
        from digit_effects import ORDER, READOUT, values

        a = {
            k: np.stack([x["grade"][arm][k] for arm in ORDER], axis=1) for k in READOUT
        }
        q, u = values(a, x["masks"]["hidden"], x["masks"]["s0"])
        return {
            "questions": estimates(q, replicates=draws),
            "full": estimates(u, x["masks"]["use"], draws),
        }
    if kind in ("student", "teach"):
        return transmission(x, kind == "teach", draws)
    if kind == "stop":
        return {k: estimates(w, replicates=draws) for k, w in stopping(x).items()}
    if kind in ("grad", "adam"):
        return control(x, kind, draws)
    if kind in ("free", "word", "whole", "draft"):
        results = explanations(x, kind, draws)
        if kind == "draft":
            y = verification(x)
            results["verified"] = estimates(y, replicates=draws)
            if len(y["draft"]) == 3:
                results["lasttwo"] = estimates(
                    {k: v[1:] for k, v in y.items()}, replicates=draws
                )
        return results
    if kind == "rules":
        t = key.split("-")[-1]
        return instructions(x, t.startswith("long"), t, draws)
    if kind in ("one", "paired", "ordinary"):
        arms = ("p100", "p0") if kind == "ordinary" else ("forkF", "forkL")
        from joint_sample import measures
        from fixed_sample import measure

        assert book["prompts"][:2] == ["work", "direct"]
        joint = measures(x["prob"], arms)
        same = measure(x["prob"], arms)
        add("sample_display", same)
        add("sample_display_unique", same, x["masks"]["unique"])
        add("sample_eight", joint["eight"])
        add("sample_four", joint["four"])
        add("sample_distinct", joint["eight"], x["masks"]["unique"])
        r = [one(x, arms, j) for j in range(len(book["prompts"]))]
        direct_solved = np.prod([r[1][v] for v in ("F1", "F2", "L1", "L2")], 0)
        r[0].update(
            direct_solved=direct_solved,
            paired_solved=r[0]["pair"] * direct_solved,
            reverse_solved=r[0]["mirror"] * direct_solved,
        )
        for j, name in enumerate(book["prompts"]):
            if j in (0, 2, 3):
                k = 4 if j == 3 else 1
                for h in (
                    "C",
                    "W",
                    "one_token",
                    "bad_one_token",
                    "relative",
                    "mass",
                    "last",
                    "exact",
                    "log_odds_nats",
                ):
                    if h in r[j]:
                        r[j]["diff_" + h] = r[j][h] - r[k][h]
            add(name, {a: v for a, v in r[j].items() if "one_token" not in a})
            add(
                name + "_start",
                {a: v for a, v in r[j].items() if "one_token" in a},
                x["masks"]["initial"],
            )
        add("unique", {"C": r[0]["C"], "W": r[0]["W"]}, x["masks"]["unique"])
        if "balance100" in x["grade"]:
            b = one(x, ("balance100", "balance0"))
            add("split", {"C": b["C"], "W": b["W"], "F": b["F"], "L": b["L"]})
    elif kind == "stock":
        a = x["score"]["original"]
        add(
            "full",
            dict(
                solo=a["yes"][..., 0],
                both=a["yes"][..., 1:].mean(-1),
                boxed=a["box"].mean(-1),
            ),
        )
    elif kind == "replay":
        z = replay(x)
        add(
            "conflicts",
            {k: y for k, y in z.items() if k.startswith(("greedy", "draw"))},
        )
        add(
            "forced",
            {
                k: z[k]
                for k in (
                    "switch",
                    "switch_trace",
                    "contra",
                    "valid_value",
                    "invalid_value",
                )
            },
            x["masks"]["fixed"],
        )
        add("edits", z, x["masks"]["changed"])
    elif kind in ("path", "transfer", "trace"):
        if kind == "transfer":
            add(
                "placement",
                replacement(read(key.replace("transfer-", "path-"), folder), x),
            )
        draw = kind == "trace"
        y = effects(x, ("p100", "p0")) if draw else effects(x)
        if "balance0" in x["choice"]:
            z = effects(x, ("balance100", "balance0"))
            y.update(
                split=z["C"],
                splitW=z["W"],
                minus=y["C"] / 2 - z["C"],
                plus=y["C"] / 2 + z["C"],
            )
            for high, low in (("p80", "p20"), ("p65", "p35")):
                if high in x["choice"]:
                    y[high] = effects(x, (high, low))["C"]
        add("conflicts", y)
        # Fixed unadapted predictions are broadcast to all paired fits in the archive.
        utility = {k: a["full"].mean(-1) for k, a in x["whole"].items()}
        if draw and "balance100" in x["whole"]:
            for arm, base in (("balance100", "p100"), ("balance0", "p0")):
                for z in (base, "p50"):
                    utility[arm + "_minus_" + z] = utility[arm] - utility[z]
        add("full", utility)
        if draw and "validity" in x:
            for group, (data, subset) in trace_values(x, book["pilot"]).items():
                add(group, data, subset)
    else:
        raise ValueError(kind)
    return result


def counts(folder=HERE):
    """Exact counts, independently indexed from the question-level outcomes."""
    import csv
    from io import StringIO

    text = StringIO()
    writer = csv.writer(text, lineterminator="\n")
    columns = ["panel", "fit", "n"]
    for metric in ("right", "wrong", "direct"):
        columns.extend([metric + "_" + h for h in ("F1", "F2", "L1", "L2")])
    columns.extend(
        [
            "aligned",
            "mirror",
            "check",
            "check_aligned",
            "check_mirror",
            "C_num",
            "W_num",
        ]
    )
    writer.writerow(columns)
    book = json.loads((folder / "panels_grade.json").read_text())
    for key in sorted(book["files"]):
        task = key.split("-")[0]
        if task not in ("one", "paired", "ordinary", "path", "transfer", "trace"):
            continue
        x = read(key, folder)
        arms = ("p100", "p0") if task in ("ordinary", "trace") else ("forkF", "forkL")
        if "grade" in x:
            observed = one(x, arms)
            right, wrong, direct = map(
                np.stack,
                (
                    [x["grade"][k][name][:, :, j] for k in arms]
                    for name, j in [("correct", 0), ("wrong", 0), ("correct", 1)]
                ),
            )
            check = direct.prod(axis=(0, 3))
        else:
            observed = effects(x, arms)
            term = "value" if task == "trace" else "final"
            right, wrong = (
                np.stack([x["choice"][k][field] for k in arms])
                for field in (term, "wrong")
            )
            if "tests" in x:
                direct = np.stack([x["direct"][k]["final"] for k in arms])
                check = np.prod(
                    [
                        x["tests"][k][field]
                        for k in arms
                        for field in ("solo", "exec_valid", "exec_invalid")
                    ],
                    axis=0,
                )
            else:
                check = direct = None
        # r,x,f,y are [fit,question,position]. Neither average rankings
        # nor repeated draws can change these event counts.
        r, f = right
        x, y = wrong
        event = r[..., 0] * x[..., 1] * y[..., 0] * f[..., 1]
        back = x[..., 0] * r[..., 1] * f[..., 0] * y[..., 1]
        assert np.array_equal(event, observed["pair"])
        assert np.array_equal(back, observed["mirror"])
        for j in range(len(r)):
            n = len(r[j])
            row = [key, j + 1, n]
            for a in (right, wrong, direct):
                row.extend(
                    a[:, j].sum(1).astype(int).ravel().tolist()
                    if a is not None
                    else [""] * 4
                )
            row.extend([int(event[j].sum()), int(back[j].sum())])
            row.extend(
                [int(check[j].sum()), int(check[j] @ event[j]), int(check[j] @ back[j])]
                if check is not None
                else [""] * 3
            )
            c = row[3] - row[4] - row[5] + row[6]
            w = row[8] - row[7] - row[10] + row[9]
            assert c == 2 * observed["C"][j].sum() and w == 2 * observed["W"][j].sum()
            writer.writerow(row + [c, w])
    return text.getvalue().encode("ascii")


def run(folder, draws=0, pattern=""):
    book = json.loads((folder / "panels_grade.json").read_text())
    out = {}
    for key in book["files"]:
        if pattern in key:
            out[key] = summary(key, read(key, folder), book, draws, folder)
    assert out
    return out


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--data", type=Path, default=HERE)
    p.add_argument("--only", default="")
    p.add_argument(
        "--steps",
        action="store_true",
        help="List matched gradient or Adam dose and signed endpoints per fit",
    )
    p.add_argument("--draws", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.steps:
        book = json.loads((args.data / "panels_grade.json").read_text())
        results = {
            k: control_steps(read(k, args.data), k.split("-")[0])
            for k in book["files"]
            if args.only in k and k.startswith(("grad-", "adam-"))
        }
        assert results
        content = json.dumps(results, sort_keys=True, allow_nan=False, indent=2) + "\n"
        if args.out:
            args.out.write_text(content)
        else:
            print(content)
        raise SystemExit
    results = run(args.data, args.draws, args.only)
    if args.out:
        args.out.write_text(json.dumps(results, sort_keys=True, allow_nan=False) + "\n")
    for k, d in results.items():
        main = next(iter(d.values()))
        print(
            k,
            " ".join(
                f"{a} {y['mean']:.2f}"
                for a, y in main.items()
                if a
                in (
                    "C",
                    "W",
                    "next",
                    "direct",
                    "split",
                    "solo",
                    "both",
                    "J",
                    "K",
                    "wrong_J",
                    "greedy_C",
                    "draw_C",
                )
            ),
        )
