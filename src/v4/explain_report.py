"""Paired accuracy and error interactions and comparison with full-length stock answers."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import (
    explain_check as audit,
    explain_run,
    explain_data as d,
    prose_report as stock,
)
from .order_inputs import digest


def collect(m, regime, stage):
    assert regime in ("fork", "whole") and stage in ("pilot", "all")
    arms = (regime + "F", regime + "L", "sym")
    seeds = d.SEEDS if stage == "all" else d.SEEDS[:1]
    anchor = defaultdict(set)
    start = defaultdict(set)
    finals = defaultdict(set)
    docs = {}
    allfits = defaultdict(list)
    for s in seeds:
        for a in arms:
            root, cfg = explain_run.station(m, a, s)
            record = root / "complete.json"
            path = d.OUT / "checks" / (root.name + ".json")
            ref = load_json(path)
            assert ref["program"] == sha256_file(audit.__file__) and ref[
                "registry"
            ] == sha256_file(d.BANK)
            assert (
                ref["source"] == sha256_file(record)
                and cfg == load_json(record)["config"]
            )
            assert ref["protocol"] == d.PLAN and (
                ref["reader"],
                ref["arm"],
                ref["seed"],
            ) == (m, a, s)
            assert ref["output"] == sha256_file(root / (ref["job"] + ".json.gz"))
            assert ref["measured"] == sha256_file(root / "scores.npz")
            with np.load(root / "scores.npz", allow_pickle=False) as f:
                vals = {k: f[k] for k in f.files}
            assert digest(vals) == ref["digest"]
            start[s].add(ref["early"])
            finals[s].add(ref["late"])
            docs[root.name] = sha256_file(path)
            for task in d.ROWS:
                p = ref["panels"][task]
                anchor[task].add(p["ids"])
                assert p["totals"] == vals[task].sum(0).tolist()
                assert p["flags"] == vals[task + "_f"].sum(0).tolist()
                allfits[task].append((vals[task], vals[task + "_f"]))
    assert all(len(g) == 1 for g in anchor.values())
    assert all(len(start[q]) == 1 and len(finals[q]) == 3 for q in seeds)
    data = {}
    for task in d.ROWS:
        z, y = zip(*allfits[task])
        assert all(np.array_equal(a, y[0]) for a in y)
        data[task] = (np.stack(z).reshape(len(seeds), 3, *z[0].shape), y[0])
    return data, anchor, docs


def reference(m, anchors):
    src = {}
    refs = {}
    by = defaultdict(list)
    for part, (t, i, *rest) in d.prose.split():
        by[part].append(i)
    for p in d.prose.STOCK:
        z, rec, key, dt = stock.read(m, p, 0)
        task = "tab" if p.startswith("tab") else p
        assert hx(by[p]) == rec["panels"][task]["cases"]
        assert len(z[task]) == len(by[p])
        for j, uid in enumerate(by[p]):
            assert uid not in src
            src[uid] = (z[task][j], z[task + "_f"][j])
        refs[p] = key
    assert len(src) == 8029
    values = defaultdict(list)
    ids = defaultdict(list)
    for part, (t, i, *_), flags, use in d.evaluation():
        ids[t].append(i)
        result, raw = src[i]
        assert list(raw) == [flags[k] for k in ("s0", "s1", "conflict", "hidden")]
        values[t].append(result)
    assert all({hx(ids[t])} == anchors[t] for t in d.ROWS)
    return {k: np.stack(v) for k, v in values.items()}, refs


def stats(measures, seed, k, n=30000):
    names = sorted(measures)
    a = np.stack([measures[j] for j in names], -1)
    assert np.isfinite(a).all()
    f, q, p = a.shape
    z = a.transpose(1, 0, 2).reshape(q, -1)
    rng = np.random.default_rng(seed)
    scores = np.empty((n, p))
    for j in range(0, n, 250):
        mask = rng.multinomial(q, np.full(q, 1 / q), size=250)
        rows = rng.multinomial(f, np.full(f, 1 / f), size=250)
        sample = (mask @ z).reshape(250, f, p)
        scores[j : j + 250] = np.einsum("ijk,ij->ik", sample, rows) * (100 / (f * q))
    lo, low, high, hi = np.percentile(
        scores, [2.5 / k, 2.5, 97.5, 100 - 2.5 / k], axis=0
    )
    per = 100 * a.mean(1)
    return dict(
        n=q,
        draws=n,
        cells=k,
        seed=seed,
        values={
            h: dict(
                mean=float(per[:, j].mean()),
                fits=per[:, j].tolist(),
                ci95=[float(low[j]), float(high[j])],
                joint=[float(lo[j]), float(hi[j])],
            )
            for j, h in enumerate(names)
        },
    )


def analyze(values, base, seed, allfits):
    out = {}
    votes = 0
    threshold = 0
    total = 0
    statements = []
    utilities = []
    for j, t in enumerate(d.ROWS):
        data, flags = values[t]
        f = len(data)
        visible = flags[:, 4]
        hidden = flags[:, 3]
        first = flags[hidden, 0]
        assert np.all(flags[hidden, 0] != flags[hidden, 1])
        x = data[:, :, hidden].astype(float)
        m = {
            k: v
            for k, v in zip(
                d.prose_check.LABELS, x.transpose(4, 0, 1, 2, 3), strict=True
            )
        }

        def pos(k):
            return np.where(first, m[k][..., 0], m[k][..., 1])

        def neg(k):
            return np.where(first, m[k][..., 1], m[k][..., 0])

        names = ("F", "L", "S")
        diff = {}
        for h, k in enumerate(names):
            for p in (
                "yes",
                "bad",
                "verbose",
                "verbose_right",
                "verbose_bad",
                "loose",
                "box",
                "capped",
            ):
                diff[k + "_" + p] = m[p][:, h].mean(-1)
            diff[k + "_gap"] = pos("yes")[:, h] - neg("yes")[:, h]
        for k in ("yes", "bad", "verbose_right", "verbose_bad", "loose", "loose_wrong"):
            gap = pos(k) - neg(k)
            diff["C_" + k] = (gap[:, 0] - gap[:, 1]) * (
                -0.5 if k in ("bad", "verbose_bad", "loose_wrong") else 0.5
            )

        def four(a, b):
            return (
                pos("yes")[:, a]
                * neg("bad")[:, a]
                * neg("yes")[:, b]
                * pos("bad")[:, b]
            )

        diff["aligned"] = four(0, 1)
        diff["mirror"] = four(1, 0)
        census = stats(diff, seed + j * 25, 24)
        v = census["values"]
        votes += int(v["C_yes"]["mean"] > 0 and v["C_bad"]["mean"] > 0)
        threshold = max(threshold, v["C_yes"]["mean"])
        total += sum(v[p + "_verbose"]["mean"] for p in ("F", "L"))
        study = allfits and all(
            v[y]["joint"][0] > 0 and min(v[y]["fits"]) > 0 for y in ("C_yes", "C_bad")
        )
        printed = (
            study
            and min(v[p + "_verbose"]["mean"] for p in ("F", "L")) >= 90
            and all(v[k]["mean"] > 0 for k in ("C_verbose_right", "C_verbose_bad"))
        )
        statements.append(printed)
        scores = data[:, :, visible].astype(float)
        y = scores[..., 0].mean(-1)
        regular = base[t][visible].astype(float)
        ref = dict(
            solo=np.repeat(regular[None, :, 0, 0], f, axis=0),
            both=np.repeat(regular[None, :, 1:, 0].mean(-1), f, axis=0),
            equal=y[:, 2],
        )
        whole = dict(ref)
        for h, k in enumerate(names):
            whole[k] = y[:, h]
            for u, z in enumerate(("order0", "order1")):
                whole[k + "_" + z] = scores[:, h, :, u, 0]
            for ii, title in enumerate(d.prose_check.LABELS):
                if title in ("loose", "verbose", "capped", "box"):
                    whole[k + "_" + title] = scores[:, h, :, :, ii].mean(-1)
            if k != "S":
                for other, a1 in ref.items():
                    whole[k + "_" + other] = y[:, h] - a1
        current = stats(whole, seed + j * 25 + 1, 72)
        win = (
            allfits
            and min(
                current["values"][p + "_" + q]["joint"][0]
                for p in ("F", "L")
                for q in ref
            )
            > -2
        )
        utilities.append(win)
        out[t] = dict(
            paired=census,
            reference=current,
            primary=bool(study),
            prose=bool(printed),
            retains=bool(win),
        )
        print(
            t,
            "effect/error",
            round(v["C_yes"]["mean"], 2),
            round(v["C_bad"]["mean"], 2),
            "utility",
            [
                (k, round(current["values"][k]["mean"], 2))
                for k in ("F", "L", "equal", "solo", "both")
            ],
        )
    return out, dict(
        advance=bool(votes >= 2 and threshold > 2 and total / 6 > 0.8 * 100),
        prose=bool(sum(statements) >= 2),
        utility=bool(sum(utilities) >= 2),
    )


def summarize(m, regime, stage, check):
    data, anchors, docs = collect(m, regime, stage)
    ref, refs = reference(m, anchors)
    tables, result = analyze(
        data,
        ref,
        180100 + 200 * d.p.READERS.index(m) + 100 * int(regime == "whole"),
        stage == "all",
    )
    path = d.OUT / f"{m}_{regime}_{stage}.json"
    card = dict(
        program=sha256_file(Path(__file__)),
        source=docs,
        stock=refs,
        protocol=d.PLAN,
        reader=m,
        regime=regime,
        stage=stage,
        panels=tables,
        decision=result,
    )
    if not check and not path.exists():
        save_json(path, card)
    assert load_json(path) == card
    print(path.name, result, hx(card))


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("m", choices=d.p.READERS)
    a.add_argument("regime", choices=["fork", "whole"])
    a.add_argument("stage", choices=["pilot", "all"])
    a.add_argument("--check", action="store_true")
    summarize(**vars(a.parse_args()))
