"""Frozen Monte Carlo experiment. Only publish summaries over anonymous rows."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import numpy as np
import curves as c
import ppe
from tiebench import save_json, load_json, sha256_file
from v4 import ROOT, REPORT, NEW
from v4.order_inputs import digest

PROTOCOL = "db9f6e655b88b4802670890cbd674c4db7b9ea52fcc4de0aae0923f79b585a65"
OUT = REPORT / "matching" / "curves"
RAW = NEW / "ppe"
LOCAL = RAW / "curves"
PILOT = 10000
MASTER = 962711


def config(task):
    assert sha256_file(ROOT / "prereg/v4_curves.md") == PROTOCOL
    return dict(
        task=task,
        protocol=PROTOCOL,
        master=MASTER + 17 * ppe.TASKS.index(task),
        round=100,
        modules={
            k: sha256_file(c.ROOT / k)
            for k in ["curve_run.py", "curves.py", "curves.cpp", "ppe.py"]
        },
        sources={k: v[1] for k, v in ppe.SOURCES.items()},
    )


def orders(seed, t, n, k, shared):
    rng = np.random.default_rng(seed)
    base = np.arange(k, dtype=np.uint8)
    rows = np.broadcast_to(base, (t if shared else t * n, k))
    z = rng.permuted(rows, axis=1)
    assert np.array_equal(np.sort(z[:10000], axis=1), rows[:10000])
    if not shared:
        return z.reshape(t, n, k).transpose(0, 2, 1).copy()
    return z


def sample(engine, rank, y, draws, e, check=False):
    n, k = y.shape
    m = rank.shape[0]
    t = len(draws)
    raw = c.trajectories(engine, rank, y, draws)
    if check:
        n0 = min(3, t)
        for j in [0, m - 1]:
            assert np.array_equal(raw[:n0, [j, -1]], c.literal(rank[j], y, draws[:n0]))
    path = raw[:, :m, :]
    gap = raw[:, [-1], :] - path
    winners = path.argmax(2)
    best = path.max(2) / n
    selected = path[:, np.arange(m), e["at"]] / n
    fresh = e["curve"][np.arange(m), winners]
    # One row per draw. Raw statistics preserve fluctuations of a 100-run evaluation.
    x = np.stack(
        [np.square(gap.astype(float) / n).mean(2), best, path[:, :, -1] / n], axis=1
    )
    blocks = x.reshape(t // 100, 100, 3, m).mean(axis=1)
    # A control variate for each nonlinear statistic. The endpoint is exactly invariant.
    var = np.square(gap.astype(float) / n - e["g"]).mean(axis=2)
    ctrl = np.stack(
        [
            var + e["loss"],
            e["maximum"] + best - selected,
            np.broadcast_to(e["endpoint"], (t, m)),
        ],
        axis=1,
    )
    assert np.all(ctrl[:, 0] >= e["loss"] - 1e-10) and np.all(
        ctrl[:, 1] >= e["maximum"] - 1e-10
    )
    assert np.all(e["maximum"] >= fresh - 1e-10)
    return dict(
        raw=x,
        blocks=blocks,
        control=ctrl,
        choice=winners.astype(np.uint8),
        fresh=fresh,
        curves=raw.mean(0) / n,
    )


def save_pack(task, trial, arrays, doc, verify):
    folder = LOCAL / trial
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (task + ".npz")
    if not verify and not path.exists():
        np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as st:
        assert set(st.files) == set(arrays)
        for k in arrays:
            assert np.array_equal(st[k], arrays[k]), k
    record = dict(**doc, arrays=digest(arrays), measurement=sha256_file(path))
    target = OUT / trial / (task + ".json")
    if not verify and not target.exists():
        save_json(target, record)
    assert load_json(target) == record


def run(task, phase, verify=False):
    t = monotonic()
    cfg = config(task)
    if phase == "study":
        pilot = load_json(OUT / "pilot" / (task + ".json"))
        assert pilot["config"] == cfg and pilot["shared"] == PILOT
    seed = cfg["master"]
    if phase == "study":
        seed += 17341
    # An independent pilot, followed by a distinct full 100,000-draw study.
    shared = PILOT if phase == "pilot" else 100000
    independent = PILOT
    inputs, meta = c.inputs(RAW, task)
    ranks = inputs["scores"]
    truth = inputs["label"]
    counts = c.estimates(ranks, truth)
    native = c.estimates(inputs["native"], truth)
    n, k = truth.shape
    order = orders(seed, shared, n, k, True)
    own = orders(seed + 1, independent, n, k, False)
    print(task, meta["n"], "read", round(monotonic() - t, 2), flush=True)
    data = {"published": inputs["published"]}
    for name, z in [("expected", counts), ("native", native)]:
        data.update({name + "_" + p: val for p, val in z.items()})
    figs = {}
    with TemporaryDirectory() as temp:
        engine = c.compile_library(Path(temp) / "main.so")
        for alignment in ("independent", *c.ALIGNMENTS):
            alt = alignment if alignment != "independent" else "natural"
            r, y = c.align(
                ranks,
                truth,
                inputs["length"],
                alt,
                MASTER + 500 + ppe.TASKS.index(task),
            )
            e = c.estimates(r, y)
            for f in counts:
                if f != "at":
                    assert np.allclose(e[f], counts[f])
            z = sample(
                engine, r, y, own if alignment == "independent" else order, counts, True
            )
            delta = z["raw"] - z["control"]
            derr = np.abs(delta.mean(0)) / (
                delta.std(0, ddof=1) / np.sqrt(len(delta)) + 1e-12
            )
            # Verify the independent-row variance identity.
            if alignment == "independent":
                err = z["control"][:, 0] - counts["independent"]
                fast = np.abs(err.mean(0)) / (
                    err.std(0, ddof=1) / np.sqrt(len(err)) + 1e-12
                )
                assert fast.max() < 7
            assert derr.max() < 7, derr
            means = z["control"].mean(0)
            if alignment == "independent":
                means[0] = counts["independent"]
            means[2] = counts["endpoint"]
            curves = np.vstack([counts["curve"], counts["oracle"]])
            diff = np.max(np.abs(z["curves"] - curves))
            assert diff < 0.025
            figs[alignment] = dict(
                mean=means.tolist(),
                max_curve_error=float(diff),
                raw_comparison_sd=float(derr.max()),
            )
            for field, val in z.items():
                assert np.isfinite(val).all()
                data[alignment + "_" + field] = val
            print(task, alignment, round(monotonic() - t, 2), flush=True)
    meta.update(
        config=cfg,
        shared=shared,
        independent=independent,
        phase=phase,
        seed=seed,
        diagnostics=figs,
    )
    save_pack(task, phase, data, meta, verify)
    print("verified", task, phase, round(monotonic() - t, 2))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("task", choices=ppe.TASKS)
    parser.add_argument("phase", choices=("pilot", "study"))
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
