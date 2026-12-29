"""Tie a compact grade matrix and the realized update sizes to the checked control reports."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import hx, load_json, sha256_file, save_json
from . import (
    step_report as report,
    step_control as c,
    step_eval as validation,
    path_values as p,
)
from .order_inputs import digest

ARMS = c.ARMS


def export(mode, m, kind, n, check):
    stem = f"{mode}_{m}_{kind}_{n}"
    doc = c.OUT / (stem + ".json")
    evidence = load_json(doc)
    assert evidence["protocol"] == c.LOCK and evidence["source"] == sha256_file(
        report.__file__
    )
    assert evidence["seeds"] == list(c.seeds(mode)[:n])
    seeds = evidence["seeds"]
    matrix = {}
    for t, summary in evidence["tests"].items():
        arr = defaultdict(list)
        if mode != "math":
            a, _, _, ix = validation.sample_bank(t)
            ok_a, ok_b = [a.ok[q][ix].astype(bool) for q in validation.h.PAIR[mode]]
            assert np.all(ok_a != ok_b)
            cluster = a.cluster[ix]
        for seed in seeds:
            for arm in ARMS:
                tag = kind + "-" + arm
                folder, cfg = validation.station(mode, m, tag, seed)
                if mode == "math":
                    data, ids, key = report.numeric(folder, cfg, t)
                    path = p.OUT / "checks" / f"{m}_forkF_{seed}.json"
                    assert ids == load_json(path)["panels"]["o37_" + t]["cohort"]
                    r, w, x, y = data
                    cluster = np.arange(len(r))
                    values = np.stack([np.stack([r, w], 1), np.stack([x, y], 1)], 2)
                else:
                    (views, _), _, _, key = report.report_names.read(
                        a, ix, t, mode, m, tag, seed, validation
                    )
                    field = "pass" if mode == "python" else "success"
                    solo, left, right = [
                        np.array([i[field] for i in views[v]]) for v in validation.VIEWS
                    ]
                    correct = np.stack(
                        [np.where(ok_a, left, right), np.where(ok_a, right, left)], 1
                    )
                    values = np.stack([correct, np.repeat(solo[:, None], 2, axis=1)], 2)
                assert summary["source"][folder.name] == key
                assert (
                    values.shape == (summary["cases"], 2, 2)
                    and np.isin(values, [0, 1]).all()
                )
                arr[arm].append(values)
        x = np.stack([np.stack(arr[k]) for k in ARMS]).astype(np.uint8)
        assert x.shape[:2] == (4, n)
        ids, bins = np.unique(cluster, return_inverse=True)
        assert len(ids) == summary["clusters"]
        matrix[t] = x
        if len(ids) != len(cluster):
            assert mode == "sql"
            matrix[t + "_db"] = np.eye(len(ids), dtype="u1")[bins]
        # Verify every directional cell in the report before averaging.
        for i, arm in enumerate(ARMS):
            cell = summary["raw"][arm]
            for pos, k in enumerate(("front", "back")):
                assert np.array_equal(x[i, :, :, pos, 0].sum(-1), cell[k]["counts"])
                if mode == "math":
                    assert np.array_equal(
                        x[i, :, :, pos, 1].sum(-1), cell["wrong_" + k]["counts"]
                    )
            if mode != "math":
                assert np.array_equal(x[i, :, :, 0, 1].sum(-1), cell["solo"]["counts"])
    stats = []
    for j, s in enumerate(seeds):
        folder, cfg, rec, token = c.select(mode, m, kind, s)
        assert token == evidence["plans"][j]
        details = evidence["exposure"][j]
        seq = rec["series"]
        assert len(seq) == details["steps"]
        z = np.asarray(
            [
                [
                    [v[k] for k in ("unit", "raw", "full", "actual", "scale")]
                    for v in row["states"]
                ]
                for row in seq
            ]
        )
        assert np.isfinite(z).all()
        for i, arm in enumerate(ARMS):
            a = details["measures"][arm]
            assert np.array_equal(
                z[:, i, :].sum(0),
                np.array(
                    [a[q]["total"] for q in ("unit", "raw", "full", "actual", "scale")]
                ),
            ) or np.allclose(
                z[:, i, :].sum(0),
                [a[q]["total"] for q in ("unit", "raw", "full", "actual", "scale")],
                rtol=1e-12,
                atol=1e-10,
            )
        vals = z[:, :, (1 if kind == "raw" else 3)]
        used = vals.max(-1) > 0
        assert (
            int(used.sum()) == details["exposed"]
            and (vals[used].max(1) <= vals[used].min(1) * 1.002).all()
        )
        assert (~used).sum() == len(seq) - details["exposed"]
        assert np.all((z[..., 4] >= 0) & (z[..., 4] <= 1))
        stats.append(z)
    matrix["steps"] = np.stack(stats)
    dst = c.LOCAL / "release" / (stem + ".npz")
    if not check and not dst.exists():
        dst.parent.mkdir(mode=0o700, exist_ok=True)
        np.savez_compressed(dst, **matrix)
    with np.load(dst, allow_pickle=False) as f:
        assert digest(dict(f)) == digest(matrix)
    public = c.OUT / "release" / (stem + ".json")
    msg = dict(
        program=sha256_file(__file__),
        archive=sha256_file(dst),
        digest=digest(matrix),
        source=sha256_file(doc),
        sizes={k: list(x.shape) for k, x in matrix.items()},
    )
    if not check and not public.exists():
        save_json(public, msg)
    assert load_json(public) == msg
    print(stem, hx(msg), msg["sizes"])


if __name__ == "__main__":
    p0 = ArgumentParser()
    p0.add_argument("mode", choices=("math", "sql", "python"))
    p0.add_argument("m", choices=p.READERS)
    p0.add_argument("kind", choices=("raw", "full"))
    p0.add_argument("n", type=int, choices=(1, 3))
    p0.add_argument("--check", action="store_true")
    export(**vars(p0.parse_args()))
