"""Check paired intervention and coherent policy contrasts against the anonymous code."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tiebench import hx, save_json, load_json, sha256_file, model_path
from . import (
    history_run as run,
    wild_run as old,
    report_derivations as deriv,
    derivation_data as design,
)


def evidence(d, reader, n, stage):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    test, _, order, mapping = old.resolve(
        old.config(reader, "Logged", run.SEEDS[0])[1], tok
    )
    refs = {}
    raw = {}
    starts = {}
    seen = set()
    panels = (
        ("Restore", "Whole") if stage == "restore" else ("Logged", "Draw", *run.NEW)
    )
    for arm in panels:
        batch = []
        for s in run.SEEDS[:n]:
            tag = f"{reader}_{arm}_{s}"
            dst = d / (tag + ".npz")
            if arm in run.NEW:
                folder, rec = run.material(reader, arm, s)
                file = run.folder(reader, arm, s)[2]
                cert = load_json(file)
                assert all(cert[k] == rec[k] for k in rec)
                assert cert["enrollment"] == sha256_file(run.prepared(reader, s))
                assert cert["job"] != cert["verifier"] and all(
                    cert[k] == mapping[k] for k in ["encodings", "ordering", "unique"]
                )
                replies = load_json(folder / (tag + ".local.json"))
                dst.symlink_to(folder / dst.name)
            else:
                folder, cfg, rec, replies = old.material(reader, arm, s)
                file = old.receipt(reader, arm, s)
                cert = load_json(file)
                assert cert["job"] == rec["job"] != cert["verifier"]
                assert cfg == cert["config"] and mapping == rec["mapping"]
                assert cert["file_sha"] == sha256_file(folder / "complete.json")
                cfg = {
                    k: cfg[k]
                    for k in [
                        "reader",
                        "seed",
                        "arm",
                        "probe",
                        "limit",
                        "cap",
                        "budget",
                        "batch",
                    ]
                }
            assert starts.setdefault(s, cert["initial"]) == cert["initial"]
            assert cert["final"] not in seen
            seen.add(cert["final"])
            refs[f"{arm}_{s}"] = sha256_file(file)
            scores = deriv.scores(test, replies, order)
            if arm in run.NEW:
                with np.load(dst, allow_pickle=False) as a:
                    assert set(a) == set(scores) | {"metadata"}
                    for k in scores:
                        assert np.array_equal(a[k], scores[k])
            else:
                np.savez_compressed(dst, metadata=hx(cfg), **scores)
            batch.append(scores)
        raw[arm] = {k: np.stack([v[k] for v in batch]) for k in batch[0]}
    assert len(test) == 640 and len(starts) == n and len(seen) == n * len(panels)
    return test, raw, refs


def verify(x, raw, metric, mask):
    local = deriv.panel(raw, mask, metric)
    assert all(x[k] == v for k, v in local.items())

    # Recompute from per-question scores, including all six endpoint statistics.
    def panel(views):
        y = views * 100
        return dict(
            first=y[..., 0],
            last=y[..., 1],
            original=y[..., 2],
            gap=y[..., 0] - y[..., 1],
            mean=(y[..., 0] + y[..., 1]) / 2,
            worst=np.minimum(y[..., 0], y[..., 1]),
            absolute=np.abs(y[..., 0] - y[..., 1]),
        )

    q = {k: z[metric][:, mask, :].mean(axis=1) for k, z in raw.items()}
    funcs = {k: panel(v) for k, v in q.items()}
    means = {k: panel(v.mean(axis=0)) for k, v in q.items()}
    for key, table in x["history"].items():
        if key == "interaction":
            weights = dict(Logged=1, Draw=-1, Restore=-1, Whole=1)
        else:
            a, b = key.split("_")
            weights = {a: 1, b: -1}
        for stat, z in table.items():
            for name, P in [("estimate", means), ("each", funcs)]:
                assert np.allclose(
                    sum(v * P[k][stat] for k, v in weights.items()),
                    z[name],
                    rtol=0,
                    atol=1e-10,
                )
    C = x["history"]
    assert len(C) == (1 if len(raw) == 2 else 8)
    if len(raw) > 2:
        prior = x["contrasts"]["Logged_Draw"]["gap"]["estimate"]
        assert np.isclose(
            prior - C["Restore_Whole"]["gap"]["estimate"],
            C["interaction"]["gap"]["estimate"],
        )


def report(reader, n, stage, check):
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        test, raw, refs = evidence(d, reader, n, stage)
        result = d / "report.json"
        run.execute(d, reader, "report", d, result, "--panel", stage, "--n", n)
        z = load_json(result)
    verify(z["all"], raw, "pass", np.ones(len(test), bool))
    verify(
        z["rational"], raw, "strict", np.array([design.strict_eval(r) for r in test])
    )

    def lower(k):
        return k["ci95"][0]

    main = z["all"]["history"]
    tests = dict(primary=main["Restore_Whole"]["gap"]["supported"])
    if stage == "factorial":
        c = main["Shared_Logged"]
        tests["tradeoff"] = bool(
            n == 3
            and c["absolute"]["estimate"] < 0
            and min(lower(c[k]) for k in ("original", "mean")) >= -1.5
        )
        prior = load_json(run.ROOT / "results/v4/wild" / f"{reader}_log_{n}s.json")
        for subset, v in z.items():
            assert v["contrasts"] == prior["results"][subset]["contrasts"]
            assert all(
                v["statistics"][k] == prior["results"][subset]["statistics"][k]
                for k in ("Logged", "Draw")
            )
    data = dict(
        reader=reader,
        n=n,
        stage=stage,
        protocol=run.lock(),
        report=sha256_file(__file__),
        sources=refs,
        tests=tests,
        results=z,
    )
    out = run.PUBLIC / f"{reader}_{stage}_{n}s.json"
    if not check and not out.exists():
        save_json(out, data)
    assert load_json(out) == data
    print(reader, n, stage, tests, main["Restore_Whole"]["gap"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=run.READERS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("stage", choices=("restore", "factorial"))
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
