"""Independently replay advice and writer outcomes without publishing text or row IDs."""

# ruff: noqa: E402
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "paper/calculation"
sys.path.insert(0, str(ROOT / "src"))
from v4 import (
    chooser as c,
    chooser_plan as d,
    chooser_checks as cc,
    chooser_report as report,
    letter_report as lr,
)
from tiebench import hx, load_json, sha256_file, save_json
import pack

sys.modules["chooser_metrics"] = report.metrics
sys.modules["letter_effects"] = lr.analysis
import chooser_portable as check


def hashed(x):
    return sha256(x).hexdigest()


def ziprow(x):
    b = BytesIO()
    np.savez_compressed(b, **x)
    return b.getvalue()


def judge(m):
    # Recover from scores and compare with the certified independent receipt.
    chosen, cert = cc.recover(m)
    _, _, flat, p = c.read(m)
    ids = list(chosen)
    assert p["roster"] == hx(ids)
    order = pack.order("judge-adjudication", len(ids))
    with np.load(c.files(m)[0], allow_pickle=False) as src:
        sample = np.array(flat, dtype=int).reshape(16, 2)
        assert (sample[:, 0] % 4 == 0).all() and (
            sample[:, 0] + 1 == sample[:, 1]
        ).all()
        meta = dict(
            scores=src["scores"].reshape(-1, 2, 2, 5)[order],
            coin=np.array(
                [int(hx(["chooser", m, i]), 16) % 2 for i in ids], dtype=np.uint8
            )[order],
            letters=np.array(p["letters"]),
            sample=np.argsort(order)[sample[:, 0] // 4],
            single=src["single"].reshape(16, 2, 5),
        )
    if m in c.MAINS:
        for tag in ["shown", "fresh"]:
            meta[tag] = np.array(
                [[d.bit(i, s, tag) for i in ids] for s in d.SEEDS], dtype=np.uint8
            )[:, order]
    result = check.audit_judge(m, meta)
    q, _, _ = check.adjudicate(meta)
    assert np.array_equal(q, np.array(list(chosen.values()))[order])
    for k in ("stats", "labels", "single_compare"):
        check.close(result[k], cert[k], eps=1e-7)
    if m in c.MAINS:
        for r in d.WRITERS:
            record = load_json(d.receipt(m, r))
            assert (
                record["source"] == d.origin(m, r)
                and record["choice_digest"] == cert["choice_digest"]
            )
            for key, counts in result["schedules"].items():
                for arm, v in counts.items():
                    p = record["training"][key][arm]
                    assert p["signal"] == v["signal"]
                    for k, u in v["counts"].items():
                        assert u == p["counts"].get(k, 0)
    groups = check.counts_only(m, meta)
    check.check_counts(m, groups, result)
    return result, ziprow(groups)


def grades(task, source, arms=d.ARMS):
    n, h = check.TASKS[task]
    masks = ("hidden", "solver_a", "solver_b", "conflict")
    mask = np.stack([source[arms[0]][k][0] for k in masks], -1)
    assert all(
        np.all(source[arm][k] == mask[:, i])
        for arm in arms
        for i, k in enumerate(masks)
    )
    perm = pack.order("panel-reorder-" + task, n)
    full = np.stack(
        [np.stack([source[arm]["full" + str(j)] for j in (0, 1)], -1) for arm in arms],
        -2,
    )
    values = np.stack(
        [
            np.stack(
                [
                    np.stack(
                        [
                            source[arm][k + "_" + str(j)]
                            for k in ("value", "wrong", "true_steps", "false_steps")
                        ],
                        -1,
                    )
                    for j in (0, 1)
                ],
                -2,
            )
            for arm in arms
        ],
        -3,
    )
    aligned = perm[mask[perm, 0] > 0]
    mapping = np.full(n, -1, dtype=int)
    mapping[mask[:, 0] > 0] = np.arange(h)
    pos = mapping[aligned]
    assert len(set(pos.tolist())) == h and pos.min() == 0 and pos.max() == h - 1
    return dict(
        mask=pack.bits(mask[perm]),
        full=pack.bits(full[:, perm]),
        choices=pack.bits(values[:, pos]),
    )


def letterdata(m, r, n, contingency):
    k = f"{m}-{r}-letters"
    data, chain = lr.collected(m, r, n)
    path = lr.d.DIR / "summary" / f"{m}_{r}_{n}.json"
    report = load_json(path)
    assert report["chain"] == chain and report["plan"] == lr.d.PLAN
    assert report["program"] == sha256_file(lr.__file__) and report[
        "estimator"
    ] == sha256_file(lr.analysis.__file__)
    spec = check.letter_design(contingency)
    inventory = load_json(lr.d.receipt(m, r))["assignment"]
    check.close(spec, {x: inventory[x] for x in spec})
    digests, files, panels = {}, {}, {}
    for j, t in enumerate(check.TASKS):
        raw = grades(t, data[t], lr.d.ARMS)
        files[k + "-" + t + ".npz"] = ziprow(raw)
        u = lr.analysis.compute(
            check.grades(t, raw, n, lr.d.ARMS), chain["signs"], 189841 + 10 * j
        )
        original = report["panels"][t]
        for scope in ("contrast", "levels"):
            for outcome, z in u[scope].items():
                for field in ("mean", "fits"):
                    check.close(z[field], original[scope][outcome][field])
        panels[t] = u
        digests[t] = hashed(
            json.dumps(u, sort_keys=True, separators=(",", ":")).encode()
        )
    return (
        k,
        dict(n=n, assignment=spec, digests=digests),
        files,
        dict(source=sha256_file(path), results=panels),
    )


def scores(m, r, kind, n, fast):
    data, refs, sign, sig = report.collected(m, r, kind, n)
    index = c.DIR / "results" / f"{m}_{r}_{kind}_{n}.json"
    doc = load_json(index)
    assert doc["reports"] == refs and doc["sign"] == sign and doc["seeds"] == sig
    assert doc["plan"] == c.LOCK and doc["program"] == sha256_file(report.__file__)
    assert doc["metrics"] == sha256_file(report.metrics.__file__)
    verified, digests, files = {}, {}, {}
    key = f"{m}-{r}-{kind}"
    for t in check.TASKS:
        raw = grades(t, data[t])
        files[key + "-" + t + ".npz"] = ziprow(raw)
        u = check.outcomes(t, raw, n, sign, 100 if fast else 10000)
        w = doc["panels"][t]
        assert w["joint"] == u["joint"]
        for mode in ("effects", "levels"):
            assert w[mode]["n"] == u[mode]["n"]
            for name, y in u[mode]["values"].items():
                for field in ("mean", "fits"):
                    check.close(y[field], w[mode]["values"][name][field])
        verified[t] = u
        digests[t] = hashed(
            json.dumps(u, sort_keys=True, separators=(",", ":")).encode()
        )
    return (
        key,
        dict(n=n, sign=sign, digests=digests),
        files,
        dict(source=sha256_file(index), results=verified),
    )


def evidence(kind, n):
    assert n in (1, 3)
    rows = []
    for m in c.MAINS:
        for r in d.WRITERS:
            index = c.DIR / "results" / f"{m}_{r}_{kind}_{n}.json"
            assert index.exists(), index.name
            rows.append(load_json(index))
    return any(x["advance"] for x in rows)


def required(stage):
    if stage == "judges":
        return []
    primary = evidence("paired", 1)
    if stage == "first" or not primary:
        return [("paired", 1)]
    assert stage == "complete"
    evidence("paired", 3)
    single = evidence("single", 1)
    if single:
        evidence("single", 3)
    return [("paired", 3), ("single", 3 if single else 1)]


def package(stage, verify=False):
    assert (
        c.MAINS == check.MAINS
        and c.ALL == check.JUDGES
        and d.WRITERS == check.WRITERS
        and d.ARMS == check.ARMS
    )
    pilot = stage != "complete"
    payload = {
        p.name: p.read_bytes()
        for p in [
            HERE / "CHOOSER.md",
            HERE / "chooser_portable.py",
            Path(report.metrics.__file__),
            Path(lr.analysis.__file__),
        ]
    }
    if not pilot:
        payload["letter_paths.py"] = (HERE / "letter_paths.py").read_bytes()
    roster = dict(
        stage=stage,
        numpy=np.__version__,
        judges={},
        results={},
        letters={},
        prompt=c.prompt("{question}", "{expression 1}", "{expression 2}", 0),
    )
    for m in c.ALL:
        roster["judges"][m], payload[m + ".npz"] = judge(m)
    results = {}
    for kind, n in required(stage):
        for m in c.MAINS:
            for r in d.WRITERS:
                key, desc, files, v = scores(m, r, kind, n, False)
                payload.update(files)
                roster["results"][key] = desc
                results[key] = v
    if not pilot:
        cold = [
            load_json(lr.d.DIR / "summary" / f"{m}_{r}_1.json")
            for m in c.MAINS
            for r in d.WRITERS
        ]
        n = 3 if any(x["advance"] for x in cold) else 1
        for m in c.MAINS:
            with np.load(BytesIO(payload[m + ".npz"]), allow_pickle=False) as f:
                counts = f["cross"]
            for r in d.WRITERS:
                key, desc, files, v = letterdata(m, r, n, counts)
                payload.update(files)
                roster["letters"][key] = desc
                results[key] = v
    payload["decisions.json"] = json.dumps(roster, sort_keys=True, indent=1).encode()
    payload["SHA256SUMS"] = "".join(
        f"{hashed(x)}  {p}\n" for p, x in sorted(payload.items())
    ).encode()
    (PAPER / "build").mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=PAPER / "build") as tmp:
        dest = Path(tmp)
        path = dest / "package.zip"
        with ZipFile(path, "w") as z:
            for k, v in sorted(payload.items()):
                assert Path(k).name == k
                header = ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0))
                header.external_attr = 0o100644 << 16
                z.writestr(header, v, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(path) as z:
            assert z.testzip() is None and z.namelist() == sorted(set(payload))
            z.extractall(dest)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        for f in (
            ["chooser_portable.py", "--test"],
            ["chooser_metrics.py"],
            ["chooser_portable.py"],
            *([["letter_paths.py"]] if not pilot else []),
        ):
            subprocess.run([sys.executable, "-B", *f], cwd=dest, env=env, check=True)
        outcome = path.read_bytes()
    target = PAPER / ("build/chooser-" + stage + ".zip" if pilot else "chooser.zip")
    file = c.DIR / (stage + "_package.json")
    receipt = dict(
        stage=stage,
        protocol=c.LOCK,
        archive=hashed(outcome),
        manifest=hashed(payload["decisions.json"]),
        program=sha256_file(__file__),
        judges={m: sha256_file(c.files(m)[2]) for m in c.ALL},
        reports=results,
    )
    if not verify:
        if not target.exists():
            target.write_bytes(outcome)
        if not file.exists():
            save_json(file, receipt)
    assert load_json(file) == receipt and target.read_bytes() == outcome
    print(target.name, len(payload), len(outcome), hashed(outcome), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("stage", choices=("judges", "first", "complete"))
    p.add_argument("--verify", action="store_true")
    package(**vars(p.parse_args()))
