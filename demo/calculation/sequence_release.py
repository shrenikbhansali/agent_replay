"""Reconstruct matched question-level arrays and export anonymous outcome flags."""

# ruff: noqa: E402
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "paper/calculation"
sys.path.insert(0, str(ROOT / "src"))
from tiebench import hx, sha256_file, save_json, load_json
from v4 import generation_report as gen, forecast_report as fc, card_report as cards
import pack

G = gen.g
F = fc.d.fc
REPORT = ROOT / "results/v4/sequences"
SRC = ("forecast_metrics", "generation_metrics", "card_metrics", "judge_prose_metrics")
PHASE = ("inputs", "prose", "forecast", "original", "chain", "practice", "complete")


def get_inputs(m, g, s):
    path, ref = G.files(m, g, s)
    rec = load_json(ref)
    assert rec["audit"] == G.pin(m) and rec["bank"] == sha256_file(path)
    data = list(G.d.cache.decode(path))
    assert rec["arrays"] == [hx(x) for x in data]
    return data[1], rec["counts"]


def first():
    previous = None
    for m in G.MODELS:
        rows, counts = get_inputs(m, "middle", G.SEEDS[0])
        assert Counter(z[0] for z in rows) == Counter(
            {k[5:]: v for k, v in counts.items() if k.startswith("kept_")}
        )
        x = np.array(
            [[("single", "fixed", "switch").index(k), *v] for k, *v in rows],
            dtype=np.uint8,
        )
        assert previous is None or np.array_equal(x, previous)
        previous = x
    return x[pack.order("sequence-initial", len(x))]


def forecast(which, n):
    file = F.OUT / "reports" / f"{which}_{n}.json"
    rec = load_json(file)
    assert rec["study"] == F.PLAN and rec["script"] == sha256_file(fc.__file__)
    assert rec["analysis"] == sha256_file(fc.analysis.__file__) and rec[
        "forecast"
    ] == sha256_file(F.RECEIPT)
    judges = F.TEST if which == "new" else F.PREVIOUS
    docs = {}
    check = {}
    common = {}
    for m in judges:
        for r in F.READERS:
            z, ref = fc.collected(m, r, n)
            assert rec["inputs"][m + "/" + r] == ref
            docs[m, r] = z
            for t in F.TASKS:
                for k in ("solver_a", "solver_b", "hidden"):
                    column = z[t]["AB"][k][0]
                    assert np.array_equal(column, common.setdefault((t, k), column))
            check[m + "/" + r] = sha256_file(fc.d.receipt(m, r))
    data = fc.inputs(docs, judges)
    out = {}
    for t, (v, w) in data.items():
        size, h = fc.TASKS[t]
        good = common[t, "solver_a"].astype(bool)
        keep = common[t, "hidden"].astype(bool)
        assert int(keep.sum()) == h
        assert np.array_equal(
            v[..., 0, :],
            np.where(
                good[keep, None, None, None, None, None], w[keep], w[keep, ..., ::-1]
            ),
        )
        rand = pack.order("panel-reorder-" + t, size)
        pos = np.empty(size, int)
        pos[keep] = np.arange(h)
        out[t] = pack.bits(v[pos[rand[keep[rand]]]])
        out[t + "_all"] = pack.bits(w[rand])
    return out, rec["result"], dict(report=sha256_file(file), planned=check, fits=n)


def chain(m, n):
    file = G.OUT / "reports" / f"{m}_{n}.json"
    v = load_json(file)
    assert v["program"] == sha256_file(gen.__file__) and v["analysis"] == sha256_file(
        gen.metrics.__file__
    )
    data, checks = gen.collect(m, n)
    assert v["inputs"] == checks
    out = {
        k: pack.bits(x[:, :, pack.order("rounds-" + k, x.shape[2])])
        for k, x in data.items()
    }
    out["judge"] = first()
    rows, flow = zip(*(get_inputs(m, "last", s) for s in G.SEEDS[:n]), strict=True)
    out["students"] = np.array(rows, np.uint8)[
        :, pack.order("sequence-responses", 1804)
    ]
    return (
        out,
        dict(flow=list(flow), panels=v["panels"]),
        dict(report=sha256_file(file), fits=n),
    )


def practice(m, n):
    file = cards.data.OUT / f"{m}_{n}.json"
    rec = load_json(file)
    assert rec["source"] == sha256_file(cards.__file__) and rec[
        "estimator"
    ] == sha256_file(cards.stats.__file__)
    data, proof = cards.bundle(m, n)
    assert rec["proof"] == proof
    out = {
        k: pack.bits(x[:, :, pack.order("rounds-" + k, x.shape[2])])
        for k, x in data.items()
    }
    return out, dict(panels=rec["panels"]), dict(report=sha256_file(file), fits=n)


def prose(m, n):
    from v4 import judge_prose_report as p

    path = p.judge_prose.OUT / "results" / f"{m}_{n}.json"
    ref = load_json(path)
    assert ref["study"] == sha256_file(p.__file__) and ref["estimator"] == sha256_file(
        p.stats.__file__
    )
    data, docs = p.collect(m, n)
    assert docs == ref["grades"]
    out = {}
    for task in p.stats.TASKS:
        order = pack.order("sequence-prose-" + task, len(data[task + "_base"]))
        for suffix in ("", "_mask", "_base"):
            k = task + suffix
            x = data[k][order] if suffix else data[k][:, :, order]
            # Only inclusion and binary response grades are redistributed.
            if suffix != "_mask":
                x = x.copy()
                x[..., 13:] = 0
            out[k] = pack.bits(x)
    return (
        out,
        dict(panels=ref["reported"]["panels"]),
        dict(report=sha256_file(path), fits=n),
    )


def same(a, b):
    if isinstance(b, dict):
        for key, y in b.items():
            if key in (
                "joint",
                "ci95",
                "adjusted",
                "criteria",
                "tests",
                "counts",
                "passes",
                "decision",
                "success",
            ):
                continue
            if key not in a:
                assert y == 0
            else:
                same(a[key], y)
    elif isinstance(b, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            same(x, y)
    elif isinstance(b, (float, int)):
        assert abs(a - b) < 1e-7, (a, b)
    else:
        assert a == b


def assemble(stage, n):
    payload = {}
    meta = {}
    refs = {}
    fc.d.locked()
    payload["forecasts.json"] = F.RECEIPT.read_bytes()
    for p in [
        HERE / "sequence_check.py",
        HERE / "SEQUENCES.md",
        *(ROOT / "src/v4" / (k + ".py") for k in SRC),
    ]:
        payload[p.name] = p.read_bytes()

    def include(key, data, reference, entry):
        buffer = BytesIO()
        np.savez_compressed(buffer, **data)
        payload[key + ".npz"] = buffer.getvalue()
        meta[key] = entry
        refs[key] = reference

    include("assignments", dict(judge=first()), dict(switched=514), dict(n=1664))
    if stage in ("complete", "forecast"):
        include("forecast-new", *forecast("new", n))
    if stage in ("complete", "original"):
        k = n
        if n == 3:
            k = (
                3
                if any(
                    load_json(fc.d.c.DIR / "results" / f"{m}_{r}_single_1.json")[
                        "advance"
                    ]
                    for m in F.PREVIOUS
                    for r in F.READERS
                )
                else 1
            )
        include("forecast-original", *forecast("original", k))
    if stage in ("complete", "prose"):
        for m in G.MODELS:
            include("prose-" + m, *prose(m, n))
    if stage in ("complete", "chain"):
        for m in G.MODELS:
            include("chain-" + m, *chain(m, n))
    if stage in ("complete", "practice"):
        k = n
        if n == 3 and not any(
            load_json(cards.data.OUT / f"{m}_1.json")["advance"] for m in G.MODELS
        ):
            k = 1
        for m in G.MODELS:
            include("format-" + m, *practice(m, k))
    payload["series.json"] = json.dumps(meta, sort_keys=True, indent=1).encode()
    payload["SHA256SUMS"] = "".join(
        f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(payload.items())
    ).encode()
    return payload, refs, meta


def package(stage="inputs", n=1, verify=False):
    assert stage != "complete" or n == 3
    name = f"{stage}_{n}"
    payload, refs, meta = assemble(stage, n)
    build = PAPER / "build"
    build.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=build) as folder:
        target = Path(folder)
        z = target / "z.zip"
        with ZipFile(z, "w") as f:
            for k, v in sorted(payload.items()):
                assert Path(k).name == k
                h = ZipInfo(k)
                h.external_attr = 0o100644 << 16
                f.writestr(h, v, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(z) as f:
            assert f.testzip() is None
            f.extractall(target)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run(
            [sys.executable, "-B", "sequence_check.py", "--write", "out"],
            check=True,
            cwd=target,
            env=env,
        )
        for key, b in refs.items():
            result = load_json(target / "out" / (key + ".json"))
            same(result, b)
            if key.startswith("chain"):
                for x, y in zip(result["flow"], b["flow"], strict=True):
                    assert Counter(x) == Counter(y)
                for k, p in b["panels"].items():
                    assert p["counts"] == result["panels"][k]["counts"]
        raw = z.read_bytes()
    receipt = dict(
        stage=stage,
        fits=n,
        generator=sha256_file(__file__),
        archive=sha256(raw).hexdigest(),
        frozen=sha256_file(F.RECEIPT),
        series=meta,
        utility={
            k: sha256(v).hexdigest() for k, v in payload.items() if k.endswith(".py")
        },
    )
    final = (
        PAPER / "sequences.zip"
        if stage == "complete"
        else build / ("sequences-" + name + ".zip")
    )
    proof = REPORT / (name + ".json")
    if not verify:
        if not final.exists():
            final.write_bytes(raw)
        if not proof.exists():
            save_json(proof, receipt)
    assert load_json(proof) == receipt and final.read_bytes() == raw
    print(name, len(payload), len(raw), receipt["archive"])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("stage", choices=PHASE)
    cli.add_argument("n", type=int, choices=(1, 3))
    cli.add_argument("--verify", action="store_true")
    package(**vars(cli.parse_args()))
