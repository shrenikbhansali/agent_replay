"""Recheck both classes of examples and both display interventions."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from v4 import relay_channels as ch, relay_channels_scores as hybrid
from v4 import single_chain as g, single_chain_scores as grade
import channels as metric

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper/calculation"


def payload(arrays):
    files = {
        p.name: p.read_bytes() for p in [HERE / "CHANNELS.md", HERE / "channels.py"]
    }
    for reader, values in arrays.items():
        buf = BytesIO()
        np.savez_compressed(buf, **values)
        files[reader + ".npz"] = buf.getvalue()
    files["SHA256SUMS"] = "".join(
        f"{sha256(x).hexdigest()}  {k}\n" for k, x in sorted(files.items())
    ).encode()
    return files


def run(files):
    with TemporaryDirectory() as target:
        target = Path(target)
        archive = target / "test.zip"
        with ZipFile(archive, "w") as z:
            for key, value in sorted(files.items()):
                assert Path(key).name == key
                h = ZipInfo(key)
                h.external_attr = 0o100644 << 16
                z.writestr(h, value, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(target)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run(
            [sys.executable, "-B", "channels.py", "--write", "out.json"],
            cwd=target,
            env=env,
            check=True,
        )
        result = load_json(target / "out.json")
        return archive.read_bytes(), result


def assignments(m, s, h):
    root, cfg = g.station(m, s, h, g.FIRST)
    teacher, answers = g.io.collect(root, cfg)
    fn, meta = g.paths(m, s, h, "Last")
    ref = load_json(meta)
    assert ref["source"]["file"] == teacher["file"] and ref["pin"] == g.sign()
    assert ref["raw"] == sha256_file(fn)
    (blocks,) = g.d.cache.decode(fn)
    assert ref["content"] == hx(blocks)
    retained = [b[0] for b in blocks]
    roster = list(g.d.cache.decode(g.d.TEACH))
    assert sha256_file(g.d.TEACH) == load_json(g.d.STAMP)["file"]
    log = {}
    passed = []
    for row, ans in zip(roster, answers, strict=True):
        i, _, _, _, valid, gold, _ = row
        top = g.coin("teacher", s, i)
        other = g.coin("fresh", s, i)
        assert ans["id"] == f"{i}_{top}" and i not in log
        trace = g.bank.exact(ans, valid, gold)
        idx = -1
        if trace is not None:
            idx = valid.index(trace)
            passed.append(i)
        log[i] = [int(v is not None) for v in valid] + [
            top,
            other,
            idx,
            int(i in retained),
        ]
    passed.sort(key=lambda i: hx(["single-chain-trim", s, i]))
    assert retained == passed[: len(passed) // 16 * 16]
    x = np.array(
        [log[i] for i in sorted(log, key=lambda i: hx(["channels-private", i]))],
        np.int8,
    )
    out = metric.audit(x)
    for kind in ("single", "tie"):
        for k in ("asked", "used", "passed", "first", "fresh_first"):
            assert ref["stats"][kind + "_" + k] == out[kind][k]
    return x


def assemble(only_log=False):
    packs = {}
    inputs = {}
    ids = {}
    with ZipFile(PAPER / "relay.zip") as z:
        originals = {
            m: dict(np.load(BytesIO(z.read(m + ".npz")), allow_pickle=False))
            for m in metric.MID
        }
    for m in metric.MID:
        logs = np.array([[assignments(m, s, h) for h in g.HISTORIES] for s in g.SEEDS])
        if only_log:
            for j, h in enumerate(g.HISTORIES):
                summary = [metric.audit(v) for v in logs[:, j]]
                print(
                    m,
                    h,
                    [
                        (
                            k,
                            *[
                                sum(v[k][i] for v in summary)
                                for i in (
                                    "asked",
                                    "passed",
                                    "used",
                                    "first",
                                    "fresh_first",
                                )
                            ],
                        )
                        for k in ("first", "second", "tie", "single")
                    ],
                )
            continue
        data = {k: [] for k in metric.TASKS}
        for s in g.SEEDS:
            initial = set()
            pairs = []
            for h in g.HISTORIES:
                sides = []
                contracts = []
                for arm in metric.ARMS:
                    module = hybrid if arm in ch.SIDES else grade
                    values, check, digest = module.load(m, s, h, arm)
                    assert check["fields"] == list(grade.NAMES)
                    initial.add(check["initial"])
                    for t in metric.TASKS:
                        assert (
                            ids.setdefault(t, check["tasks"][t]["ids"])
                            == check["tasks"][t]["ids"]
                        )
                    inputs[f"{m}_{s}_{h}_{arm}"] = digest
                    contracts.append(check["contract"])
                    sides.append(values)
                assert len(set(contracts)) == 4
                pairs.append(sides)
            assert len(initial) == 1
            for t in metric.TASKS:
                data[t].append([[v[t] for v in side] for side in pairs])
        packs[m] = {k: np.array(v) for k, v in data.items()}
        for t in metric.TASKS:
            assert np.array_equal(packs[m][t][:, :, [0, 3]], originals[m][t])
        packs[m]["assignments"] = logs
    return packs, inputs


def release(verify=False, log=False):
    packs, inputs = assemble(log)
    if log:
        return
    metric.toy()
    result = metric.analyze(packs)
    files = payload(packs)
    data, observed = run(files)
    assert result == observed
    source = PAPER / "channels.zip"
    receipt = ch.OUT / "channels.json"
    proof = dict(
        generator=sha256_file(__file__),
        study=ch.PLAN,
        inputs=inputs,
        parent=sha256_file(PAPER / "relay.zip"),
        archive=sha256(data).hexdigest(),
        hashes={k: sha256(x).hexdigest() for k, x in files.items()},
        result=result,
    )
    if not verify and not source.exists():
        source.write_bytes(data)
    assert source.read_bytes() == data
    if not verify and not receipt.exists():
        save_json(receipt, proof)
    assert load_json(receipt) == proof
    print("Verified", proof["archive"])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--log", action="store_true")
    release(**vars(ap.parse_args()))
