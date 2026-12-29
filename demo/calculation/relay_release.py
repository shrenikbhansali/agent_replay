"""Verify single-response relay scores against the separately rebuilt source histories."""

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
from tiebench import load_json, save_json, sha256_file
from v4 import single_chain as g, single_chain_scores as grade
import relay_check as metric

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper/calculation"


def payload(arrays):
    files = {
        p.name: p.read_bytes() for p in [HERE / "RELAY.md", HERE / "relay_check.py"]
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
            [sys.executable, "-B", "relay_check.py", "--write", "out.json"],
            cwd=target,
            env=env,
            check=True,
        )
        result = load_json(target / "out.json")
        return archive.read_bytes(), result


def assemble(n):
    packs, inputs = {}, {}
    ids = {}
    first_hist = {}
    for m in metric.MIDDLE:
        data = {k: [] for k in metric.TASKS}
        for s in g.SEEDS[:n]:
            initial = set()
            top = set()
            pairs = []
            same = []
            for h in g.HISTORIES:
                for stage in (g.FIRST, "Last"):
                    path = g.paths(m, s, h, stage)[1]
                    ref = load_json(path)
                    assert ref["pin"] == g.sign() and ref["eligible"]
                    inputs[path.stem] = sha256_file(path)
                    if stage == g.FIRST:
                        teacher = g.outputs(m, s, h, g.FIRST)
                        top.add(teacher[2]["training"]["initial"])
                        assert ref["roster"] == first_hist.setdefault(
                            "roster", ref["roster"]
                        )
                        same.append(
                            {
                                k: ref["plan"]["Linked"][k]
                                for k in ("order", "views", "steps")
                            }
                        )
                        assert ref["kept"] == 3904 and ref["stats"]["ties"] == 1069
                    else:
                        assert ref["source"]["file"] == teacher[2]["file"]
                        u, v = ref["plan"].values()
                        assert u["views"] != v["views"]
                        assert all(v[k] == u[k] for k in u if k != "views")
                        assert (
                            sum(
                                ref["stats"][kind + "_used"]
                                for kind in ("single", "tie")
                            )
                            == ref["kept"]
                        )
                sides = []
                for z in g.SIDES:
                    scores, check, digest = grade.load(m, s, h, z)
                    initial.add(check["initial"])
                    assert digest == sha256_file(
                        grade.DIR / (g.key(m, s, h, z) + ".json")
                    ) and check["fields"] == list(grade.NAMES)
                    for k in metric.TASKS:
                        assert (
                            ids.setdefault(k, check["tasks"][k]["ids"])
                            == check["tasks"][k]["ids"]
                        )
                    inputs[g.key(m, s, h, z)] = sha256_file(
                        grade.DIR / (g.key(m, s, h, z) + ".json")
                    )
                    sides.append(scores)
                pairs.append(sides)
            assert same[0] == same[1] and len(initial) == len(top) == 1
            for k in data:
                data[k].append([[r[k] for r in line] for line in pairs])
        packs[m] = {k: np.asarray(v) for k, v in data.items()}
    return packs, inputs


def release(n=3, verify=False):
    packs, inputs = assemble(n)
    result = metric.analyze(packs)
    files = payload(packs)
    data, observed = run(files)
    assert result == observed
    source = PAPER / "relay.zip" if n == 3 else PAPER / "build/relay-first.zip"
    receipt = g.OUT / f"release_{n}.json"
    proof = dict(
        generator=sha256_file(__file__),
        study=g.sign(),
        inputs=inputs,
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
    print("verified", n, proof["archive"])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--n", type=int, choices=(1, 3), default=3)
    ap.add_argument("--verify", action="store_true")
    release(**vars(ap.parse_args()))
