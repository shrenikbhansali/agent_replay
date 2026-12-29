"""Verify a paired evaluation on long and reduced solution lists."""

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
from v4 import pass_length_report as study

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper/calculation"
D = study.s
M = study.metrics


def payload(arrays):
    files = {
        p.name: p.read_bytes()
        for p in [HERE / "WIDTH.md", HERE / "width_check.py", Path(M.__file__)]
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
            [sys.executable, "-B", "width_check.py", "--write", "out.json"],
            cwd=target,
            env=env,
            check=True,
        )
        result = load_json(target / "out.json")
        return archive.read_bytes(), result


def release(verify=False):
    inputs, expected, sources = {}, {}, {}
    for reader in ("o37", "qwen3"):
        source = D.DIR / f"{reader}_3.json"
        raw = load_json(source)
        arr, docs = study.collect(reader, 3)
        assert len(docs) == 6 and docs == raw["checks"]
        assert study.digest(arr) == raw["grades"]
        assert raw["analysis"] == sha256_file(M.__file__)
        assert raw["program"] == sha256_file(study.__file__)
        assert raw["reader"] == reader and raw["study"] == study.run.design()
        inputs[reader] = arr
        sources[reader] = sha256_file(source)
        expected[reader] = raw["result"]
    contents = payload(inputs)
    archive, result = run(contents)
    assert expected == result
    proof = dict(
        sources=sources,
        archive=sha256(archive).hexdigest(),
        generator=sha256_file(__file__),
        hashes={k: sha256(v).hexdigest() for k, v in contents.items()},
    )
    path, receipt = PAPER / "width.zip", D.DIR / "release.json"
    if not verify and not path.exists():
        path.write_bytes(archive)
    assert archive == path.read_bytes()
    if not verify and not receipt.exists():
        save_json(receipt, proof)
    assert proof == load_json(receipt)
    print("reproduced all outcomes", proof["archive"])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    release(**vars(ap.parse_args()))
