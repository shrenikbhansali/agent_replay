"""Release a replay of the joint intervention after checking the complete reports."""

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
from v4 import joint_report as study, forecast_metrics
import pack

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper/calculation"
D = study.d
M = study.metrics


def payload(c, f, counts, forecasts, shared):
    files = {
        p.name: p.read_bytes()
        for p in [
            HERE / "JOINT.md",
            HERE / "joint_check.py",
            HERE / "triple_audit.py",
            Path(M.__file__),
            Path(forecast_metrics.__file__),
        ]
    }
    import json

    files["predictions.json"] = json.dumps(
        dict(prior_shared=shared, forecasts=forecasts["forecasts"]),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    buf = BytesIO()
    np.savez_compressed(
        buf, **c, **{k + "_full": x for k, x in f.items()}, triples=counts
    )
    files["grades.npz"] = buf.getvalue()
    files["SHA256SUMS"] = "".join(
        f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())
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
            [sys.executable, "-B", "joint_check.py", "--write", "out.json"],
            cwd=target,
            env=env,
            check=True,
        )
        result = load_json(target / "out.json")
        return archive.read_bytes(), result


def release(fits, verify=False):
    path = D.DIR / f"summary_{fits}.json"
    record = load_json(path)
    c, f, cubes, sign = study.collect(fits)
    old, sign["prior"] = study.reference(fits)
    assert sign == record["manifest"]
    for kind, arrays in [("conflict", c), ("full", f)]:
        for name, x in arrays.items():
            ix = pack.order("triple-" + kind + "-" + name, len(x))
            arrays[name] = pack.bits(x[ix])
    files = payload(c, f, cubes, D.letters.locked(), old)
    archive, result = run(files)

    def compare(x, y):
        if type(x) is dict:
            assert set(x) == set(y)
            for k in x:
                if k not in ("ci95", "joint"):
                    compare(x[k], y[k])
        elif type(x) is list:
            for a, b in zip(x, y, strict=True):
                compare(a, b)
        elif type(x) is float:
            assert abs(x - y) < 1e-8
        else:
            assert x == y, (x, y)

    compare(record["result"], result)
    report = dict(
        source=sha256_file(path),
        generator=sha256_file(__file__),
        archive=sha256(archive).hexdigest(),
        hashes={k: sha256(v).hexdigest() for k, v in files.items()},
        primary=result["primary"],
    )
    dest = PAPER / ("joint.zip" if fits == 3 else "build/joint-first.zip")
    proof = D.DIR / f"release_{fits}.json"
    if not dest.exists() and not verify:
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(archive)
    assert dest.read_bytes() == archive
    if not proof.exists() and not verify:
        save_json(proof, report)
    assert report == load_json(proof)
    print("replayed all estimates and decisions", fits, report["archive"])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("fits", type=int, choices=(1, 3))
    ap.add_argument("--verify", action="store_true")
    release(**vars(ap.parse_args()))
