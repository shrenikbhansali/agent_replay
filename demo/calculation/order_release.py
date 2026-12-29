"""Recheck and publish outcomes of crossing judge letters with display rules."""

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
from v4 import order_letter_report as study, forecast_metrics
import pack

D = study.d
M = study.metrics
HERE = Path(__file__).resolve().parent
PAPER = pack.ROOT / "paper/calculation"


def compare(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for key in x:
            compare(x[key], y[key])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            compare(a, b)
    elif isinstance(x, float):
        assert abs(x - y) < 1e-8, (x, y)
    else:
        assert x == y, (x, y)


def payload(c, f):
    files = {
        p.name: p.read_bytes()
        for p in [
            HERE / "order_check.py",
            HERE / "pairing.py",
            HERE / "ORDER.md",
            Path(M.__file__),
            Path(forecast_metrics.__file__),
            D.letters.fc.RECEIPT,
        ]
    }
    files["forecasts.json"] = files.pop("predictions.json")
    buf = BytesIO()
    np.savez_compressed(buf, **c, **{t + "_full": x for t, x in f.items()})
    files["outcomes.npz"] = buf.getvalue()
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
            [sys.executable, "-B", "pairing.py", "--test"],
            cwd=target,
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-B", "order_check.py", "--write", "out.json"],
            cwd=target,
            env=env,
            check=True,
        )
        result = load_json(target / "out.json")
        return archive.read_bytes(), result


def release(fits, verify=False):
    file = D.DIR / f"summary_{fits}.json"
    raw = load_json(file)
    c, f, provenance = study.collect(fits)
    assert raw["manifest"] == provenance
    for arrays, mode in ((c, "conflict"), (f, "full")):
        for t, x in arrays.items():
            arrays[t] = pack.bits(
                x[pack.order("letter-by-order-" + mode + "-" + t, len(x))]
            )
    contents = payload(c, f)
    archive, result = run(contents)

    # Permuting questions changes finite Monte Carlo intervals. The check
    # reconstructs every point and fit on the published order and checks
    # the registered directional decisions against the original analysis.
    def points(obj):
        if isinstance(obj, dict):
            return {k: points(v) for k, v in obj.items() if k not in ("joint", "ci95")}
        return obj

    compare(points(raw["result"]), points(result))
    path = PAPER / ("order.zip" if fits == 3 else "build/order-first.zip")
    proof = D.DIR / f"release_{fits}.json"
    receipt = dict(
        archive=sha256(archive).hexdigest(),
        source=sha256_file(file),
        generator=sha256_file(__file__),
        utility={
            k: sha256(v).hexdigest() for k, v in contents.items() if k.endswith(".py")
        },
        panel=result["groups"]["panel/both"],
    )
    if not verify and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive)
    assert path.read_bytes() == archive
    if not verify and not proof.exists():
        save_json(proof, receipt)
    assert load_json(proof) == receipt
    print("validated", len(archive), receipt["archive"])


if __name__ == "__main__":
    q = ArgumentParser()
    q.add_argument("fits", type=int, choices=(1, 3))
    q.add_argument("--verify", action="store_true")
    release(**vars(q.parse_args()))
