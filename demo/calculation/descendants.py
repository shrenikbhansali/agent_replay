"""Add independently checked numerical grades of the practice and single-view students."""

from io import BytesIO
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/v4"
REPORT = ROOT / "results/v4"


def code():
    return {
        k: (SRC / k).read_bytes() for k in ("practice_metrics.py", "logged_metrics.py")
    }


def records(pilot):
    # Key by teacher. For a given teacher, the recorded endpoints are unambiguous.
    result = {}

    def get(path, optional=False):
        f = REPORT / (path + ".json")
        if optional and not f.exists():
            return None
        return json.loads(f.read_text())

    for m in ("o37", "qwen3"):
        stage = (
            "all"
            if not pilot or get("answer_practice/" + m + "_all", True)
            else "pilot"
        )
        path = f"answer_practice/{m}_{stage}"
        if get(path, pilot):
            result[f"practice-{m}"] = (path, m, stage)
    for group in (("o37", "qwen3"), ("ms24", "phi14")):
        pairs = [(m, r) for m in group for r in ("o37", "qwen3") if m != r]
        rise = any(
            (get(f"logged_teacher/results/{m}_{r}_1", pilot) or {}).get(
                "advance", False
            )
            for m, r in pairs
        )
        for m, r in pairs:
            stem = f"logged_teacher/results/{m}_{r}_"
            bank = [
                get("logged_teacher/bank/" + m + "_" + a + "_191001", pilot)
                for a in (("stock",) if m in ("ms24", "phi14") else ("forkF", "forkL"))
            ]
            if any(not v or not v["eligible"] for v in bank):
                continue
            n = 3 if rise and (not pilot or get(stem + "3", True)) else 1
            if get(stem + str(n), pilot):
                result[f"logged-{m}-{r}"] = (stem + str(n), m, r, n)
    return result


def parts(pilot):
    from v4 import practice_report, logged_report

    out = code()
    for label, (path, *args) in records(pilot).items():
        doc = json.loads((REPORT / (path + ".json")).read_text())
        if label.startswith("practice-"):
            arrays, proof = practice_report.bundle(*args)
            assert (
                proof == doc["audit"]
                and sha256(out["practice_metrics.py"]).hexdigest() == doc["calculator"]
            )
        else:
            arrays, proof = logged_report.bundle(*args)
            assert (
                proof == doc["proof"]
                and sha256(out["logged_metrics.py"]).hexdigest() == doc["estimator"]
            )
            assert sha256(out["practice_metrics.py"]).hexdigest() == doc["sampler"]
        assert all(
            z.dtype == np.uint8 and np.isin(z, [0, 1]).all() for z in arrays.values()
        )
        stream = BytesIO()
        np.savez_compressed(stream, **arrays)
        out[label + ".npz"] = stream.getvalue()
    return out
