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
    import student_pack

    return {
        **student_pack.extra(),
        "issued.py": Path(__file__).with_name("issued.py").read_bytes(),
        **{
            k: (SRC / k).read_bytes()
            for k in ("practice_metrics.py", "logged_metrics.py")
        },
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
        pairs = [
            (m, r)
            for m, r in pairs
            if all(
                (get(f"logged_teacher/bank/{m}_{a}_191001", pilot) or {}).get(
                    "eligible", False
                )
                for a in (("stock",) if m in ("ms24", "phi14") else ("forkF", "forkL"))
            )
        ]
        rise = any(
            (get(f"logged_teacher/results/{m}_{r}_1", pilot) or {}).get(
                "advance", False
            )
            for m, r in pairs
        )
        # Use the same number of fits in both directions of a pilot table.
        # Release builds always require the complete prespecified expansion.
        ready = not pilot or all(
            get(f"logged_teacher/results/{m}_{r}_3", True) for m, r in pairs
        )
        n = 3 if rise and ready else 1
        for m, r in pairs:
            stem = f"logged_teacher/results/{m}_{r}_"
            if get(stem + str(n), pilot):
                result[f"logged-{m}-{r}"] = (stem + str(n), m, r, n)
    return result


def issuance():
    from v4 import logged_data as d
    from tiebench import hx, sha256_file
    import issued

    out = {}
    listed = None
    for f in sorted((d.OUT / "bank").glob("*.json")):
        v = json.loads(f.read_bytes())
        path = d.HOME / "bank" / (f.stem + ".gz")
        assert sha256_file(path) == v["file"]
        _, rows = list(d.d.cache.decode(path))
        if listed is None:
            listed = [r[0] for r in rows]
        assert listed == [r[0] for r in rows] and hx(rows) == v["entries"]
        z = np.array([r[1:] for r in rows], np.int8)
        assert all(v[k] == value for k, value in issued.count(z).items())
        out[f.stem] = z
    stream = BytesIO()
    np.savez_compressed(stream, **out)
    assert set(issued.audit(BytesIO(stream.getvalue()))) == set(out)
    return stream.getvalue()


def manifest():
    import relay_pack
    import student_pack

    source = {**relay_pack.bundle()[0], **student_pack.extra()}
    signature = sha256(b"".join(source[k] for k in sorted(source))).hexdigest()
    inspect = sha256(
        Path(__file__).with_name("verify_descendants.py").read_bytes()
    ).hexdigest()
    return signature, inspect


def verified_students():
    from v4 import logged_data as d, practice_data as p, RUN

    signature, inspect = manifest()
    for kind, report, size, names in (
        ("practice", p.OUT, 7, d.WRITERS),
        ("logged", d.OUT, 4, d.MODELS),
    ):
        seeds = p.src.SEEDS if kind == "practice" else d.SEEDS
        for m in names:
            for num, s in enumerate(seeds, 1):
                if kind == "logged":
                    banks = list((report / "bank").glob(f"{m}_*_{s}.json"))
                    if not banks:
                        assert num > 1
                        continue
                    assert len(banks) == (2 if m in d.WRITERS else 1)
                    amount = sum(
                        (2 if m in d.WRITERS else 4)
                        * json.loads(f.read_bytes())["eligible"]
                        for f in banks
                    )
                else:
                    amount = size
                docs = {
                    f.stem: sha256(f.read_bytes()).hexdigest()
                    for f in (report / "checks").glob(f"{m}_*{s}*.json")
                }
                assert len(docs) == amount and amount in (0, size), (
                    kind,
                    m,
                    s,
                    len(docs),
                    amount,
                )
                path = (
                    RUN
                    / "calculation_release"
                    / f"children_{kind}_{m}_{num}_{signature}_{amount}.json"
                )
                v = json.loads(path.read_bytes())
                assert v == dict(
                    stage=kind,
                    teacher=m,
                    fit=num,
                    sources=signature,
                    inspect=inspect,
                    streams=amount,
                    graded=docs,
                )
    return True


def parts(pilot):
    from v4 import practice_report, logged_report

    if not pilot:
        assert verified_students()
    out = code()
    out["issued.npz"] = issuance()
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
