"""Load the anonymous numerical release. Only local, checked code is imported."""

# ruff: noqa: E402
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEMO = ROOT / "demo/calculation"
sys.path.append(str(ROOT / "src/v4"))
sys.path.append(str(ROOT / "src"))
sys.path.insert(0, str(DEMO))
import evaluate as ev
from sources import modules
from relay_pack import extra
import effective_mass
import descendants
import practice_metrics
import logged_metrics
import numpy as np


def fingerprint(blob):
    return sha256(blob).hexdigest()


def expected(pilot, digit=False, relay=("o37", "qwen3")):
    kinds = (
        "one",
        "paired",
        "ordinary",
        "replay",
        "path",
        "trace",
        "transfer",
        "stock",
        "free",
        "word",
        "whole",
    )
    main = ("gsm", "svamp", "tab")
    out = set()
    for k in kinds:
        for m in ("qwen3", "o37"):
            tests = ("asdiv", "singleop", "svamp") if k in kinds[:3] else main
            for t in tests:
                if not (pilot and k == "stock" and t == "tab"):
                    out.add("-".join([k, m, t]))
    if not pilot:
        out |= {f"trace-{m}-{t}" for m in ("q314", "gr8") for t in main}
        for m in ("o37", "qwen3"):
            out |= {f"draft-{m}-{t}" for t in main}
            out |= {f"stop-{m}-{t}" for t in main}
            out |= {f"student-{m}-{t}" for t in main}
            out.add(f"lesson-{m}-gsm")
            if m in relay:
                out |= {f"relay-{m}-{t}" for t in (*main, "asdiv", "singleop", "short")}
            if digit:
                out |= {f"digit-{m}-{t}" for t in main}
            out.add(f"teach-{m}-gsm")
            out |= {f"title-{m}-{t}" for t in ("svamp", "singleop", "asdiv", "add")}
            out |= {
                f"{k}-{m}-{t}"
                for k in ("grad", "adam")
                for t in (*main, "apps", "bird", "spider")
            }
            out |= {
                f"rules-{m}-{t}"
                for t in (
                    "asdiv",
                    "singleop",
                    "svamp",
                    "add",
                    "longgsm",
                    "longtab",
                    "longsvamp",
                )
            }
    return out


@contextmanager
def unpack(pilot=False):
    """Check flat names, payload digests and exact local implementation before IO."""
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    archive = HERE / ("build/pilot-only.zip" if pilot else "supplement.zip")
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        with ZipFile(archive) as f:
            names = f.namelist()
            assert names == sorted(set(names)) and len(names) < 240
            assert all(
                re.fullmatch(r"[a-zA-Z0-9_-]+(?:\.[a-z0-9]+)?", s) for s in names
            )
            assert sum(i.file_size for i in f.infolist()) < 512 * 1024**2
            receipt = f.read("SHA256SUMS").decode().splitlines()
            assert [x[66:] for x in receipt] == [x for x in names if x != "SHA256SUMS"]
            book = json.loads(f.read("panels_grade.json"))
            assert book["pilot"] == pilot and book["version"] == 2
            keys = set(book["files"])
            if pilot:
                assert expected(True) <= keys <= expected(False, True)
            else:
                run_digit = any(
                    json.loads(
                        (ROOT / f"results/v4/inheritance/{m}_screen.json").read_text()
                    )["advance"]
                    for m in ("o37", "qwen3")
                )
                bank = ROOT / "results/v4/checked_transfer/bank"
                relay = [
                    m
                    for m in ("o37", "qwen3")
                    if json.loads((bank / (m + "_186001.json")).read_text())["eligible"]
                ]
                assert keys == expected(False, run_digit, relay)
            code = modules()
            code.update(extra())
            code.update(effective_mass.parts())
            for name in [
                "replicate.py",
                "score_fits.py",
                "generator_cases.py",
                "evaluate.py",
                "verify.py",
                "README.md",
            ]:
                code[name] = (DEMO / name).read_bytes()
            code["requirements.txt"] = b"numpy>=1.24\n"
            code["verified_answers.py"] = (
                ROOT / "src/v4/verified_answers.py"
            ).read_bytes()
            code["digit_effects.py"] = (ROOT / "src/v4/digit_effects.py").read_bytes()
            code["joint_sample.py"] = (ROOT / "src/v4/joint_sample.py").read_bytes()
            code["fixed_sample.py"] = (ROOT / "src/v4/fixed_sample.py").read_bytes()
            code["display_tail.py"] = (ROOT / "src/v4/display_tail.py").read_bytes()
            code["resample.py"] = (DEMO / "resample.py").read_bytes()
            code["line_metrics.py"] = (ROOT / "src/v4/line_metrics.py").read_bytes()
            code.update(descendants.code())
            extras = {k + ".npz" for k in descendants.records(pilot)} | {"issued.npz"}
            assert set(names) == set(code) | extras | {k + ".npz" for k in keys} | {
                "SHA256SUMS",
                "panels_grade.json",
                "tallies.csv",
            }
            for line in receipt:
                name = line[66:]
                blob = f.read(name)
                assert line == fingerprint(blob) + "  " + name, name
                if name in code:
                    assert blob == code[name], name
                else:
                    (folder / name).write_bytes(blob)
        assert ev.counts(folder) == (folder / "tallies.csv").read_bytes()
        yield folder


class Grades:
    """The manuscript is always built from the committed zip, independent of local runs."""

    def __init__(self, pilot=False):
        with unpack(pilot) as folder:
            desc = (folder / "panels_grade.json").read_bytes()
            self.book = json.loads(desc)
            self.root = fingerprint(desc)
            self.pilot = self.book["pilot"]
            self.values = {}
            self.metrics = {}
            import issued

            self.issuance = issued.audit(folder / "issued.npz")
            self.later = {}
            for stub, (doc, *params) in descendants.records(pilot).items():
                with np.load(folder / (stub + ".npz"), allow_pickle=False) as f:
                    z = dict(f)
                stats = (
                    practice_metrics.report(z)
                    if stub.startswith("practice-")
                    else logged_metrics.report(z)["panels"]
                )
                self.later[stub] = (doc, stats, z)
            for tag in self.book["files"]:
                value = ev.read(tag, folder)
                self.values[tag] = value
                self.metrics[tag] = ev.summary(tag, value, self.book, 0, folder)

    def card(self, kind, m, t, scope="conflicts"):
        return self.metrics["-".join([kind, m, t])][scope]

    def value(self, kind, m, t):
        return self.values["-".join([kind, m, t])]

    def has(self, kind):
        return any(k.startswith(kind + "-") for k in self.values)
