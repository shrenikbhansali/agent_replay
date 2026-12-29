"""Publish only the numerical outcomes, their schemas and the open replication code."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import json
import re
import subprocess
import sys

import sources
import relay_pack
import effective_mass
import descendants
import pack
import evaluate


def digest(blob):
    return sha256(blob).hexdigest()


def implementation():
    docs = sources.modules()
    docs["replicate.py"] = (pack.HERE / "replicate.py").read_bytes()
    signature = digest(b"".join(docs[k] for k in sorted(docs)))
    return docs, signature


def verified_release(pilot):
    data, signature = implementation()
    local = pack.RAW / "calculation_release"
    for m in pack.WRITERS:
        for recipe, total in (("mixed", 15), ("paired", 9)):
            records = [
                json.loads(k.read_text())
                for k in local.glob(f"{m}_{recipe}_{signature}_*.json")
            ]
            assert records and max(x["grades"] for x in records) >= (
                2 if pilot else total
            ), (m, recipe, signature)
    extra, transfer_sig = relay_pack.bundle()
    assert all(extra[k] == v for k, v in data.items())
    data.update(extra)
    data.update(effective_mass.parts())
    if not pilot:
        path = pack.ROOT / "results/v4/checked_transfer"
        inspector = digest((pack.HERE / "verify_relay.py").read_bytes())
        for m in pack.WRITERS:
            expected = [
                json.loads(p.read_text())
                for p in sorted((path / "bank").glob(m + "_*.json"))
            ]
            assert len(expected) in (1, 3)
            fits = sum(x["eligible"] for x in expected)
            receipts = [
                json.loads(p.read_text())
                for stage in ("pilot", "all", "teachers")
                for p in local.glob(f"relay_{m}_{stage}_{transfer_sig}_*.json")
            ]
            assert any(
                x["fits"] == fits
                and x["graded"] == 3 * fits
                and x["roster"] == digest((path / "problems.json").read_bytes())
                and x["inspect"] == inspector
                for x in receipts
            ), (m, transfer_sig, fits)
    for name in (
        "verify.py",
        "README.md",
        "evaluate.py",
        "score_fits.py",
        "generator_cases.py",
    ):
        data[name] = (pack.HERE / name).read_bytes()
    data["requirements.txt"] = b"numpy>=1.24\n"
    data["verified_answers.py"] = (
        pack.ROOT / "src/v4/verified_answers.py"
    ).read_bytes()
    data["digit_effects.py"] = (pack.ROOT / "src/v4/digit_effects.py").read_bytes()
    data["joint_sample.py"] = (pack.ROOT / "src/v4/joint_sample.py").read_bytes()
    data["fixed_sample.py"] = (pack.ROOT / "src/v4/fixed_sample.py").read_bytes()
    data["display_tail.py"] = (pack.ROOT / "src/v4/display_tail.py").read_bytes()
    data["resample.py"] = (pack.HERE / "resample.py").read_bytes()
    data["line_metrics.py"] = (pack.ROOT / "src/v4/line_metrics.py").read_bytes()
    data.update(descendants.parts(pilot))
    for k, v in data.items():
        if k.endswith(".py"):
            compile(v, k, "exec")
        assert not re.search(
            rb"(/storage/|/scratch/|/home/|/tmp/|SLURM_|sbhansali|research-acl|hf_\w{20,}|agent_replay)",
            v,
        ), k
        assert Path(k).name == k
    paths = pack.pack(pilot)
    assert all(
        k.name == "panels_grade.json" or re.fullmatch(r"[a-z0-9-]+\.npz", k.name)
        for k in paths
    )
    for file in paths:
        assert file.is_file() and not file.is_symlink()
        data[file.name] = file.read_bytes()
    assert len(data["panels_grade.json"]) > 1000
    data["tallies.csv"] = evaluate.counts(pack.TEMP)
    data["SHA256SUMS"] = "".join(
        f"{digest(v)}  {k}\n" for k, v in sorted(data.items())
    ).encode()
    return data


def build(pilot, check):
    file = pack.PAPER / ("build/pilot-only.zip" if pilot else "supplement.zip")
    data = verified_release(pilot)
    with TemporaryDirectory(dir=pack.PAPER / "build") as tmp:
        folder = Path(tmp)
        candidate = folder / "package.zip"
        with ZipFile(candidate, "w") as stream:
            for k, v in sorted(data.items()):
                header = ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0))
                header.external_attr = 0o100644 << 16
                stream.writestr(header, v, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(candidate) as stream:
            assert stream.testzip() is None
            assert stream.namelist() == sorted(data)
            stream.extractall(folder)
        subprocess.run(
            [sys.executable, "-B", "verify.py"] + (["--allow-pilot"] if pilot else []),
            cwd=folder,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-B", "check_credit.py"], cwd=folder, check=True
        )
        content = candidate.read_bytes()
        if not check:
            file.write_bytes(content)
        assert content == file.read_bytes()
    print("Verified", file.name, len(data), len(content), digest(content), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    build(args.pilot, args.check)
