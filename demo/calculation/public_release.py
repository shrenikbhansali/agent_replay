"""Extend the original public-list replication archive with numeric grades and checks."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "paper/calculation"
ORIGINAL = ROOT / "paper/branch/lists.zip"
REPORT = ROOT / "results/v4"
STUDY = "public_derivations"
WRITERS = ["o37", "qwen3"]


def sha(raw):
    return sha256(raw).hexdigest()


def read(name):
    return json.loads((REPORT / (name + ".json")).read_bytes())


def ledger(m, stage, n):
    if stage == "reflected":
        k = f"{m}_{n}"
        r = read("public_order/" + k)
        assert r["inventory"] == sha(
            (REPORT / "public_order/inventory.json").read_bytes()
        )
        assert r["program"] == sha(
            (ROOT / "src/v4/public_order_report.py").read_bytes()
        )
        assert r["plan"] == sha((ROOT / "prereg/v4_pass_order.md").read_bytes())
        orig = read(f"wild/{m}_all_{n}s")
        assert r["test"] == orig["included"]
        # The original study stores per-writer keys, the follow-up includes
        # the writer in each key. Match the complete sets of fit receipts.
        expected = {
            f"{m}_{key}": sig
            for key, sig in orig["sources"].items()
            if key.startswith("Logged_")
        }
        assert len(expected) == n
        for key in list(expected):
            other = key.replace("_Logged_", "_Reflect_")
            ref = REPORT / "public_order/checks" / (other + ".json")
            expected[other] = sha(ref.read_bytes())
        assert r["source"] == expected
        raw = (ROOT / "runs/v4/public_order" / (k + ".npz")).read_bytes()
        assert sha(raw) == r["archive"]
        digests = {
            t: sha(json.dumps(v, sort_keys=True, separators=(",", ":")).encode())
            for t, v in r["results"].items()
        }
        return (
            dict(rat=r["results"]["rational"]["n"], identities=r["test"]),
            raw,
            digests,
        )
    source = "wild" if stage == "all" else "wild_factorial"
    k = m + "_" + stage + "_" + str(n)
    r = read(STUDY + "/" + k)
    assert r["inputs"] == sha((REPORT / source / (k + "s.json")).read_bytes())
    assert r["original"] == sha(ORIGINAL.read_bytes())
    assert r["program"] == sha((ROOT / "src/v4/public_derivations.py").read_bytes())
    tables = read(source + "/" + k + "s")
    assert tables["sources"] == r["receipts"]
    raw = (ROOT / "runs/v4" / STUDY / (k + ".npz")).read_bytes()
    assert sha(raw) == r["archive"]
    estimates = {}
    for group, data in tables["results"].items():
        core = {f: v for f, v in data.items() if f != "endpoints"}
        estimates[group] = sha(
            json.dumps(core, sort_keys=True, separators=(",", ":")).encode()
        )
    return r, raw, estimates


def add_mirror(payload):
    r = read("public_order/inventory")
    assert not r["veto"]
    assert r["source"]["study"] == sha((ROOT / "prereg/v4_pass_order.md").read_bytes())
    r.pop("source")
    payload["pass_order.json"] = (
        json.dumps(r, indent=2, sort_keys=True) + "\n"
    ).encode()
    payload["mirror.py"] = (HERE / "mirror.py").read_bytes()
    script = payload["writer.py"].decode()
    for old, new in [
        ('*history.EXTRA, "base"', '*history.EXTRA, "Reflect", "base"'),
        (
            "                return seq, proof",
            '                if label == "Reflect":\n                    from mirror import paired\n                    return paired(settings, tok, cache, seq, proof)\n                return seq, proof',
        ),
    ]:
        assert script.count(old) == 1
        script = script.replace(old, new)
    compile(script, "writer.py", "exec")
    payload["writer.py"] = script.encode()


def release(pilot, check):
    n = 1 if pilot else 3
    path = PAPER / ("build/list-pilot.zip" if pilot else "selection.zip")
    known = "39edb9ff33215c2828a84b72ecba1ecc1c613d097920aa87844efe7993483f5c"
    assert sha(ORIGINAL.read_bytes()) == known
    with ZipFile(ORIGINAL) as z:
        payload = {k: z.read(k) for k in z.namelist()}
    assert {a: sha(b) for a, b in payload.items() if a != "SHA256SUMS"} == {
        a[66:]: a[:64] for a in payload.pop("SHA256SUMS").decode().splitlines()
    }
    payload["public_checks.py"] = (HERE / "public_checks.py").read_bytes()
    add_mirror(payload)
    active = ["all"] if pilot else ["all", "factorial", "reflected"]
    book = dict(writers=WRITERS, fits=n, series=active, digests={})
    anchors = set()
    for m in WRITERS:
        for stage in active:
            r, raw, digests = ledger(m, stage, n)
            anchors.add((r["rat"], r["identities"]))
            k = m + "_" + stage
            payload[k + ".npz"] = raw
            book["digests"][k] = digests
    assert len(anchors) == 1
    book["rational"] = anchors.pop()[0]
    payload["grades.json"] = (
        json.dumps(book, indent=2, sort_keys=True) + "\n"
    ).encode()
    payload["README.md"] = (
        (HERE / "PUBLIC.md").read_bytes() + b"\n\n" + payload["README.md"]
    )
    payload["SHA256SUMS"] = "".join(
        f"{sha(x)}  {p}\n" for p, x in sorted(payload.items())
    ).encode()
    with TemporaryDirectory(dir=PAPER / "build") as tmp:
        dest = Path(tmp)
        pack = dest / "bundle.zip"
        with ZipFile(pack, "w") as z:
            for k, v in sorted(payload.items()):
                assert Path(k).name == k
                head = ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0))
                head.external_attr = 0o100644 << 16
                z.writestr(head, v, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(pack) as z:
            assert z.testzip() is None and z.namelist() == sorted(set(payload))
            z.extractall(dest)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        for f in ("public_checks.py", "cross_checks.py"):
            subprocess.run([sys.executable, "-B", f], cwd=dest, env=env, check=True)
        outcome = pack.read_bytes()
        if not check:
            path.write_bytes(outcome)
        assert path.read_bytes() == outcome
        print(path.name, len(payload), len(outcome), sha(outcome))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--check", action="store_true")
    release(**vars(cli.parse_args()))
