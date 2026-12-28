"""Produce a deterministic anonymous package directly from the source files."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
# Keep the functions used in the search and omit unrelated campaign CLIs.
BUNDLES = {
    "champion": (
        "from math import lcm\nimport numpy as np\nimport ppe\nimport match",
        ["problem", "merge"],
    ),
    "rank_space": ("import numpy as np", ["candidates"]),
    "bands": (
        "import warnings\nimport numpy as np\nimport rank_space as ranks",
        ["plan", "system", "seek"],
    ),
}


def reduced(name):
    intro, names = BUNDLES[name]
    s = (HERE / (name + ".py")).read_text()
    parts = [
        ast.get_source_segment(s, t)
        for t in ast.parse(s).body
        if isinstance(t, ast.FunctionDef) and t.name in names
    ]
    assert len(parts) == len(names)
    return ("\n\n\n".join([intro, *parts]) + "\n").encode()


def members():
    data = {
        name: (HERE / name).read_bytes()
        for name in [
            "ppe.py",
            "match.py",
            "find_gpqa.py",
            "audit_gpqa.py",
            "find_joint.py",
            "audit_joint.py",
        ]
    }
    data.update({name + ".py": reduced(name) for name in BUNDLES})
    for name, source in data.items():
        compile(source, name, "exec")
    inc = HERE.parents[1] / "results/v4/matching/swap/incumbents"
    coeff = {}
    for task in ("gpqa", "ifeval"):
        k = task + "_records.json"
        data[k] = (inc / k).read_bytes()
        source = json.loads((inc / (task + "_upper.json")).read_bytes())
        coeff[task] = {
            g: [w["gaps"] + w["controls"] for w in r]
            for g, r in source["bounds"].items()
        }
    data["multipliers.json"] = json.dumps(
        coeff, separators=(",", ":"), sort_keys=True
    ).encode()
    data["README.md"] = (HERE / "GPQA.md").read_bytes()
    data["requirements.txt"] = b"numpy>=1.24\nscipy>=1.10\n"
    data["SHA256SUMS"] = (
        "".join(
            f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k, b in sorted(data.items())
        )
    ).encode()
    return data


def pack(path):
    with ZipFile(path, "w") as f:
        for name, data in sorted(members().items()):
            assert not any(
                s in data
                for s in [
                    b"/storage/",
                    b"/home/",
                    b"git@",
                    b"agent_replay",
                    b"research-acl-",
                ]
            )
            header = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            header.external_attr = 0o100644 << 16
            f.writestr(header, data, compress_type=ZIP_DEFLATED, compresslevel=9)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    pack(args.output)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())
