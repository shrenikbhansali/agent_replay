"""Create a portable audit, including the exact relevant training functions."""

import argparse
import ast
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import json

HERE = Path(__file__).parent.resolve()
BASE = HERE.parents[1]
SELECT = {
    "tiebench/__init__": ["hx"],
    "exp1307_nonpos_and_dose": ["render_sql_prompt"],
    "exp1309_wave4_competence_and_remedies": ["_render_unaided_prompt"],
    "exp1317_e82_lcb_upgrade": ["_render_sd", "_render_unaided"],
    "v4/name_design": ["encode", "response"],
    "v4/weight_design": ["branch"],
    "v4/token_credit": ["ARMS", "credit_masks", "design", "assemble"],
    "v4/opposition": ["opposing"],
    "v4/name_run": ["weights", "fit"],
}


def parts():
    pre = '''"""Functions from the training implementation, stripped of campaign entry points."""
from collections import Counter
from typing import List, Dict, Any, Optional
import random
import hashlib
import math
import time
import json
import numpy as np
'''
    blocks = [pre]
    for name, keep in SELECT.items():
        file = BASE / "src" / (name + ".py")
        raw = file.read_text()
        found = []
        for obj in ast.parse(raw).body:
            if isinstance(obj, ast.FunctionDef):
                key = obj.name
            elif isinstance(obj, ast.Assign) and isinstance(obj.targets[0], ast.Name):
                key = obj.targets[0].id
            else:
                continue
            if key in keep:
                text = ast.get_source_segment(raw, obj)
                if key == "fit":
                    text = text.replace("design=d):", "design):")
                blocks.append(text)
                found.append(key)
        assert set(found) == set(keep)
    return ("\n\n\n".join(blocks) + "\n").encode()


def pack(path):
    data = {
        k: (HERE / k).read_bytes()
        for k in ("audit_writer.py", "examples.py", "README.md")
    }
    data["production.py"] = parts()
    data["requirements.txt"] = b"numpy>=1.24\n"
    summary = json.loads(
        (BASE / "results/v4/writer_audit/aggregates.json").read_bytes()
    )
    data["aggregates.json"] = (
        json.dumps(summary, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    for k, v in data.items():
        if k.endswith(".py"):
            compile(v, k, "exec")
        assert not any(
            z in v
            for z in (
                b"/storage/",
                b"/home/",
                b"agent_replay",
                b"research-acl-",
                b"git@",
            )
        )
    data["SHA256SUMS"] = (
        "".join(
            f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k, b in sorted(data.items())
        )
    ).encode()
    with ZipFile(path, "w") as f:
        for k, v in sorted(data.items()):
            header = ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0))
            header.external_attr = 0o100644 << 16
            f.writestr(header, v, compress_type=ZIP_DEFLATED, compresslevel=9)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    pack(args.output)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())
