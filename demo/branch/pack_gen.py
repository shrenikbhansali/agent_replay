"""Build the open release reconstruction without local data, logs or identifiers."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
DATA = BASE / "results/v4"
SOURCES = [
    ("tiebench/__init__", "hx"),
    (
        "exp1302b_genselect_audit",
        "RE_DECL_K RE_RANGE_K RE_SOL_HDR RE_JUDGMENT RE_JUDGMENT_ANY RE_SOL_REF extract_last_boxed normalize_math_ans answers_match parse_genselect_row",
    ),
    (
        "exp1318_e16_genselect_perm",
        "RE_ORD RE_BARE_IDX RE_RANGE_DASH RE_SOL_PHRASE RE_JUDG_LINE RE_PRED_JUDG remap_rationale validate_roundtrip_remap _extract_problem_stem",
    ),
    ("v4/math_data", "boxed numeric normalize signature"),
    (
        "v4/derivation_data",
        "ARMS VIEWS GUIDE READERS strict_eval change display prompt encode views",
    ),
    ("v4/wild_bank", "SIZE count split parse length_filter inventory select"),
    ("v4/wild_data", "signed prepare"),
    ("v4/report_derivations", "scores contrast events point record panel"),
    ("v4/name_run", "weights"),
    ("v4/single_pass", "total_loss fit"),
    ("v4/crossover", "infer"),
]


def source():
    text = [
        '''"""Functions used in the experiment. Local data access is supplied by the caller."""
from __future__ import annotations
from collections import Counter
from typing import Any, Optional, List, Dict
from fractions import Fraction
from decimal import Decimal
from statistics import mean, median
import hashlib
import json
import random
import math
import re
import sys
import time

import numpy as np

d = data = sys.modules[__name__]
'''
    ]
    for name, labels in SOURCES:
        raw = (BASE / "src" / (name + ".py")).read_text()
        found = set()
        for obj in ast.parse(raw).body:
            if isinstance(obj, ast.FunctionDef):
                key = obj.name
            elif isinstance(obj, ast.Assign) and isinstance(obj.targets[0], ast.Name):
                key = obj.targets[0].id
            else:
                continue
            if key not in labels.split():
                continue
            found.add(key)
            body = ast.get_source_segment(raw, obj)
            if key == "parse":
                body = (
                    body[: body.index("    from exp")]
                    + body[body.index('    counts["scanned"]') :]
                )
                # Delay the split and filter to reconstruct the previous panel from
                # the same scan. The caller then applies the original eligibility rule.
                split = body.index('    count(counts, "holdout"')
                body = body[:split] + body[body.index("    return held,", split) :]

            if key == "scores":
                body = body.replace(
                    "    from exp1302b_genselect_audit import extract_last_boxed, answers_match\n",
                    "",
                )
            if key == "prepare":
                body = body.replace(
                    "def prepare(cfg, tok):", "def prepare(cfg, tok, examples):"
                ).replace(
                    "    rows, test = bank.load()",
                    "    rows, test = list(examples[0]), examples[1]",
                )
            if key == "panel":
                ret = body.index("    return dict(n=k, draws=")
                body = (
                    body[:ret]
                    + "    answer = "
                    + body[ret + 11 :]
                    + """
    from comparisons import histories
    other = histories(arms,metric,truth,seeds,draws,record)
    if other:
        answer["history"] = other
    return answer
"""
                )
            if key == "total_loss":
                body = body.replace(
                    "    j, other, strength = change",
                    """    if isinstance(change, dict):
        j = change['index']
        labels = change['tokens']
        assert 0 <= j < len(loss) and len(set(labels)) >= 2
        assert min(labels) >= 0 and max(labels) < logits.shape[-1]
        # Keep multiplicities when several acceptable solutions start alike.
        return loss.sum() + (logits[j, target[j]] - logits[j, labels].mean())
    j, other, strength = change""",
                )
            if key == "fit":
                body = body.replace("design=d):", "design):")
            if key == "infer":
                body = body.replace(
                    "    from .choice import Example, digits, logits",
                    "    assert not cfg['probe']",
                )
                body = body.replace(
                    "    choices = torch.tensor(digits(tok, 2), device=model.device)\n",
                    "",
                )
                i = body.index('            if cfg["probe"]:')
                j = body.index("                enc = tok.pad(", i)
                k = body.index("\n            i ", j)
                body = (
                    body[:i]
                    + "\n".join(row[4:] for row in body[j:k].split("\n"))
                    + body[k:]
                )
            text.append(body)
        assert found == set(labels.split()), (
            name,
            found.symmetric_difference(set(labels.split())),
        )
    return "\n\n".join(text) + "\n"


def read(path):
    return json.loads(path.read_bytes())


def evidence():
    release = read(DATA / "gs/release.json")
    runs = {}
    models = {}
    for k in ("o37", "qwen3"):
        runs[k] = {}
        for seed in range(162101, 162104):
            rec = read(DATA / f"wild/enrolled/{k}_{seed}.json")
            del rec["train"]["configuration"]
            runs[k][str(seed)] = rec
        ex = read(DATA / "writer_audit/aggregates.json")["examples"][k]
        ids = read(DATA / f"wild/checks/{k}_Logged_162101.json")["config"]["identity"]
        models[k] = dict(repo=ex["repo"], revision=ex["revision"], files=ids)
    m = read(DATA / "math_development.json")
    math = dict(revision=m["revision"], sha=m["sha"], panel=m["panel"])
    slates = read(DATA / "gs/census.json")["enrollment"]
    rec = read(DATA / "wild/sample.json")
    del rec["spec"]
    return dict(
        release=release,
        math=math,
        repair=dict(n=slates["n"], ordered=slates["ordered"]),
        sample=rec,
        models=models,
        seeds=runs,
    )


def pack(name):
    payload = {
        "README.md": (HERE / "PUBLIC_LISTS.md").read_bytes(),
        "mechanics.py": source().encode(),
        "cross_checks.py": (HERE / "cross_checks.py").read_bytes(),
        "comparisons.py": (HERE / "comparisons.py").read_bytes(),
        "history.py": (HERE / "history.py").read_bytes(),
        "lists.py": (HERE / "lists.py").read_bytes(),
        "writer.py": (HERE / "writer.py").read_bytes(),
        "evidence.json": (
            json.dumps(evidence(), sort_keys=True, ensure_ascii=True, indent=2) + "\n"
        ).encode(),
    }
    payload["SHA256SUMS"] = "".join(
        f"{sha256(payload[k]).hexdigest()}  {k}\n" for k in sorted(payload)
    ).encode()
    with ZipFile(name, "w") as z:
        for k, v in sorted(payload.items()):
            for tag in (
                b"/storage/",
                b"/home/",
                b"/scratch/",
                b"git@",
                b"research-acl-",
                b"agent_replay",
                b"SLURM_JOB",
            ):
                assert tag not in v, (tag, k)
            if k.endswith(".py"):
                compile(v, k, "exec")
            entry = ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, v, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(sha256(Path(name).read_bytes()).hexdigest())


if __name__ == "__main__":
    pack(sys.argv[1])
