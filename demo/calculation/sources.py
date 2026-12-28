"""Assemble the exact numerical methods, with portable file inputs for the study."""

import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"


def pick(name, keep):
    path = SRC / ((name if "/" in name else "v4/" + name) + ".py")
    source = path.read_text()
    codes = {}
    wanted = keep.split()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            k = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            k = node.targets[0].id
        else:
            continue
        if k in wanted:
            assert k not in codes
            codes[k] = ast.get_source_segment(source, node)
    assert set(codes) == set(wanted), (name, set(wanted) - set(codes))
    return "\n\n\n".join(codes[k] for k in wanted) + "\n"


def changed(s, *pairs):
    for before, after in pairs:
        assert s.count(before) == 1, before
        s = s.replace(before, after)
    return s


def modules():
    files = {}

    def add(name, *parts):
        s = "\n\n".join(x.strip() for x in parts) + "\n"
        compile(s, name + ".py", "exec")
        files[name + ".py"] = s.encode()

    add("arithmetic_language", (SRC / "v4/exact_expression.py").read_text())
    add(
        "masking",
        "from collections import Counter",
        pick("weight_design", "branch"),
        changed(
            pick("token_credit", "ARMS credit_masks"),
            ("        l = masks", "        later = masks"),
            ("        assert f == [l[i]", "        assert f == [later[i]"),
        ),
    )
    add(
        "fit_core",
        """from typing import Any
from types import SimpleNamespace
import hashlib
import json
import math
import random
import time
import numpy as np
""",
        pick("tiebench/__init__", "hx"),
        pick("name_run", "weights"),
        pick("mode_engine", "fit"),
        pick("name_design", "encode"),
        "name_design=SimpleNamespace(encode=encode)",
        pick("invoice_run", "encode labels"),
        pick("once_run", "token_paths"),
        changed(
            pick("crossover", "infer"),
            ("    choices = torch.tensor(digits(tok, 2), device=model.device)\n", ""),
            (
                "    from .choice import Example, digits, logits",
                '    assert not cfg["probe"]',
            ),
            (
                pick("crossover", "infer")
                .split('            if cfg["probe"]:', 1)[1]
                .split("            else:", 1)[0],
                '\n                raise ValueError("Only free generation is supported")\n',
            ),
        ),
    )
    add(
        "materials",
        """from pathlib import Path
from fractions import Fraction
from hashlib import sha256
import json
import re
import arithmetic_language as expr

HOME = Path("data")
PROPOSALS = Path("offers")
def sha256_file(path):
    return sha256(path.read_bytes()).hexdigest()

def load_json(path):
    return json.loads(path.read_text())

def model_path(key):
    return Path("models")/key
""",
        changed(
            pick(
                "equation_bank",
                "TEMPLATE DATE SOURCES PARTS exact cases materials prep render",
            ),
            ('NEW / "computation/gsmtrain.jsonl"', 'HOME / "gsmtrain.jsonl"'),
            ('NEW / "orientation_output/gsm.jsonl"', 'HOME / "gsmtest.jsonl"'),
            ('NEW / "computation/svamp.json"', 'HOME / "svamp.json"'),
            ('NEW / "tabmwp/dev.json"', 'HOME / "tabmwp-dev.json"'),
            ('    assert sha256_file(ROOT / "prereg/v4_equations.md") == LOCK\n', ""),
        ),
        pick("equation_grade", "inspect legal success literal_values mentions"),
        """def roster(name,part):
    assert name=="o37" and part=="train"
    q=cases(part)
    pairs=[]
    for reader in ("o37","qwen3"):
        proposals=load_json(PROPOSALS/(reader+".json"))
        assert [r["id"] for r in proposals]==[a[0] for a in q]
        pairs.append([(r["raw"],inspect(r)) for r in proposals])
    for (uid,text,gold),x,y in zip(q,*pairs,strict=True):
        yield part,uid,text,gold,x,y
""",
    )
    add(
        "treatment",
        """from hashlib import sha256
from random import Random
from collections import Counter
import masking as token_credit
import materials as g
from materials import model_path
import fit_core as v
from fit_core import hx
""",
        pick(
            "path_values",
            "READERS ARMS SEEDS RULE CONSIDER QUICK SOLO EXECUTE number trace render bare compute display key tokenizers eligible",
        ),
        changed(
            pick("path_values", "census"),
            (
                'assert cuts["legal"] == 6287 and 0 < cuts["eligible"] <= 986',
                'assert cuts["legal"] >= 2048 and 0 < cuts["eligible"]',
            ),
        ),
        pick("path_values", "encode_grid build"),
    )
    add(
        "paired_training",
        """from collections import Counter
from random import Random

import treatment as p
from fit_core import hx
""",
        pick("dual_prompts", "ARMS SEEDS"),
        changed(
            pick("dual_prompts", "paired"),
            (
                '    frozen, stats = cache.read(reader, "train")\n    assert census == stats["counts"]\n',
                "",
            ),
            (
                '    assert frozen == source and counts == stats["changes"]',
                '    assert len(source)==2048 and census["touched"]==sum(r[-1] is not None for r in source)',
            ),
        ),
        changed(pick("dual_prompts", "build"), ("treated == 935", "treated > 0")),
    )
    add(
        "scoring",
        """import re
from fractions import Fraction
""",
        pick("path_check", "NUM numeric parse"),
    )
    add(
        "one_step",
        """from fractions import Fraction
from itertools import product
from collections import Counter
from hashlib import sha256
from xml.etree import ElementTree
import math
import re
import json

import fit_core as v
from fit_core import hx
import treatment as p
import arithmetic_language as expr
import scoring as path_check
from materials import HOME, load_json, sha256_file
""",
        pick(
            "once", "SRC TASKS DIRECTIONS MODES WORDS raw render reject select normal"
        ),
        changed(
            pick("once", "materials"),
            (
                '    assert sha256_file(ROOT / "prereg/v4_one_operation.md") == LOCK\n',
                "",
            ),
            ('p.g.b.cases("train")', 'p.g.cases("train")'),
        ),
        pick("once", "prompt"),
        changed(
            pick("once", "encoded"),
            (
                '        parent={k: sha256_file(pack.paths(reader, k)[1]) for k in ("train", "test")},\n',
                "",
            ),
        ),
        pick("once_check", "OUTCOMES point"),
    )
    add("single_loss", pick("trace_optimizer", "total_loss"))
    return files
