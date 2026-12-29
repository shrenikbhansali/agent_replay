"""Produce the offline two-generation protocol from the exact treatment functions."""

from hashlib import sha256
from pathlib import Path
from sources import changed, pick, modules as primary

HERE = Path(__file__).resolve().parent


def design():
    frozen = pick("checked_data", "enrollment")
    begin = frozen.index("    used = set()")
    end = frozen.index('    questions = src.b.cases("train")')
    preamble = frozen[begin:end]
    test = pick("checked_data", "tests")
    a = test.index("    previous,")
    b = test.index("    views = []")
    initial = test[a:b]
    code = [
        """from itertools import combinations
from collections import Counter
from fractions import Fraction
from types import SimpleNamespace
import re

import treatment as p
import one_step as once
import materials as b
import scoring as path_check
from fit_core import hx

""",
        pick("checked_sources", "NEW SOLVERS MODELS SEEDS ARMS"),
        pick("checked_data", "DOMAINS PRIMARY COUNTS HIDDEN"),
        pick("inherit_inputs", "clean"),
        """CLEAN=clean


def file_for(reader,part):
    assert reader in SOLVERS and part in ('train','test')
    return b.PROPOSALS/(reader+('' if part=='train' else '_test')+'.json')


def read(reader,part='train'):
    entries=b.load_json(file_for(reader,part))
    assert [r['id'] for r in entries]==[i for i,q in b.materials(part)]
    assert all(0<r['n_out']<=96 and (r['ended'] or r['n_out']==96) for r in entries)
    return {r['id']:(r['raw'],b.inspect(r)) for r in entries}

def roster(reader,part):
    x,y=read(reader,part),read('qwen3',part)
    for task in b.PARTS[part]:
        for i,q,g in b.cases(task):
            yield task,i,q,g,x[i],y[i]

def tokenizer(reader):
    return p.tokenizers([reader])[reader]

src=SimpleNamespace(b=b, g=SimpleNamespace(legal=b.legal, success=b.success,roster=roster),
    MODELS=MODELS,SOLVERS=SOLVERS,ARMS=ARMS,tokenizer=tokenizer,read=read)
d=SimpleNamespace(path_check=path_check,p=p)
""",
        pick("path_values", "conflict").replace("g.", "b."),
        pick("checked_data", "valid"),
        changed(
            frozen,
            (
                preamble,
                "    grid, _ = p.census(toks)\n    used = {row[0] for row in grid}\n    assert len(used) == 2048\n",
            ),
        ),
        pick("checked_data", "teaching"),
        changed(
            test,
            (initial, ""),
            ("            assert prompts == original.pop(key)\n", ""),
            ("hidden = p.conflict", "hidden = conflict"),
            ("    assert not original\n", ""),
            ('    assert hx(cases) == load_json(once.BANK)["examples"]\n', ""),
            ('    assert desc == load_json(once.BANK)["census"]\n', ""),
            (
                "        assert len(gold[t]) == n and sum(row[4] for row in gold[t]) == h",
                "        assert len(gold[t]) == n",
            ),
        ),
        pick("checked_bank", "other exact selection encode schedule"),
        changed(
            pick("checked_grade", "NAMES single"),
            ("d.path_check.parse(item)", "path_check.parse(item)"),
        ),
        pick("path_check", "canonical"),
    ]
    body = "\n\n\n".join(s.strip() for s in code) + "\n"
    compile(body, "relay_design.py", "exec")
    return body.encode()


def extra():
    z = {"relay_design.py": design(), "relay.py": (HERE / "relay.py").read_bytes()}
    for k, u in z.items():
        compile(u, k, "exec")
    return z


def bundle():
    files = {**primary(), **extra()}
    files["replicate.py"] = (HERE / "replicate.py").read_bytes()
    signature = sha256(b"".join(files[k] for k in sorted(files))).hexdigest()
    return files, signature
