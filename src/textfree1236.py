"""Greedy answers with the same unlabeled suggestions as 1235 and scoring as 1229."""
import importlib.util
import os
from pathlib import Path
import sys

import free1229 as f
import text1235 as z
from free1229 import d, e, sha, ROOT

OUT = ROOT/"results/program/1236"


def reader():
    spec = importlib.util.spec_from_file_location("free_suggestions", Path(f.__file__))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.p = z
    module.OUT = OUT
    return module


def engine():
    w = reader().engine()
    old = w.pins
    def pins(family, role):
        return {**old(family, role), e.localpath(Path(__file__)): sha(Path(__file__))}
    w.pins = pins
    w.parse = z.engine().parse
    assert w.OUT == OUT and w.FIELDS == f.FIELDS
    return w


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        reader().test(sys.argv[2])
        z.test(sys.argv[2])
        print("Verified both interfaces.", f.hx(engine().pins("sql", "last")))
    elif sys.argv[1] == "run":
        engine().run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine().run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
