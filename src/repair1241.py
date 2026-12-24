"""Fit exactly weighted triples and evaluate on both in-domain full benchmarks."""
from pathlib import Path
import os
import sys

import triads1241 as h
import withdraw1240 as b
from triads1241 import OUT, e, l, a, hx, sha, sql, MODELS


def parse(args):
    model, k, family, policy = args
    assert model in MODELS and k in ("1", "2", "3")
    assert family in h.FAMILIES and policy in h.WEIGHTS
    return model, 119300+int(k), family, policy


def engine(family, model):
    w = b.isolated(family, "repair_policy")
    def unpack(args):
        m, seed, kind, policy = parse(args)
        assert model == m and kind == family
        return m, seed, policy
    def pins():
        h.checked()
        files = (Path(__file__), Path(b.__file__), h.CHECK, h.INDEX)
        return {**h.sources(), **{e.localpath(k): sha(k) for k in files}}
    w.training = lambda tk, resources, seed, policy: h.training(tk, model, family, seed, policy)
    w.OUT, w.pins, w.parse = OUT, pins, unpack
    return w


def test(model):
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    for family in h.FAMILIES:
        w = engine(family, model)
        history, proof = set(), None
        for policy in h.WEIGHTS:
            xs, stats = w.training(tk, None, 119301, policy)
            if proof is None:
                proof = stats["fixed"]
            assert stats["fixed"] == proof and stats["history"] not in history
            history.add(stats["history"])
            assert stats["nonzero"] == len(xs)*sum(x > 0 for x in h.WEIGHTS[policy])*6
            print(family, policy, len(xs), stats["nonzero"], proof["tokenized"], flush=True)
            del xs
        assert len(history) == 3
        print("checked training", family, model, hx(w.pins()), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine(sys.argv[4], sys.argv[2]).run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine(sys.argv[5], sys.argv[3]).run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
