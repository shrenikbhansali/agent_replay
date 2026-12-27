"""Check our formulas against the three reviewed functions from the pinned evaluator.

Use the local file only. The approved version identifies the exact reviewed source
at github.com/allenai/reward-bench, commit 891b11dd9a77412df8fca276c2f0e9ce3ac355e4.
No imports or other project code from the reference implementation are run.
"""

import argparse
import ast
from collections import defaultdict
import hashlib
from pathlib import Path
from typing import List, Tuple
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import rb2_metrics as m, REPORT

DIGEST = "40d10b744bed2d6bd21ff08a814a6bc623b801dfea9d2ffddac72f3963f51713"


def official(path):
    import pandas as pd

    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the reviewed version of rewardbench/utils.py.")
    targets = ["reroll_and_score_dataset", "_compute_prompt_stats", "process_single_model"]
    funcs = [f for f in ast.parse(raw).body if isinstance(f, ast.FunctionDef) and f.name in targets]
    if [v.name for v in funcs] != targets:
        raise ValueError("Reference source mismatch")

    class Dataset(list):
        column_names = []

        @classmethod
        def from_pandas(cls, df):
            return cls(df.to_dict(orient="records"))

        def to_pandas(self):
            return pd.DataFrame(self)

        def add_column(self, name, items):
            return Dataset([dict(r, **{name: z}) for r, z in zip(self, items, strict=True)])

    env = dict(defaultdict=defaultdict, Dataset=Dataset, pd=pd, np=np, List=List, Tuple=Tuple)
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), env)
    return Dataset, env[targets[0]], env[targets[2]]


def check(path):
    cls, ordinary, ties = official(path)
    rng = np.random.default_rng(146531)
    data = np.concatenate(
        (rng.normal(size=(128, 4)), rng.integers(-2, 3, size=(128, 4)), np.zeros((1, 4)))
    )
    actual = [
        x["results"]
        for x in ordinary(cls([{"scores": v} for v in data.flat]), [4] * len(data), ["scores"])
    ]
    np.testing.assert_allclose(m.first(data[None])[0], actual, atol=0, rtol=0)
    n = 51
    cells = range(2 * n)
    x = dict(
        ref=np.arange(2 * n) % 2,
        section=np.full(2 * n, 5),
        unit=np.arange(2 * n) // 2,
        right=np.where(np.arange(2 * n) % 2 == 1, 1, rng.integers(2, 8, size=2 * n)),
        index=np.arange(20 * 2 * n).reshape(2 * n, 20),
    )
    vals = rng.integers(-5, 6, size=(40, 2 * n * 20)).astype(float)
    vals[0] = 0
    vals[1::2] += rng.normal(size=vals[1::2].shape)
    vals[2::3] += np.where(np.arange(20)[None, :] < x["right"][:, None], 8, 0).reshape(1, -1)
    expected = []
    for z in vals:
        frame = cls(
            [
                dict(
                    id=("ref" if x["ref"][i] else "tied") + ":" + str(x["unit"][i]),
                    scores=z[x["index"][i]].tolist(),
                    num_correct=int(x["right"][i]),
                )
                for i in cells
            ]
        )
        expected.append(ties(frame)[1])
    got, _ = m.ties(vals, x, np.ones(2 * n, bool))
    error = float(np.max(np.abs(got / 100 - np.array(expected))))
    assert error < 1e-13
    r = dict(
        evaluator=DIGEST,
        analysis=sha256_file(m.__file__),
        audit=sha256_file(__file__),
        exact=len(actual),
        sets=len(vals),
        pairs_per_set=n,
        largest_abs_error=error,
    )
    out = REPORT / "rb2" / "parity.json"
    if out.exists():
        assert load_json(out) == r
    else:
        save_json(out, r)
    print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file")
    check(p.parse_args().file)
