"""Secondary development probe after the primary validity check failed.
Factor access to requirements, code execution and comparison on 96 new tables.
Diagnostics cannot replace the original registered check.
"""

import sys
import os
import numpy as np
from pathlib import Path
from tiebench import sha256_file
from . import award_control as c, award_tables as t, recognition_infer as inf
from .award_data import store
from .math_generate import load_model


def tests():
    for i in range(96):
        for r in t.variants(i, stream=259003)[:2]:
            ix = r["ix"]
            a = r["cs"][ix]
            u = next(j for j in r["required"] if j in (9, 10))
            expected = r["cs"][0][u]
            alt = a[u] if a[u] != expected else (expected % 9 + 1)
            good = r["kind"] == "live"
            assert good == (expected == a[u])
            code = t.code(a)
            mapping = "def f(i):\n    return " + repr(dict(enumerate(a))) + "[i]"
            specification = c.query(r)
            yield (
                "read",
                specification + f"\nWhat integer output is required at input {u}?",
                str(expected),
                str(alt),
                good,
            )
            for label, prog in [("list", code), ("keyed", mapping)]:
                yield (
                    label + "-value",
                    prog + f"\nWhat is f({u})?",
                    str(a[u]),
                    str(alt if good else expected),
                    good,
                )
                yield (
                    label + "-compare",
                    f"Only check input {u}. Is f({u}) equal to {expected}?\n" + prog,
                    "yes",
                    "no",
                    good,
                )
                yield (
                    label + "-all",
                    specification + "\n" + prog + "\nAre all required outputs correct?",
                    "yes",
                    "no",
                    good,
                )
            yield (
                "given-values",
                f"Required output: {expected}. Actual output: {a[u]}. Are these equal?",
                "yes",
                "no",
                good,
            )


def run(key):
    inf.setup()
    model, tok = load_model(key)
    texts = []
    truth = []
    for task, q, p, n, good in tests():
        for invert in (False, True):
            a, b = (n, p) if invert else (p, n)
            s = q + f"\n1. {a}\n2. {b}\nAnswer with just 1 or 2."
            texts.append(inf.render(tok, key, [dict(role="user", content=s)]))
        truth.append((task, good if p == "yes" else True))
    z = np.concatenate(
        [inf.score(model, tok, texts[i : i + 12]) for i in range(0, len(texts), 12)]
    )
    x = (z[:, 0] - z[:, 1]).reshape(-1, 2)
    advantage = (x[:, 0] - x[:, 1]) * 0.5
    out = {}
    for name in sorted(set(task for task, _ in truth)):
        a = np.array(
            [
                delta if y else -delta
                for (k, y), delta in zip(truth, advantage, strict=True)
                if k == name
            ]
        ).reshape(96, 2)
        out[name] = dict(
            correct=float((a > 0).mean()),
            ties=int((a == 0).sum()),
            both=float((a > 0).all(1).mean()),
        )
    store(
        t.HOME / f"diagnosis-{key}.json",
        dict(
            diagnostics=out,
            job=os.environ["SLURM_JOB_ID"],
            source=sha256_file(Path(__file__)),
            parents=c.source(),
        ),
    )
    print(key, out)


if __name__ == "__main__":
    run(sys.argv[1])
