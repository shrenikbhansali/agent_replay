"""A new solver generates one candidate only on requests the audit needs."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "v4"))
from incremental import allocation, query  # noqa: E402


def example(seed=20261227):
    n = 1000
    old_a = np.zeros(n, dtype=int)
    old_b = old_a.copy()
    # Some disagreements on old requests, but the same old total.
    old_a[:100] = 1
    old_b[100:200] = 1
    partner = np.arange(n) % 3 == 0
    plan = allocation(old_a, old_b, aligned=True)
    cost = dict(replacements=0, grades=0, reads=0)

    def observe(group, row):
        assert group == 0
        cost["replacements"] += 1
        # In a real run, call the new solver and grade its fixed output here.
        z = row % 4 != 0
        cost["grades"] += 1
        if z == partner[row]:
            # A pure selector gets this grade on both presentations.
            return 0
        # Only now invoke the reader in both applications, on that same output.
        cost["reads"] += 2
        use_a = row % 11 != 0
        use_b = row % 7 == 0
        return int(z if use_a else partner[row]) - int(z if use_b else partner[row])

    # Use a recorded seed here only to make this artificial example reproducible.
    result = query(plan, observe, rng=np.random.default_rng(seed))
    return dict(
        result=result,
        incremental=cost,
        exhaustive=dict(replacements=n, grades=n, reads=2 * n),
    )


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
