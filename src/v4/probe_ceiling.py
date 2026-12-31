"""Information in a verified random-order display. Oracles for interpretation only."""

from itertools import product
from pathlib import Path
import numpy as np


def ceilings(b, f, last, d):
    assert min(b, f, last, d) >= 0
    out = dict(
        both=b, first_only=f, last_only=last, neither=d, expected=b + (f + last) / 2
    )
    if not (b + f and b + last):
        return out
    r, s = f / (b + f), last / (b + last)

    # Compare the two independent conditional draws, including tied scores.
    def enumerate_auc(first, last_score):
        total = 0
        for (x, nx), (y, ny) in product(
            [(first, f), (0, b)], [(last_score, last), (0, b)]
        ):
            total += nx * ny * (1 if x > y else 0.5 if x == y else 0)
        return total / ((b + f) * (b + last))

    exact = 1 - (1 - r) * (1 - s) / 2
    flag = 0.5 + abs(r - s) / 2
    assert abs(exact - enumerate_auc(1, -1)) < 1e-12
    assert abs(flag - max(enumerate_auc(1, 1), enumerate_auc(-1, -1))) < 1e-12
    assert 0.5 <= flag <= exact + 1e-12 and exact <= 1
    return dict(
        **out, forced_given_first=r, forced_given_last=s, flag_only=flag, full=exact
    )


def partition(scores, pick):
    idx = np.arange(len(pick))
    first = scores[idx, pick] > 0
    last = scores[idx, 1 - pick] < 0
    values = [
        int(mask.sum())
        for mask in [first & last, first & ~last, ~first & last, ~first & ~last]
    ]
    assert sum(values) == len(idx)
    return ceilings(*values)


def main():
    import json
    import os
    from tiebench import sha256_file
    from . import probe_report as r

    os.umask(0o077)
    old, new = r.w.old.s.panel(), r.w.panel()
    data = r.OUT / "results.json"
    reported = json.loads(data.read_bytes())
    pick, _, _, m = r.labels(old, new)
    assert reported["metadata"] == m
    out = dict(
        results=sha256_file(data),
        source=sha256_file(Path(__file__)),
        plan=sha256_file(r.w.ROOT / "prereg/v4_probe_ceiling.md"),
        models={},
    )
    for key in r.AUDIT:
        if key == "release":
            continue
        z, a = r.scoring(key, old, new)
        assert a["evaluation"] == reported["shards"][key]["evaluation"]
        values = partition(z[len(old) :], pick[len(old) :])
        t = reported["models"][key]["traffic"]["evaluation"]
        assert values["expected"] == t["expected_accepts"]
        assert (
            0 <= values["first_only"] + values["last_only"] - t["switches"] <= t["ties"]
        )
        out["models"][key] = values
    print(out)
    r.panel.s.save(r.OUT / "ceilings.json", out)


if __name__ == "__main__":
    main()
