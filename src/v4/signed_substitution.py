"""Measure the 7B to 32B adviser change by direct execution, before student comparisons."""

from collections import Counter
from tiebench import hx, load_json, save_json, sha256_file
from . import signed_data as v, signed_adviser as m


def measure(whole, votes):
    c = Counter()
    for _, uid, q, y, (s, x), (t, z) in whole:
        correct = [v.g.success(expr, y) for expr in (x, z)]
        p, f = v.d.display(uid)
        small, large = [votes[name][uid] ^ p ^ f for name in v.ADVISERS]
        a, b = correct[small], correct[large]
        c.update(
            dict(
                n=1,
                granite=int(correct[0]),
                mistral=int(correct[1]),
                both_legal=int(v.g.legal(x) and v.g.legal(z)),
                any_correct=int(any(correct)),
                disagreement=int(small != large),
                direct7=int(a),
                direct32=int(b),
                gains=int(b and not a),
                losses=int(a and not b),
            )
        )
    assert c["direct32"] - c["direct7"] == c["gains"] - c["losses"]
    return c


def compute():
    _, sample, bank = v.panels()
    decisions = {model: m.decisions(model, sample, bank) for model in v.ADVISERS}
    scores = {k: measure(rows, decisions) for k, rows in sample.items()}
    c = sum(scores.values(), Counter())
    assert all(x["n"] == 256 for x in scores.values()) and c["n"] == 1024
    diff = 100 * (c["direct32"] - c["direct7"]) / c["n"]
    return dict(
        program=sha256_file(__file__),
        bank=hx(bank),
        advisers={k: hx(load_json(v.OUT / (k + "-adviser.json"))) for k in v.ADVISERS},
        by_source=scores,
        counts=dict(c),
        direct_delta=diff,
        upgrade_floor_met=diff >= 2,
    )


if __name__ == "__main__":
    result = compute()
    dest = v.OUT / "adviser_change.json"
    print(result)
    if not dest.exists():
        save_json(dest, result)
    assert load_json(dest) == result
