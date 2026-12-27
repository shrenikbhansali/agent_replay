"""Rebuild h4.json from verified private caches. The end user only needs audit.py."""

import argparse
import json

import numpy as np

import audit
from tiebench import load_json, sha256_file, assert_privacy_clean
from v4 import counterfactual_score as cf, uf_training as tr


def input_ties():
    for r in tr.read().values():
        if r["unique"] and r["distinct"] and not r["discrepancy"]:
            a, b = r["models"]
            f = r["slot"][0] < r["slot"][1]
            yield dict(
                first=a if f else b,
                second=b if f else a,
                grade_first=0,
                grade_second=0,
                chosen="first" if f else "second",
            )


def evaluation_rows():
    raw = [r for r in cf.d.origin.read()["strict"] if r["unique"]]
    bank, _ = cf.archive(3)
    aligned, scores, _ = bank["strict"]
    for z in scores.values():
        # The archived sums are multiples of 10^-5 nats. Rebuild integer margins.
        z *= cf.h.SCALE / cf.h.BETA
        np.testing.assert_allclose(z, np.rint(z), atol=1e-6, rtol=0)
    for i, (r, row) in enumerate(zip(raw, aligned, strict=True)):
        assert row["models"] == r["models"] and row["vote"] == 0
        f = r["slot"][0] < r["slot"][1]
        a, b = row["models"]
        for j in range(3):
            yield dict(
                first=a if f else b,
                second=b if f else a,
                grade_first=int(f),
                grade_second=int(not f),
                fit=j,
                original=round(scores["released"][j, i]) * (1 if f else -1),
                reversed=round(scores["reversed"][j, i]) * (1 if f else -1),
            )


def build():
    train = audit.training(input_ties())
    cert = load_json(tr.CARD)
    assert train["earlier"] == cert["unique_earlier"] == cert["unique_exact_distinct"] == 7185
    for k, x in train["sources"].items():
        assert x["wins"] == cert["chosen"].get(k, 0) and x["losses"] == cert["rejected"].get(k, 0)
    test = audit.compress(evaluation_rows())
    r = audit.evaluate(test)
    ref = cf.DIR / "offset_archive_3.json"
    target = load_json(ref)["panels"]["strict"]["reconcile"]["unrestricted"]
    assert r["offsets"] == {k: target[k] for k in r["offsets"]}
    assert r["earlier"]["n"] == 3 * 881 and r["later"]["n"] == 3 * 806
    assert [round(r[k]["change"], 2) for k in ("earlier", "later", "pooled")] == [
        4.12,
        -4.76,
        -0.12,
    ]
    result = dict(
        train=train,
        test=test,
        train_card=sha256_file(tr.CARD),
        fit_card=cf.h.E15,
        alignment=sha256_file(cf.d.origin.CARD),
        offset_card=sha256_file(ref),
    )
    content = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    assert_privacy_clean(json.loads(content))
    return content


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    encoded = build()
    if args.write:
        audit.DEFAULT.write_text(encoded)
    assert audit.DEFAULT.read_text() == encoded
    print("Verified", sha256_file(audit.DEFAULT))
