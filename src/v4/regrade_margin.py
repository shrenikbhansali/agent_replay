"""Run the post-replay sensitivity analysis without changing any grades."""

import argparse
from fractions import Fraction as Q

import numpy as np
from tiebench import sha256_file, load_json
from . import REPORT, ROOT
from .regrade_report import options, B
from .order_bench import record
import margin_transfer


def run(mode, check):
    plan = ROOT / "prereg/v4_margin_transfer.md"
    assert (
        sha256_file(plan)
        == "8244b1db4333756e07afc714abba579b15681ee1a67d6965526222ab925601dc"
    )
    top = REPORT / "matching"
    base = top / "regrade"
    inputs = base / "transfer" / ("gpqa_" + mode + ".json")
    old, new, groups, a, meta = options("gpqa", mode)
    rec = load_json(inputs)
    assert meta["changes"] == rec["changes"]
    assert a == 1
    doc = dict(
        mode=mode,
        plan=sha256_file(plan),
        source=sha256_file(inputs),
        routine=sha256_file(__file__),
        methods={
            k: sha256_file(ROOT / "demo/matching" / (k + ".py"))
            for k in ["margin_transfer", "question_law", "score_columns"]
        },
    )
    support = sum(int(max(v[:, B] - w[:, B])) for v, w in zip(old, new, strict=True))
    for label, values, run_name in [
        ("rows", list(range(len(old))), "r"),
        ("questions", groups, "q"),
    ]:
        prior = top / "coin" / ("tight_" + run_name + ".json")
        table = load_json(prior)["original_gpqa"]
        pairs = margin_transfer.joint(old, new, values, B, a)
        results = {}
        for k in (1, 13, 26, 52):
            proof = table[f"{B}_{k}"]
            assert proof["status"] in ("priority", "proportional")
            assert proof["rivals"][proof["binding"]] == a
            reference = Q(proof["bound"])
            out = margin_transfer.guard(pairs, k, [1, 26], reference)
            assert out["worst_loss"] == support
            if label == "rows":
                for i, (x, y) in enumerate(zip(old, new, strict=True)):
                    assert sum(pairs[i].values()) == len(x)
                    assert np.max(x[:, B] - y[:, B]) == max(t for _, t in pairs[i])
            results[str(k)] = out
            print(
                mode,
                label,
                k,
                support,
                [
                    (
                        s["majority"],
                        *(round(float(Q(s[j])), 5) for j in ("lower", "upper")),
                    )
                    for s in out["tests"].values()
                ],
                flush=True,
            )
        doc[label] = dict(prior=sha256_file(prior), results=results)
    record(base / "margin" / ("gpqa_" + mode + ".json"), doc, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["replay", "context", "precision"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.mode, args.check)
