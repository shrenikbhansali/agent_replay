"""Score unseen-generator-pair contrasts for a fixed training realization."""

import argparse
import numpy as np
from tiebench import save_json, sha256_file
from . import uf_network as nn
from . import uf_design as d
from . import uf_bank as bank
from . import uf_checks as check
from . import uf_contrast as contrast


def run(reader, rules, seed, soft, certify):
    rules = tuple(sorted(rules))
    assert rules and len(rules) == len(set(rules)) and all(k in contrast.FULL for k in rules)
    ctx = check.common(reader, certify)
    scores = np.stack([check.paired(ctx, "bridge", k, seed) for k in rules])
    neutral = check.arm(ctx, "bridge", None, 1, seed) if soft else None
    panels = {}
    for t in d.TASKS:
        meta = contrast.frame(ctx, t)
        data = contrast.value(meta, scores)
        mid = contrast.value(meta, neutral) if soft else None
        result = contrast.estimate(meta, data, rules, mid)
        panels[t] = result
        print(t, result["stats"]["all"], "equal pairs", result["equal_pair"], flush=True)
        if t == "alpaca":
            print("identification", result["identification"])
    full = rules == contrast.FULL
    out = dict(
        reader=reader,
        design=bank.FROZEN,
        receipts=ctx["receipts"],
        seed=seed,
        panels=panels,
        rules=list(rules),
        complete=full,
        roster=list(d.G),
        protocol=d.PLAN,
        scripts=[sha256_file(m.__file__) for m in (nn, check, contrast)] + [sha256_file(__file__)],
    )
    if full:
        out["both_positive"] = all(panels[t]["positive"] for t in d.banks.FRAMES)
        out["both_material"] = all(panels[t]["material"] for t in d.banks.FRAMES)
    which = "full" if full else "partial_" + "".join(map(str, rules))
    file = bank.PUBLIC / reader / (f"bridge_{which}_{seed}" + ("_soft" if soft else "") + ".json")
    save_json(file, out, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.MODELS)
    p.add_argument("--rules", default="1,2,3,4,5,6,7")
    p.add_argument("--seed", choices=d.SEEDS, type=int, default=d.SEEDS[0])
    p.add_argument("--soft", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.reader, tuple(map(int, a.rules.split(","))), a.seed, a.soft, a.check)
