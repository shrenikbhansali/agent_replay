"""Natural-rate DPO replication on Qwen and OLMo, by anonymous answer."""

import argparse
import numpy as np
from tiebench import save_json, sha256_file
from . import uf_checks as check
from . import uf_bank as b
from . import uf_design as d
from . import report_uf as report
from . import uf_external_data as e


def internal(t, records, groups, ids, ref, length, clip, arms, draws=report.DRAWS):
    n = len(records)
    whole = np.ones(n, bool)
    first = np.zeros(n, int)
    unique = np.array([row["unique"] for row in records])
    masks = {
        "all": whole,
        "exact": unique,
        "unclipped": ~clip[ids].any(1),
        "no_overlap": np.array([not row["train_overlap"] for row in records]),
    }
    early = np.array([row["slot"][0] < row["slot"][1] if row["unique"] else False for row in records])
    if t == "strict":
        masks.update(earlier=unique & early, later=unique & ~early)
    else:
        assert early[unique].all()
    observed = {a: report.response_values(y, ref, length, first, ids) for a, y in arms.items()}
    shift = {k: v - observed["reversed"][k] for k, v in observed["released"].items()}
    diffs = {k: (shift["reward"], mask) for k, mask in masks.items() if mask.any()}
    for k in ("norm", "raw", "probability", "logit", "numeric_tie"):
        diffs[k] = (shift[k], whole)
    side = 2 * early.astype(int) - 1
    diffs["order_change"] = (shift["reward"] * side, unique)
    if "tie_aware" in observed:
        mid = observed["tie_aware"]["reward"]
        diffs["order_released_soft"] = ((observed["released"]["reward"] - mid) * side, unique)
        diffs["order_soft_reversed"] = ((mid - observed["reversed"]["reward"]) * side, unique)
    stats = report.prompt_bootstrap(groups, diffs, draws=draws)
    avg = {
        tag: {
            a: {label: float(x[:, mask].mean()) for label, x in v.items()} for a, v in observed.items()
        }
        for tag, mask in masks.items()
        if mask.any()
    }
    return dict(arms=avg, differences=stats)


def run(reader, n, soft, certify):
    ctx = check.common(reader, certify)
    values = np.stack([check.paired(ctx, "natural", 0, s) for s in d.SEEDS[:n]])
    y = dict(released=values[:, 0], reversed=values[:, 1])
    if soft:
        y["tie_aware"] = np.stack([check.arm(ctx, "natural", None, 1, s) for s in d.SEEDS[:n]])
    records = d.origin.read()
    panels = {}
    for t in d.TASKS:
        sl = ctx["indices"][t]
        arms = {a: x[:, sl] for a, x in y.items()}
        ids, ref, length, clip = check.frame(ctx, t)
        if t in e.FRAMES:
            rec = report.analyze(
                t, e.load_frame(t, "pairs"), d.origin.exposure(), ref, length, clip, arms
            )
            main = "higher_all"
        else:
            groups = d.h.load_pairs(t)[2]
            rec = internal(t, records[t], groups, ids, ref, length, clip, arms)
            main = "order_change"
        panels[t] = rec
        print(t, rec["differences"][main], flush=True)
        if t == "strict":
            for m in ("all", "earlier", "later"):
                print(m, rec["differences"][m])
    decision = None
    if n == 3:
        decision = {t: panels[t]["decision"] for t in e.FRAMES}
    name = f"natural_{n}s" + ("_soft" if soft else "")
    output = dict(
        reader=reader,
        seeds=list(d.SEEDS[:n]),
        panels=panels,
        decision=decision,
        receipts=ctx["receipts"],
        analysis=sha256_file(__file__),
        design=b.FROZEN,
    )
    save_json(b.PUBLIC / reader / (name + ".json"), output, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.MODELS)
    p.add_argument("--n", choices=[1, 2, 3], type=int, default=3)
    p.add_argument("--check", action="store_true")
    p.add_argument("--soft", action="store_true")
    cfg = p.parse_args()
    run(cfg.reader, cfg.n, cfg.soft, cfg.check)
