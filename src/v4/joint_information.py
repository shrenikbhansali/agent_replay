"""How much of the six-way finding is implied by lower-order summaries?"""

from itertools import product
import numpy as np

from tiebench import sha256_file, save_json, hx
from tiebench.joint import POS, REV, LABELS, MODE, PAIRS, encode, informative, separate
from . import REPORT, ROOT
from .report_cross_development import assemble
from .writer_transitions import READERS

PLAN = ROOT / "prereg/v4_joint_information.md"
PRE = "871ccb75fdb92383d2b7977c041eb00686a4a0781d44cebb446d73b99b0a63c8"


def bits(writers, labels):
    x, y = labels
    arr = []
    for k, left in [("first", x), ("last", y)]:
        w = writers[k]
        arr.extend(
            [
                w.solo,
                np.where(left, w.assisted[:, 0], w.assisted[:, 1]),
                np.where(left, w.assisted[:, 1], w.assisted[:, 0]),
            ]
        )
    return np.stack(arr, axis=-1)


def add(pieces):
    return {k: np.sum([x[k] for x in pieces], axis=0).tolist() for k in MODE}


def summarize(cluster, labels, writers, sample):
    all_rows = bits(writers, labels)
    conflict = labels[0] != labels[1]
    parts = []
    group_bounds = []
    for seed, left in product(range(len(all_rows)), (0, 1)):
        mask = conflict & (labels[0] == left)
        if not mask.any():
            continue
        rows = all_rows[seed, mask]
        hist = encode(rows)
        assert hist[POS] == sample["positive"][seed, mask].sum()
        assert hist[REV] == sample["reverse"][seed, mask].sum()
        card = informative(hist)
        card.update(rep=seed + 1, passing=0 if left else 1)
        strata = cluster[mask]
        bins = [encode(rows[strata == g]) for g in np.unique(strata)]
        assert np.array_equal(np.sum(bins, axis=0), hist)
        det = [separate(b, "triples") for b in bins]
        projected = []
        for table in bins:
            m = table.reshape(8, 8)
            projected.append(
                [int(z) for z in (m.sum(), m[6].sum(), m[:, 6].sum(), m[5].sum(), m[:, 5].sum())]
            )
        card["by_group"] = dict(
            n=len(bins),
            bounds=add(det),
            digest=hx([b.tolist() for b in bins]),
            counts=sorted(projected),
        )
        group_bounds.extend(det)
        parts.append(card)
    observed = {k: int(sample[k].sum()) for k in ("positive", "reverse", "net", "both")}
    bounds = {k: add([s["bounds"][k] for s in parts]) for k in (*LABELS, *PAIRS)}
    bounds["grouped"] = add(group_bounds)
    assert sum(z["n"] for z in parts) == len(all_rows) * conflict.sum()
    for k in MODE:
        assert all(x[k][0] <= observed[k] <= x[k][1] for x in bounds.values())
    sign = next((k for k in LABELS[:-1] if bounds[k]["net"][0] > 0), None)
    return dict(
        n=int(len(all_rows) * len(cluster)),
        conflict=int(conflict.sum()),
        parts=parts,
        observed=observed,
        bounds=bounds,
        first_positive=sign,
    )


def run(task, reader):
    meta, p, panels = assemble(task, reader)
    out = {}
    for line, (_, writers, sample, labels, _, _) in panels.items():
        card = summarize(p.cluster, labels, writers, sample)
        print(
            task,
            reader,
            line,
            card["observed"]["positive"],
            "net",
            *[f'{k}={v["net"][0]},{v["net"][1]}' for k, v in card["bounds"].items()],
            flush=True,
        )
        out[line] = card
    return dict(
        input_digest=hx(meta),
        history=meta["seeds"],
        results=out,
        verified=sha256_file(REPORT / "cross_development" / f"{task}_{reader}.json"),
    )


if __name__ == "__main__":
    assert sha256_file(PLAN) == PRE
    result = {f"{t}_{r}": run(t, r) for t, r in product(("bird", "lcb", "tab"), READERS)}
    save_json(
        REPORT / "joint_information.json",
        dict(plan=PRE, followup=sha256_file(ROOT / "prereg/v4_joint_followup.md"), panels=result),
        overwrite=True,
    )
