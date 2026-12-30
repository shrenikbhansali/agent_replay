"""Exploratory R0 sensitivity. Never substitute these rates for the trainer trace."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re

import numpy as np
from tiebench import hx, sha256_file
from . import recognition_trace as t
from .math_data import numeric


def process(shard):
    import pyarrow.parquet as pq
    from exp1302b_genselect_audit import (
        parse_genselect_row,
        answers_match,
        extract_last_boxed,
    )
    from exp1318_e16_genselect_perm import _extract_problem_stem

    out = []
    for batch in pq.ParquetFile(t.check(shard)).iter_batches(
        256,
        columns=["problem", "generated_solution", "expected_answer", "problem_type"],
        use_threads=False,
    ):
        for row in batch.to_pylist():
            gold = row["expected_answer"]
            if row["problem_type"] != "has_answer_extracted" or numeric(gold) is None:
                continue
            answer = row["generated_solution"]
            parsed = parse_genselect_row(row["problem"], answer)
            k, pick = parsed["k_parsed"], parsed["jud_idx"]
            if not parsed["jud_ok"] or not 2 <= k <= 16:
                continue
            boxes = [extract_last_boxed(c) for c in parsed["candidates"]]
            values = [numeric(v) for v in boxes]
            if None in values or [
                j for j, v in enumerate(values) if v == numeric(gold)
            ] != [pick]:
                continue
            if [j for j, v in enumerate(boxes) if answers_match(v, gold)] != [pick]:
                continue
            stem = hx(" ".join(_extract_problem_stem(row["problem"]).split()))
            try:
                moved = t.rewrite(answer, [(i + 1) % k for i in range(k)])
                valid = (
                    len(t.JUDGMENT.findall(answer)) == 1
                    and t.rewrite(moved, [(i - 1) % k for i in range(k)]) == answer
                    and t.JUDGMENT.findall(moved) == [str((pick + 1) % k)]
                )
            except ValueError:
                valid = False
            risk = t.RISK.findall(answer)
            grouped = bool(
                re.search(
                    r"(?i)\b(?:solutions|candidates|options|indices)\s*[:#]?\s*\[?\d",
                    answer,
                )
            )
            out.append((stem, k, pick, valid, not risk, not grouped))
    return out


def analyze(rows):
    # Cluster sandwich for a difference of nested proportions, centered at each mean.
    grouped = defaultdict(lambda: np.zeros((4, 2), dtype=float))
    for stem, k, j, valid, clear, ungrouped in rows:
        for a, ok in enumerate((True, valid, valid and clear, valid and ungrouped)):
            if ok:
                grouped[stem][a, int(j != 0)] += 1
    total = np.stack(list(grouped.values()))
    y = total[:, :, 0]
    n = total.sum(2)
    num = y.sum(0)
    den = n.sum(0)
    p = num / den
    influence = (y - n * p) / den

    def interval(i):
        d = p[i] - p[0]
        w = (
            1.96
            * np.linalg.norm(influence[:, i] - influence[:, 0])
            * np.sqrt(len(y) / (len(y) - 1))
        )
        return [float(v * 100) for v in (d, d - w, d + w)]

    return dict(
        stems=len(y),
        first=num.astype(int).tolist(),
        n=den.astype(int).tolist(),
        fraction=p.tolist(),
        retained_first=num[2] / num[0],
        retained_other=(den[2] - num[2]) / (den[0] - num[0]),
        literal_change=interval(1),
        combined_change=interval(2),
        group_change=interval(3),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = [x for data in pool.map(process, range(14)) for x in data]
    earlier = json.loads((t.OUT / "aggregate.json").read_text())["profiles"]
    assert len(rows) == earlier["all_exact_rational"]["total"]
    assert sum(r[3] and r[4] for r in rows) == earlier["exact_literal_screen"]["total"]
    report = dict(
        method="post hoc, unadjusted problem-cluster normal intervals, percentage points",
        code=sha256_file(Path(__file__)),
        parser=sha256_file(t.__file__),
        filters=[
            "exact",
            "literal",
            "literal and risk screen",
            "literal and group screen",
        ],
        sizes=dict(Counter(r[1] for r in rows)),
        groups={},
    )
    for k in [2, 3, 4, 5, "6-16"]:
        subset = [r for r in rows if (r[1] >= 6 if k == "6-16" else r[1] == k)]
        report["groups"][str(k)] = analyze(subset)
        print(k, report["groups"][str(k)], flush=True)
    (t.OUT / "screen.json").write_text(json.dumps(report, indent=2) + "\n")
