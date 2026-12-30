"""R0. Raw retained-list audit and stem export for the independent registry."""

import re
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tiebench import hx, sha256_file
from .public_shards import MANIFEST, check
from .recognition_inputs import PRIVATE
from .math_data import numeric

OUT = PRIVATE / "r0"
REF = re.compile(
    r"(?i)\b(?:solution|candidate|option|response|index|judg[e]?ment)\s*[:#]?\s*\[?(\d+)\b"
)
RISK = re.compile(
    r"(?i)\b(?:former|latter|(?:first|second|third|last|earlier|next|previous|preceding|following|other|remaining)\s+(?:solution|candidate|answer|option|approach)|(?:solutions|candidates|options|indices)\s*[:#]?\s*\[?\d)"
)
JUDGMENT = re.compile(r"(?i)\bjudg[e]?ment:\s*\[?(\d+)\]?")


def rewrite(text, mapping):
    def edit(m):
        n = int(m[1])
        if n >= len(mapping):
            raise ValueError("index outside list")
        return m[0][: m.start(1) - m.start()] + str(mapping[n])

    return REF.sub(edit, text)


def process(shard):
    import pyarrow.parquet as pq
    from exp1302b_genselect_audit import (
        parse_genselect_row,
        answers_match,
        extract_last_boxed,
    )
    from exp1318_e16_genselect_perm import _extract_problem_stem

    counts = Counter()
    stems = {}
    hist = Counter()
    path = check(shard)
    columns = ["problem", "generated_solution", "expected_answer", "problem_type"]
    for batch in pq.ParquetFile(path).iter_batches(
        256, columns=columns, use_threads=False
    ):
        for row in batch.to_pylist():
            counts["total"] += 1
            question = row["problem"] or ""
            stem = _extract_problem_stem(question)
            if stem not in stems:
                stems[stem] = hx(" ".join(stem.split()))
            answer = row["generated_solution"] or ""
            parsed = parse_genselect_row(question, answer)
            if not parsed["jud_ok"]:
                continue
            counts["choice_parsed"] += 1
            k, pick = parsed["k_parsed"], parsed["jud_idx"]
            if not 2 <= k <= 16:
                counts["length_outside_recipe"] += 1
                continue
            has_ref = parsed["has_idx_ref_in_rationale"]
            risk = bool(RISK.search(answer))
            counts["explicit_solution_number"] += has_ref
            counts["possible_implicit_or_group"] += risk
            well_formed = len(JUDGMENT.findall(answer)) == 1
            shifted = [(i + 1) % k for i in range(k)]
            try:
                moved = rewrite(answer, shifted)
                back = rewrite(moved, [(i - 1) % k for i in range(k)])
                invertible = (
                    well_formed
                    and back == answer
                    and JUDGMENT.findall(moved) == [str(shifted[pick])]
                )
            except ValueError:
                invertible = False
            counts["literal_round_trip"] += invertible
            gold = row["expected_answer"]
            if (
                row["problem_type"] != "has_answer_extracted"
                or not gold
                or gold == "n/a"
            ):
                continue
            candidates = parsed["candidates"]
            boxes = [extract_last_boxed(x) for x in candidates]
            passing = [i for i, b in enumerate(boxes) if answers_match(b, gold)]
            if pick not in passing:
                continue
            counts["recovered_pass"] += 1
            if len(passing) != 1:
                continue
            counts["recovered_single"] += 1
            counts["single_missing_box"] += any(not b for b in boxes)
            counts["single_literal_round_trip"] += invertible
            counts["single_ref"] += has_ref
            counts["single_risk"] += risk
            counts["single_duplicate_body"] += len(set(candidates)) != k
            strict = numeric(gold)
            values = [numeric(b) for b in boxes]
            exact = (
                strict is not None
                and None not in values
                and values.count(strict) == 1
                and values[pick] == strict
            )
            side = int(stems[stem][:16], 16) % 2
            hist["extracted", k, side, pick] += 1
            if exact:
                hist["all_exact_rational", k, side, pick] += 1
                if invertible and not risk and len(set(candidates)) == k:
                    hist["exact_literal_screen", k, side, pick] += 1
    (OUT / f"{shard}.json").write_text(json.dumps(list(stems), ensure_ascii=False))
    return counts, hist


def summarize(hist, group):
    rows = {}
    for k in range(2, 17):
        n = np.array([[hist[group, k, s, j] for j in range(k)] for s in (0, 1)])
        h = n.sum(0)
        if not h.sum():
            continue
        a = h / h.sum()
        # Choose the overrepresented slots on one stem split, measure excess on the other.
        # Conditional descriptions of this retained sample, not trainer exposure estimates.
        val = []
        if n.sum(1).min():
            split = n / n.sum(1)[:, None]
            for i in (0, 1):
                val.append(float((split[1 - i] - 1 / k)[split[i] > 1 / k].sum()))
        rows[k] = dict(
            n=int(h.sum()),
            slots=h.tolist(),
            tv=float(abs(a - 1 / k).sum() / 2),
            other_half_excess=val,
            first_minus_uniform=float(a[0] - 1 / k),
        )
    total = sum(x["n"] for x in rows.values())
    both = [x for x in rows.values() if x["other_half_excess"]]
    weight = sum(x["n"] for x in both)
    return dict(
        total=total,
        by_length=rows,
        supported=weight,
        other_half_excess=sum(x["n"] * sum(x["other_half_excess"]) / 2 for x in both)
        / weight
        if weight
        else None,
    )


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    counts, hist = Counter(), Counter()
    with ProcessPoolExecutor(7) as pool:
        for i, (c, h) in enumerate(pool.map(process, range(14))):
            counts.update(c)
            hist.update(h)
            print(i, c["total"], c["recovered_single"], flush=True)
    report = dict(
        source=sha256_file(MANIFEST),
        script=sha256_file(Path(__file__)),
        counts=counts,
        profiles={
            g: summarize(hist, g)
            for g in ("extracted", "all_exact_rational", "exact_literal_screen")
        },
    )
    (OUT / "aggregate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
