"""Observed proposal support and a necessary-condition precision sensitivity, before fits."""

import argparse
import json
from collections import Counter
from statistics import NormalDist

import numpy as np
from . import recognition_summary as d
from .recognition_proposals import HOME, put


def approximate(n, overlap, discordance, seed_corr, between, rho):
    # Equal weight for each generator. Repeated questions induce covariance.
    var = (1 / n[0] + 1 / n[1] + 2 * rho * overlap / (n[0] * n[1])) / 4
    se = np.sqrt(discordance * (1 + 4 * seed_corr) * var / 5 + between**2 / 5)
    return dict(
        halfwidth=100 * NormalDist().inv_cdf(0.95) * se,
        probability=NormalDist().cdf(0.03 / se - NormalDist().inv_cdf(0.95)),
    )


def support(bank, panel):
    passed, info, form = d.grades(bank, panel)
    result = {}
    n, clean_counts, overlap = [], [], 0
    complete_overlap = 0
    questions_list = d.s.questions(panel)
    main = [x for x in questions_list if x["panel"] != "calibration"]
    groups = d.ALL if panel == "eval" else ["mixed"]
    for g in groups:
        counts = Counter()
        for x in main:
            u = x["id"]
            a, b = (
                [(u, g, 0), (u, g, 1)] if g != "mixed" else [(u, k, 0) for k in d.GEN]
            )
            count = int(passed[a]) + int(passed[b])
            counts[["neither", "conflict", "both"][count]] += 1
            if count == 1:
                good, bad = (a, b) if passed[a] else (b, a)
                clean = all(form[a][:2] + form[b][:2])
                counts["both_finished_parsed"] += int(clean)
                counts["failure_unparsed"] += int(not form[bad][0])
                counts["failure_capped"] += int(not form[bad][1])
                counts["passer_capped"] += int(not form[good][1])
        result[g] = dict(counts)
        n.append(counts["conflict"])
        clean_counts.append(counts["both_finished_parsed"])
    report = dict(
        bank=bank,
        panel=panel,
        proposals_including_calibration=info,
        stems=len(main),
        pairs=result,
    )
    if panel == "eval":
        for x in main:
            u = x["id"]
            if all(passed[u, g, 0] != passed[u, g, 1] for g in d.GEN):
                overlap += 1
                complete_overlap += int(
                    all(all(form[u, g, j][:2]) for g in d.GEN for j in (0, 1))
                )
        report.update(overlap=overlap, complete_overlap=complete_overlap)
        # No outcome-based correlations. These are sensitivities, not fitted probabilities.
        report["preservation_sensitivity"] = [
            dict(
                discordance=dis,
                seed_corr=sc,
                generator_corr=rho,
                sd=sd,
                **approximate(n, overlap, dis, sc, sd, rho),
            )
            for dis in [0.05, 0.1, 0.2, 0.3]
            for sc in [0, 0.5, 1]
            for sd in [0, 0.02, 0.04]
            for rho in [0, 0.5, 0.9]
            if min(n[:2]) > 0
        ]
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=int, choices=[1, 2])
    ap.add_argument("panel", choices=["train", "eval"])
    args = ap.parse_args()
    report = support(**vars(args))
    put(HOME / f"bank{args.bank}" / f"support-{args.panel}.json", report)
    print(
        json.dumps({k: v for k, v in report.items() if k != "preservation_sensitivity"})
    )
