"""Offline D0 aggregate diagnostics. Only the development grader reads answer keys."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import numpy as np

from tiebench import sha256_file
from . import recognition_score as s
from . import recognition_proposals as p
from .recognition_schedule import Accepted, Bank, controlled
from .recognition_inputs import PRIVATE
from .math_data import numeric, boxed

SEED = 253001
DRAWS = 10000
GEN = list(p.BATCH)
ALL = GEN + ["mixed"]


def grades(bank, panel):
    manifest = json.loads((p.WORK / "manifest.json").read_bytes())
    key = PRIVATE / "math-keys.json"
    assert sha256_file(key) == manifest["labels"]
    gold = json.loads(key.read_bytes())
    data = {}
    form = {}
    info = {}
    for model in GEN:
        prop = s.verified(bank, panel, model)
        for (u, j), d in prop.items():
            box = numeric(boxed(d["text"]))
            data[u, model, j] = box is not None and box == gold[u]
            form[u, model, j] = (box is not None, d["stop"] is not None, d["n"])
        info[model] = dict(
            n=len(prop),
            correct=sum(data[u, model, j] for u, j in prop),
            capped=sum(d["stop"] is None for d in prop.values()),
            unparsed=sum(numeric(boxed(d["text"])) is None for d in prop.values()),
            single_box_correct=sum(
                data[u, model, j] and d["text"].count("\\boxed{") == 1
                for (u, j), d in prop.items()
            ),
        )
    return data, info, form


def compare(d):
    return float((d > 0) + 0.5 * (d == 0))


def ci(x):
    return [float(a) for a in np.quantile(x, [0.05, 0.95])]


def recognition(bank, key):
    scores = s.read(bank, key)
    passed, info, form = grades(bank, "eval")
    qs = [r for r in s.questions("eval") if r["panel"] == "evaluation"]
    assert len(qs) == 480
    # k maps a score to an affirmative correctness judgment. Secondary asks about error.
    margins = {k: np.array([v[0], -v[1], v[2], -v[3]]) for k, v in scores.items()}
    Y = np.full((len(qs), 3, 6), np.nan)
    controls = np.full((len(qs), 3, 4), np.nan)
    for i, r in enumerate(qs):
        u = r["id"]
        for j, gen in enumerate(ALL):
            a, b = (
                [(u, gen, 0), (u, gen, 1)]
                if gen != "mixed"
                else [(u, g, 0) for g in GEN]
            )
            if passed[a] == passed[b]:
                continue
            good, bad = (a, b) if passed[a] else (b, a)
            d = margins[good] - margins[bad]
            x, y = form[good], form[bad]
            controls[i, j] = [
                compare(int(x[0]) - int(y[0])),
                compare(int(x[1]) - int(y[1])),
                compare(y[2] - x[2]),
                float(all(x[:2] + y[:2])),
            ]
            Y[i, j, :] = [
                compare(q) for q in [d[:2].mean(), d[0], d[1], d[2:].mean(), d[2], d[3]]
            ]
    valid = np.isfinite(Y[:, :, 0])
    n = valid.sum(0)
    if (n < 1).any():
        raise ValueError("no conflicts")
    estimates = np.nanmean(Y, axis=0)
    # Resample problems, retaining both generators and both prompt mappings.
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(DRAWS // 250):
        ids = rng.integers(0, len(qs), size=(250, len(qs)))
        boot.append(np.nanmean(Y[ids, :, 0], axis=1))
    boot = np.concatenate(boot)
    clean = controls[:, :, 3] == 1
    form = {}
    for j, k in enumerate(ALL):
        subset = Y[clean[:, j], j, :]
        form[k] = dict(
            n=len(subset),
            ranking=float(subset[:, 0].mean()) if len(subset) else None,
            secondary=float(subset[:, 3].mean()) if len(subset) else None,
            parsable_rule=np.nanmean(controls[:, j, 0]),
            terminated_rule=np.nanmean(controls[:, j, 1]),
            shorter_rule=np.nanmean(controls[:, j, 2]),
        )
    mean = estimates[:2].mean(axis=0)
    bound = ci(boot[:, :2].mean(axis=1))
    return dict(
        bank=bank,
        student=key,
        proposal_summary_including_calibration=info,
        support={k: int(n[j]) for j, k in enumerate(ALL)},
        both_generators=int((valid[:, 0] & valid[:, 1]).sum()),
        distinct=int(valid[:, :2].any(1).sum()),
        by_generator={
            k: dict(ranking=estimates[j, 0], interval=ci(boot[:, j]))
            for j, k in enumerate(ALL)
        },
        primary=mean[0],
        both_finished_and_parsed=form,
        interval=bound,
        mappings=mean[1:3].tolist(),
        secondary=mean[3],
        secondary_mappings=mean[4:].tolist(),
        passes_rank_floor=bool(min(n[:2]) >= 50 and bound[0] > 0.58),
        zero_odds_differences=np.sum(Y == 0.5, axis=(0, 1)).tolist(),
    )


def teacher(bank, key):
    odds = s.read(bank, key)
    labels, info, form = grades(bank, "train")
    strata = defaultdict(Counter)
    counts = Counter()
    accepted = []
    for r in s.questions("train"):
        u = r["id"]
        first = s.coin(bank, u, "acquisition")
        grade = [labels[u, GEN[first ^ j], 0] for j in range(2)]
        raw = odds[u,]

        def select(mode):
            # Return original acquisition slot, even on reversed displays and label swaps.
            if raw[mode] == 0:
                return s.coin(bank, u, "tie") ^ first
            return int(raw[mode] < 0) ^ (mode // 2) ^ (mode % 2)

        slot = select(0)
        shadow = select(1)
        counts["incoming"] += 1
        counts["tie_scores"] += int(raw[0] == 0)
        counts["changed_solution"] += slot != shadow
        counts["accepted"] += grade[slot]
        counts["both_pass"] += all(grade)
        counts["neither_pass"] += not any(grade)
        if len(raw) == 4:
            counts["crossed"] += 1
            counts["label_flip"] += select(0) != select(2)
        if grade[slot]:
            accepted.append(
                Accepted(
                    u, r["subject"], (GEN[first], GEN[1 - first]), tuple(grade), slot
                )
            )
        if sum(grade) == 1:
            g = grade.index(True)
            x = strata[r["subject"], GEN[first ^ g]]
            x["singles"] += 1
            if all(all(form[u, k, 0][:2]) for k in GEN):
                counts["clean_singles"] += 1
                counts["clean_accepted"] += grade[slot]
                counts["clean_first"] += int(g == 0 and grade[slot])
            x["accepted"] += grade[slot]
            x["pass_first"] += int(g == 0 and grade[slot])
            x["first_wins"] += int(select(g) == g)
            x["last_wins"] += int(select(1 - g) == g)
    singles = sum(x["singles"] for x in strata.values())
    n = sum(x["accepted"] for x in strata.values())
    first = sum(x["pass_first"] for x in strata.values())
    assert n + counts["both_pass"] == counts["accepted"]
    assert singles + counts["both_pass"] + counts["neither_pass"] == counts["incoming"]
    result = dict(
        bank=bank,
        teacher=key,
        grade=info,
        counts=counts,
        singles=singles,
        accepted_singles=n,
        first=first,
        first_rate=first / n if n else None,
        signed_incoming=(2 * first - n) / counts["incoming"],
        half_shadow=sum(x["first_wins"] - x["last_wins"] for x in strata.values())
        / (2 * counts["incoming"]),
        updates=(len(accepted) + 7) // 8,
        strata=[
            dict(subject=a, proposer=b, **v) for (a, b), v in sorted(strata.items())
        ],
    )
    if key == "ms24" and bank == 1:
        _, ids = controlled(Bank("dev", "math", 1), accepted)
        result["complete_block_singles"] = len(ids)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=int, choices=[1, 2])
    ap.add_argument("key", choices=s.BATCH)
    args = ap.parse_args()
    report = (teacher if args.key in s.TEACHERS else recognition)(args.bank, args.key)
    report["code"] = sha256_file(Path(__file__))
    p.put(p.HOME / f"bank{args.bank}" / f"{args.key}.json", report)
    print({k: v for k, v in report.items() if k != "strata"})
