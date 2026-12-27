"""Verify the shared sequences and compare old, weak and repeated supervision."""

import argparse
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT
from .dual import TASKS, SUB
from .banks import load_panel
from .crosswork import train_path, verify_fit, READERS, SEEDS
from .report_dual import outcomes
from .history import DOSE, SERIES, BLOCK, ROOT
from .allocation_eval import paired_estimates

SCHEDULE = (
    "order",
    "prompt_digest",
    "valid",
    "seed",
    "steps",
    "tokens",
    "n",
    "batch",
    "rank",
    "lr",
    "micro",
)


def read(reader, seed, section):
    reference = {}
    source = {}
    proofs = {}
    for code, arm in BLOCK.items():
        data, proof = verify_fit(reader, arm, seed)
        if reference:
            assert data["fit"] == reference["A"]["fit"] and data["eval"] == reference["A"]["eval"]
            assert all(data["stats"][k] == reference["A"]["stats"][k] for k in (*SCHEDULE, "init"))
        reference[code] = data
        proofs[code] = proof
        source[code] = load_json(train_path(reader, arm, seed) / "scores.json")
    if section == "anchors":
        return source, proofs
    plans = DOSE if section == "dose" else SERIES
    first = {}
    for plan in plans:
        folder = ROOT / f"{reader}_{plan}_{seed}"
        receipt = load_json(folder / "complete.json")
        origin = plan[0] if section == "repeat" else "R"
        assert receipt["source"] == proofs[origin]
        assert (reader, plan, seed) == tuple(receipt[k] for k in ("reader", "plan", "seed"))
        expected = [plan] if section == "dose" else [plan[:2], plan]
        assert [d["prefix"] for d in receipt["stages"]] == expected
        previous = None
        for d in receipt["stages"]:
            k = d["prefix"]
            st = d["stats"]
            assert all(st[j] == reference["A"]["stats"][j] for j in SCHEDULE)
            if section == "dose":
                assert d["change"]["changes"] == DOSE[plan]
                assert d["change"]["positive"] == 56 + DOSE[plan]
                assert st["init"] == proofs["R"]["init"]
            else:
                assert not d["change"]
                assert st["targets"] == reference[k[-1]]["stats"]["targets"]
                if previous is not None:
                    assert st["init"] == previous
                else:
                    assert first.setdefault(origin, st["init"]) == st["init"]
            previous = d["end"]
            f = folder / (k + ".json")
            assert d["sha"] == sha256_file(f)
            source[k] = load_json(f)
            proofs[k] = dict(stage=d, run=sha256_file(folder / "complete.json"))
    if section == "repeat":
        assert first["A"] != first["B"]
        for pair in (("AB", "BA"), ("ABE", "BAE")):
            assert sorted(pair[0]) == sorted(pair[1])
    return source, proofs


def series(reader, section, seeds, draws):
    banks = {t: load_panel(t, models=SUB[t]) for t in TASKS}
    data = {t: defaultdict(list) for t in TASKS}
    links = {}
    for seed in seeds:
        current, links[str(seed)] = read(reader, seed, section)
        for name, values in current.items():
            for t, p in banks.items():
                grade, ch, conf = outcomes(values[t], p, t)
                for k, z in dict(
                    old=grade[0].mean(0),
                    old_first=grade[0, 0],
                    old_last=grade[0, 1],
                    new=grade[1].mean(0),
                    gain_first=grade[1, 0] - grade[0, 0],
                    gain_last=grade[1, 1] - grade[0, 1],
                    first=(1 - ch[0]).mean(0),
                    first_conflict=(1 - ch[0]).mean(0),
                    first_mass=np.where(ch[0], 1 - conf[0], conf[0]).mean(0),
                    confidence=conf[0].mean(0),
                    conflict_acc=grade[0].mean(0),
                ).items():
                    data[t][name, k].append(z)
    contrasts = [("A", "B", "full")]
    if section == "dose":
        contrasts += [("p6", "m6", "weak"), ("p28", "m28", "medium")]
    if section == "repeat":
        contrasts += [
            ("BA", "AB", "recent"),
            ("BAE", "ABE", "remaining"),
            ("AA", "BB", "continued"),
            ("AAE", "BBE", "continued_remaining"),
        ]
    masks = {}
    for t, p in banks.items():
        a, _, b = SUB[t]
        d = data[t]
        masks[t] = {
            k: p.ok[a] != p.ok[b] if "conflict" in k else np.ones(len(p.rows), bool) for _, k in d
        }
        for key in list(d):
            d[key] = np.stack(d[key])
        for k in masks[t]:
            for left, right, label in contrasts:
                d[label, k] = d[left, k] - d[right, k]
            if section == "dose":
                for name, scale in (("weak", 6 / 56), ("medium", 0.5)):
                    d[name + "_minus_linear", k] = d[name, k] - scale * d["full", k]
            if section == "repeat":
                d["common_change", k] = d["remaining", k] - d["recent", k]
    stats = paired_estimates(data, banks, masks, seeds, draws)
    for group, record in stats["overall"].items():
        decision = record["decision_first"]
        print(
            group,
            round(decision["point"], 2),
            np.round(decision["ci95"], 2),
            round(record["old"]["point"], 2),
        )
    return dict(reader=reader, section=section, seeds=seeds, draws=draws, inputs=links, stats=stats)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("reader", choices=READERS)
    a.add_argument("section", choices=("anchors", "dose", "repeat"))
    a.add_argument("--seeds", default=str(SEEDS[0]))
    a.add_argument("--draws", type=int, default=10000)
    args = a.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    result = series(args.reader, args.section, seeds, args.draws)
    save_json(
        REPORT / "history" / f"{args.section}_{args.reader}_{len(seeds)}s.json", result, overwrite=True
    )
