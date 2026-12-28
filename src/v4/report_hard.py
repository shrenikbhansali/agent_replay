"""Tests of opposing updates after per-problem gradient matching at initialization."""

from argparse import ArgumentParser
from itertools import product

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, hard_credit as h
from .cross_metrics import sampler
from .report_names import read
from .report_token import ENROLL

GROUPS = {"first": h.ARMS[:2], "isolated": h.ARMS[:4], "both": h.ARMS}


def collect(task, reader, n, group):
    seeds = h.SEEDS[:n]
    mode = "python" if task == "apps" else "sql"
    field = "pass" if mode == "python" else "success"
    p, _, _, ix = h.sample_bank(task)
    correct = [p.ok[a][ix].astype(int) for a in h.PAIR[mode]]
    assert np.all(correct[0] + correct[1] == 1)
    left = correct[0].astype(bool)
    active = GROUPS[group]
    receipts = {}
    contracts = {}
    originals = load_json(ENROLL)
    common = []
    grades = {}
    signed = {}
    for arm in active:
        per = []
        delta = []
        for seed in seeds:
            (values, _), proof, tokens, digest = read(
                p, ix, task, mode, reader, arm, seed, h
            )
            folder, cfg = h.station(mode, reader, arm, seed)
            record = load_json(folder / "complete.json")
            assert record["config"] == cfg
            assert contracts.setdefault(str(seed), proof) == proof
            if not common:
                common.extend(tokens)
            assert tokens == common and len(set(tokens)) == 3
            original = originals[f"{mode}_{reader}_{seed}"]
            assert {k: cfg[k] for k in original["identifiers"]} == dict(
                original["identifiers"], arm=arm
            )
            contract = proof[0].copy()
            calib = contract.pop("comparison")
            assert contract == original["contract"] and calib["max_ratio_error"] < 0.002
            trained = record["train"]
            assert (
                proof == (trained["contract"], trained["initial"])
                and proof[1] != trained["final"]
            )
            loss = np.asarray(trained["signed_endpoint"])
            assert loss.shape == (calib["n"], 2) and np.isfinite(loss).all()
            delta.append(loss.mean(axis=0))
            receipts[f"{arm}_{seed}"] = dict(
                receipt=digest, manifest=sha256_file(folder / "complete.json")
            )
            seq = np.array([[r[field] for r in values[v]] for v in h.VIEWS], int)
            assert seq.shape == (3, len(ix)) and np.isin(seq, (0, 1)).all()
            assert h.VIEWS[0] == "solo"
            solo, a, b = seq
            f = np.where(left, a, b)
            last = np.where(left, b, a)
            per.append((solo, f, last))
        signed[arm] = np.stack(delta)
        grades[arm] = np.stack(per, axis=1)
    source = dict(
        seeds=list(seeds),
        fixed=common,
        receipts=receipts,
        enrollment=sha256_file(ENROLL),
        train={k: list(v) for k, v in contracts.items()},
    )
    return grades, signed, p.cluster[ix], source


def results(grades, signed, cluster):
    evaluate = sampler(cluster)
    raw = {}
    pairs = {}
    gaps = {}
    checks = {}
    for key, (solo, front, back) in grades.items():
        gaps[key] = front - back
        raw[key] = {
            k: evaluate(x)
            for k, x in zip(
                ("solo", "front", "back", "gap"),
                (solo, front, back, gaps[key]),
                strict=True,
            )
        }

    def compare(label, f, last):
        pairs[label] = (gaps[f] - gaps[last]) / 2
        delta = signed[f] - signed[last]
        checks[label] = dict(j=delta[:, 0].tolist(), k=delta[:, 1].tolist())

    compare("J", "JF", "JL")
    if "KF" in grades:
        compare("K", "KF", "KL")
        for op, sign in (("minus", -1), ("plus", 1)):
            pairs["half_J_" + op + "_K"] = pairs["J"] / 2 + sign * pairs["K"]
    if "FF" in grades:
        for z in "FL":
            compare("J_at_" + z, "F" + z, "L" + z)
            compare("K_at_" + z, z + "F", z + "L")
        compare("opposed", "FL", "LF")
        for j, k in product("FL", repeat=2):
            for op, sign in (("minus", -1), ("plus", 1)):
                pairs[f"test_{j}_{op}_{k}"] = (
                    pairs["J_at_" + j] + sign * pairs["K_at_" + k]
                )
    stats = {k: evaluate(a) for k, a in pairs.items()}

    def above(k):
        return stats[k]["simultaneous6"][0] > 0

    def moves(k):
        return max(checks[k]["k"]) < 0

    verdict = {}
    if "K" in stats:
        verdict.update(
            isolated=all(above(k) for k in ("J", "half_J_minus_K", "half_J_plus_K")),
            isolated_move=moves("K"),
        )
    if "opposed" in stats:
        verdict.update(
            competing=all(above(k) for k in stats if k.startswith("test_"))
            and all(min(stats["J_at_" + z]["per_seed"]) > 0 for z in "FL"),
            competing_move=all(moves("K_at_" + z) for z in "FL"),
        )
    assert all(isinstance(v, bool) for v in verdict.values())
    return dict(
        n=len(cluster),
        clusters=len(set(cluster)),
        fits=raw,
        contrasts=stats,
        endpoints={k: v.tolist() for k, v in signed.items()},
        differences=checks,
        tests=verdict,
    )


def run(task, reader, n, group, check):
    grades, signed, cluster, source = collect(task, reader, n, group)
    scores = results(grades, signed, cluster)
    joint = n == 3 and group == "both" and all(scores["tests"].values())
    rec = dict(
        task=task,
        reader=reader,
        group=group,
        protocol=h.LOCK,
        verified=True,
        source=source,
        scores=scores,
        meets=joint,
    )
    name = REPORT / h.REPORT_KEY / f"{task}_{reader}_{group}_{n}s.json"
    if check or name.exists():
        assert load_json(name) == rec
    else:
        save_json(name, rec)
    print(
        name.stem,
        {k: round(z["point"], 3) for k, z in scores["contrasts"].items()},
        scores["tests"],
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("task", choices=["apps", "bird", "spider"])
    ap.add_argument("reader", choices=h.READERS)
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("n", type=int, choices=[1, 3])
    ap.add_argument("--check", action="store_true")
    run(**vars(ap.parse_args()))
