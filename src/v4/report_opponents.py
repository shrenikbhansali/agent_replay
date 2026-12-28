"""Opponent bounds from the validated Tülu HelpSteer scores. No new model calls."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
import sys

import numpy as np

from tiebench import load_json, sha256_file, save_json
from . import ROOT, REPORT, RUN

sys.path.insert(0, str(ROOT / "demo/preference"))
import opponents as op

PROTOCOL = "5a8c11582c95297e20245e01f3924eca603569f537cf7818a456b1c94271273a"
BASELINE = "690dfffb0670e7293523e2345b5a137cb530b47975665837b95747be5f39bfe7"
LISTS = REPORT / "lists/tulu_bf16_1.json"
OUT = REPORT / "lists/opponents.json"
BANK = REPORT / "public_orientation/enrollment.json"
HOME = RUN / "public_orientation"
NAMES = ("mean", "overall", "prm", "help")


def lists(query, pairs):
    """Outdegree gives an order equivalent to the grades, including all ties."""
    parts = defaultdict(set)
    for i, j in pairs:
        assert i != j and query[i] == query[j]
        parts[query[i]].add((int(i), int(j)))
    assert sum(map(len, parts.values())) == len(pairs)
    ids, grade = [], []
    for key in sorted(parts):
        edges = parts[key]
        doc = sorted({j for p in edges for j in p})
        if len(doc) != 4:
            continue
        g = Counter(x for x, _ in edges)
        assert {(x, y) for x, y in product(doc, repeat=2) if g[x] > g[y]} == edges
        ids.append(doc)
        grade.append([g[j] for j in doc])
    return np.asarray(ids, int), np.asarray(grade, int)


def columns(r):
    b = load_json(BANK)
    assert sha256_file(BANK) == r["receipts"]["bank"]

    def read(k):
        p = HOME / "inputs" / (k + ".npy")
        assert sha256_file(p) == b["panels" if k == "valid" else "arr"][k]
        return np.load(p, allow_pickle=False)

    length = np.diff(read("offset")) - read("q")
    valid = read("valid")
    assert length.min() > 1 and len(valid) == r["groups"]["strict_links"]
    ids, grades = lists(read("query"), valid)
    assert len(ids) == r["groups"]["kept_4"] == 317
    return ids, grades, length, valid


def fetch(precision, r, n, edges):
    hashes = {}
    models = {}
    out = {}
    for name in ("base", *NAMES):
        root = (
            HOME / name
            if precision == "bf16"
            else RUN / "fine/fp16" / name / "orientation"
        )
        sig = sha256_file(root / "complete.json")
        done = load_json(root / "complete.json")
        seal = load_json(root / "checked.json")
        assert sha256_file(root / "scores.npy") == done["digest"]
        x = np.load(root / "scores.npy", allow_pickle=False)
        assert (
            x.shape == (n, 2)
            and x.dtype == (np.float32 if precision == "bf16" else np.float64)
            and np.isfinite(x).all()
            and x.max() <= 1e-5
        )
        x = x.astype(np.float64)
        if precision == "bf16":
            cfg = done["spec"]
            assert sig == r["receipts"][name] == seal["complete"]
            assert cfg["enrollment"] == sha256_file(BANK) and done["docs"] == n
            control = np.asarray(done["checks"])
            assert abs(control[:, 3]).max() < 0.05 and abs(control[:, 4]).max() < 0.30
        else:
            cfg = done["config"]
            assert sig == seal["digest"] and cfg["bank"] == sha256_file(BANK)
            assert (
                cfg["kind"] == "orientation" and cfg["precision"] == precision == "fp16"
            )
            assert done["conversion"]["overflow"] == 0
            assert done["anchor_test"]["valid"] and done["float32_test"]["valid"]
        assert cfg["subject"] == name
        models[name] = cfg["model"]
        hashes[name] = sig
        if name == "base":
            ref = x
        else:
            y = (x - ref).sum(1)
            if precision == "bf16":
                i, j = edges.T
                agree = (y[i] > y[j]).astype(float) + 0.5 * (y[i] == y[j])
                assert abs(agree.mean() - r["links"][name]["row_mean"]) < 1e-12
            out[name] = y
    return out, hashes, models


def experiment(grade, length, first, second):
    assert grade.shape == length.shape == first.shape == second.shape
    records = []
    for g, l, a, b in zip(grade, length, first, second, strict=True):
        question = op.prepare(
            dict(
                grades=g.tolist(),
                lengths=l.tolist(),
                first=a.tolist(),
                second=b.tolist(),
            )
        )
        if question is not None:
            order = np.argsort(-g, kind="stable")
            # Second implementation of all four comparison outcomes.
            for z, s in ((a, question.first), (b, question.second)):
                x, y = order[:2], order[2:]
                h = z[x, None] - z[y][None, :]
                truth = (h > 0).astype(int) * 2 + (h == 0)
                assert (int(truth.trace()), int(np.fliplr(truth).trace())) == s
            records.append(question)
    return op.panels(records)


def compare_replay(a, b):
    assert len(a) == len(b)
    one = np.array([z.gap() for z in a])
    two = np.array([z.gap() for z in b])
    ma, mb = (v[:, 0] != v[:, 1] for v in (one, two))
    return dict(
        n=len(a),
        both=int((ma & mb).sum()),
        first_only=int((ma & ~mb).sum()),
        second_only=int((~ma & mb).sum()),
        neither=int((~ma & ~mb).sum()),
        exact_contrasts=int(np.all(one == two, axis=1).sum()),
        frozen={k: op.score(b, idx) for k, idx in op.rules(a).items()},
    )


def run(check):
    assert (
        sha256_file(ROOT / "prereg/v4_opponents.md") == PROTOCOL
        and sha256_file(LISTS) == BASELINE
    )
    r = load_json(LISTS)
    ids, g, l, edge = columns(r)
    summaries = {}
    proof = {}
    panel = {}
    revision = {}
    for prec in ("bf16", "fp16"):
        x, proof[prec], models = fetch(prec, r, len(l), edge)
        assert not revision or revision == models
        revision = models
        summaries[prec] = {}
        panel[prec] = {}
        for u, v in combinations(NAMES, 2):
            name = f"{u}_{v}"
            parts = experiment(g, l[ids], x[u][ids], x[v][ids])
            assert [len(part) for part in parts.values()] == [118, 105, 223]
            panel[prec][name] = parts
            out = {k: op.analyze(part) for k, part in parts.items()}
            summaries[prec][name] = out
            result = out["fixed_grades"]
            row = result["fixed"]
            print(
                prec,
                name,
                result["sensitive"],
                "of",
                result["n"],
                round(result["fair"]["mean"], 3),
                [
                    round(row[k]["gap"], 3)
                    for k in (
                        "minimum",
                        "maximum",
                        "quota_min",
                        "quota_max",
                        "M",
                        "N",
                        "similar_lengths",
                        "opposite_lengths",
                    )
                ],
                round(result["fair"]["first_ahead"], 4),
                round(result["fair"]["tied"], 4),
                flush=True,
            )
    replay = {
        k: {t: compare_replay(part, panel["fp16"][k][t]) for t, part in groups.items()}
        for k, groups in panel["bf16"].items()
    }
    obj = dict(
        protocol=PROTOCOL,
        parent=BASELINE,
        input_bank=sha256_file(BANK),
        receipts=proof,
        revisions=revision,
        summaries=summaries,
        replay=replay,
        programs=[sha256_file(__file__), sha256_file(op.__file__)],
    )
    if check or OUT.exists():
        assert load_json(OUT) == obj
    else:
        print(save_json(OUT, obj))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
