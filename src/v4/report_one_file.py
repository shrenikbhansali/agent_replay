"""Evaluate blinded one-file review scores and reproduce rankings with the public CLI."""

import argparse
from hashlib import sha256
import sys
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import ROOT, one_file as bank, one_stats as st, sibling_counts as sc

sys.path.insert(0, str(ROOT / "demo/preference"))
import visible

PRIOR = sc.FOLDER / "review_budget.json"


def token_keys(array):
    q, p, seq = (array[k] for k in ("q", "offset", "tokens"))
    for i, n in enumerate(q):
        yield (
            int(n),
            sha256(seq[p[i] : p[i + 1]].astype("<i4", copy=False).tobytes()).digest(),
        )


def check_alignment(old, current):
    groups = {}
    for j, key in enumerate(token_keys(old)):
        groups.setdefault(key, []).append(j)
    pairs = [
        (i, j) for i, key in enumerate(token_keys(current)) for j in groups.get(key, ())
    ]
    if not pairs:
        raise AssertionError("No common transcripts with the earlier evaluation")
    rows, origins = np.array(pairs, int).T
    for i, j in pairs:

        def part(d, k):
            return d["tokens"][d["offset"][k] : d["offset"][k + 1]]

        assert (
            np.array_equal(part(old, j), part(current, i))
            and old["q"][j] == current["q"][i]
        )
    return rows, origins


def archive(x, scores):
    old = bank.f.s.load(False)[0]
    _, _, original, _, _ = sc.inputs()
    i, j = check_alignment(old, x)
    report = dict(
        n=len(i), distinct_old=len(set(j)), distinct_current=len(set(i)), changes={}
    )
    for k, values in scores.items():
        delta = np.abs(original[k][j] - values[i])
        lens = np.diff(x["offset"])[i] - x["q"][i]
        report["changes"][k] = dict(
            mean_abs=float(delta.mean()),
            maximum=float(delta.max()),
            p99=float(np.percentile(delta, 99)),
            mean_per_token=float((delta / lens).mean()),
            max_per_token=float((delta / lens).max()),
        )
    return report


def verify_cli(raw, ids, methods, order):
    data = [
        dict(id=uid, **{k: z[i].tolist() for k, z in raw.items() if k != "prm"})
        for i, uid in enumerate(ids)
    ]
    for method in visible.METHODS:
        independent = visible.rank(reversed(data), method)
        indices = order[method]
        assert [ids[i] for i in indices] == [r.id for r in independent]
        np.testing.assert_allclose(
            [r.score for r in independent], methods[method][indices], atol=1e-10, rtol=0
        )
        yield method, independent


def verify_posthoc(queues, ids, truth, summary):
    check = visible.gold(
        dict(id=k, reversal=bool(y), rejection=bool(z))
        for k, (_, y, z) in zip(ids, truth, strict=True)
    )
    for method, ranking in queues.items():
        val = visible.evaluate(ranking, check, st.budget(len(ids), 5))
        res = summary["populations"]["all"]["ranking"][method]["budgets"]["5"]
        for event, records in val.items():
            for key in ("hits", "precision", "recall"):
                assert records[key] == res[event][key]


def report(doc, mat, name, raw, use_prm):
    (other,) = bank.design.FILES.keys() - {name}
    pairs = mat[name]
    group = doc["query"][pairs[:, 0]]
    L = (np.diff(doc["offset"]) - doc["q"])[pairs]
    records = dict(
        visible=raw[name][pairs], hidden=raw[other][pairs], reference=raw["base"][pairs]
    )
    if use_prm:
        records["prm"] = raw["prm"][pairs]
    keys = [v.decode() for v in mat[name + "_uid"]]
    scores = st.scores(records, L)
    rank = st.rankings(scores, keys)
    validation = dict(verify_cli(records, keys, scores, rank))
    return group, scores, rank, validation, keys


def run(precision, check, prm):
    bank.register()
    doc, mat, z = bank.load()
    cutoff = load_json(PRIOR)["panels"]["shared"]["views"]["difference"]["operating"][
        "threshold"
    ]
    values, receipts = {}, {}
    for k in bank.MODELS:
        if k == "prm" and not prm:
            continue
        scores, r = bank.f.load(k, bank.NAME, precision, doc)
        values[k] = scores.sum(axis=1)
        receipts[k] = dict(
            job=r["job"],
            seconds=r["seconds"],
            receipt=sha256_file(
                bank.f.folders(k, bank.NAME, precision) / "complete.json"
            ),
            anchor=r["anchor_test"],
            fp32=r["float32_test"],
        )
    ordered = {k: report(doc, mat, k, values, prm) for k in bank.design.FILES}
    summaries = {}
    for name, (group, scores, rank, validation, keys) in ordered.items():
        # Hidden labels enter only after all score calculations in both directions.
        truth = bank.labels(name, z)
        result = st.analyze(scores, rank, truth, group, cutoff)
        verify_posthoc(validation, keys, truth, result)
        summaries[name] = result
        print(
            name,
            result["n"],
            result["reversal"],
            result["rejection"],
            result["inference"],
        )
        for method, item in result["populations"]["all"]["ranking"].items():
            row = item["budgets"]["5"]
            print(
                method,
                row["reversal"]["hits"],
                row["rejection"]["hits"],
                row["inspected"],
            )
    data = dict(
        protocol=bank.PROTOCOL,
        precision=precision,
        models=list(values),
        prior=sha256_file(PRIOR),
        sibling=sha256_file(sc.SOURCE),
        enrollment=sha256_file(bank.LOCK),
        documents=archive(doc, values),
        inputs=receipts,
        panels=summaries,
        methods=[
            sha256_file(a)
            for a in (
                __file__,
                bank.__file__,
                bank.f.__file__,
                bank.design.__file__,
                st.__file__,
                sc.__file__,
                visible.__file__,
                visible.review.__file__,
            )
        ],
    )
    target = bank.OUT / (precision + ("_extended" if prm else "_main") + ".json")
    if prm:
        initial = load_json(bank.OUT / (precision + "_main.json"))
        for tag in bank.design.FILES:
            assert initial["panels"][tag]["inference"] == summaries[tag]["inference"]
        assert all(data["inputs"][k] == v for k, v in initial["inputs"].items())
    if check or target.exists():
        assert load_json(target) == data
    else:
        print(save_json(target, data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=bank.f.PREC, default="fp16")
    parser.add_argument("--prm", action="store_true")
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
