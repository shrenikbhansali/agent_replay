"""Second calculation of list choices using dictionaries and scalar utilities."""

import argparse
from collections import defaultdict
from itertools import combinations
from statistics import mean, stdev
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import trace_rebuild as direct, report_orientation as exp
from . import REPORT

BASE = REPORT / "lists"


def lists():
    orig = defaultdict(dict)
    excluded = set()
    for x in direct.read("helpsteer-validation.jsonl.gz"):
        q, a = x["prompt"], x["response"]
        if a in orig[q] or not q or not a:
            excluded.add(q)
        orig[q][a] = tuple(int(x[f]) for f in direct.LABELS)
    for x in direct.read("helpsteer-train.jsonl.gz"):
        if x["prompt"] in orig:
            excluded.add(x["prompt"])
    norm = lambda x: " ".join(x.split())
    exposed = {
        norm(x["chosen"][0]["content"])
        for x in direct.read("tulu-helpsteer-0-helpsteer-00000-of-00001.jsonl")
    }
    out = {
        q: v
        for q, v in orig.items()
        if q not in excluded and norm(q) not in exposed and len(set(map(sum, v.values()))) > 1
    }
    assert len(set(map(norm, out))) == len(out)
    return out


def public(report):
    data, p, _ = direct.t.load()
    k = report["mode"]
    scores = {}
    for method in report["policy"]:
        if k == "bf16":
            x = direct.old.load(method, data)[0]
        else:
            x = direct.new.load(method, "orientation", k, data)[0]
        if method == "base":
            base = x
        else:
            z = [
                (float(u) - float(a)) + (float(v) - float(b))
                for (u, v), (a, b) in zip(x, base, strict=True)
            ]
            scores[method + "_total"] = [z]
    tok = direct.sp.SentencePieceProcessor(model_file=str(direct.PUB / "models/base/tokenizer.model"))
    table = {}
    for i in set(map(int, p["valid"].flat)):
        key = direct.key(data["tokens"][data["offset"][i] : data["offset"][i + 1]], data["q"][i])
        assert key not in table
        table[key] = i

    def ix(q, a):
        text = f"<|user|>\n{q}\n<|assistant|>\n"
        return table.get(
            direct.key([1, *tok.encode_as_ids(text + a), 2], len(tok.encode_as_ids(text)) + 1)
        )

    if k == "bf16":
        other = direct.t.OUT / ("public_" + "_".join(report["policy"][2:]) + ".json")
    else:
        other = (
            direct.new.OUT
            / k
            / ("orientation_all.json" if len(report["policy"]) > 5 else "orientation_core.json")
        )
    original = load_json(other)["panels"]["valid"]["all"]["total"]["relative"]
    for method, rec in report["links"].items():
        assert original[method]["orientation"] == rec
    return scores, ix, other


def modern(report):
    reader = report["reader"]
    mode = report["mode"]
    names = report["policy"]
    data, _, v, proof = exp.load(reader, mode, report["n"], names)
    docs, _, counts = exp.bank.enroll()
    source = load_json(exp.bank.PUBLIC / "enrollment.json")
    assert counts["order"] == source["counts"]["order"]
    eligible = set(map(int, data["valid"].flat))
    selected = {docs[i if mode == "short" else data["original"][i]]: i for i in eligible}
    assert len(selected) == len(eligible)
    suffix = "" if len(names) == 2 else "_" + "_".join(names[2:])
    path = exp.bank.PUBLIC / (f"{reader}_{mode}_{report['n']}" + suffix + ".json")
    other = load_json(path)
    assert other["verified"] == proof
    for name, rec in report["links"].items():
        prior = other["panels"]["valid"]["total"]["all"]["estimates"][name]
        assert rec["prompts"] == prior["prompts"] and abs(rec["mean"] - prior["point"] / 100) < 1e-12
    return {k + "_total": p for k, p in v.items()}, lambda q, a: selected.get((q, a)), path


def rating(v, val):
    chosen = [j for j in v if v[j] == max(v.values())]
    totals = {j: sum(val[j]) for j in v}

    def bits(j):
        return (
            totals[j],
            int(totals[j] == max(totals.values())),
            int(totals[j] == min(totals.values())),
            int(any(all(x < y for x, y in zip(val[j], val[k])) for k in v)),
            *val[j],
        )

    return list(map(mean, zip(*(bits(j) for j in chosen))))


def aggregate(lists, scores, k):
    metrics = defaultdict(list)
    for group in lists:
        acc = defaultdict(list)
        for subset in combinations(sorted(group), k):
            for name, v in scores.items():
                for z in v:
                    acc[name].append(rating({j: float(z[j]) for j in subset}, group))
            acc["uniform"].append(rating({j: 0 for j in subset}, group))
        for name, rows in acc.items():
            metrics[name].append(list(map(mean, zip(*rows))))
    return metrics


def verify(tag):
    fn = BASE / (tag + ".json")
    x = load_json(fn)
    scores, ix, other = (public if x["reader"] == "tulu" else modern)(x)
    rows = []
    for q, g in lists().items():
        z = {ix(q, a): grade for a, grade in g.items()}
        if len(g) == 4 and len(z) == 4 and None not in z:
            rows.append(z)
    saved = {}
    for k in range(1, 5):
        got = aggregate(rows, scores, k)
        v = x["panels"][f"four_{k}"]
        assert v["prompts"] == len(rows) == v["lists"]
        out = {}
        for method, items in got.items():
            base = v["methods"][method]
            mu = list(map(mean, zip(*items)))
            np.testing.assert_allclose(mu, base["means"][:8], atol=1e-10, rtol=0)
            gap = [a[0] - b[0] for a, b in zip(items, got["uniform"], strict=True)]
            sem = stdev(gap) / len(gap) ** 0.5
            if method != "uniform":
                ci = [mean(gap) + z * sem for z in (-1.96, 1.96)]
                np.testing.assert_allclose(
                    ci, np.array(v["minus_uniform"][method]["ci95"])[:, 0], atol=1e-10, rtol=0
                )
            out[method] = dict(
                total=mu[0], best=mu[1], worst=mu[2], dominated=mu[3], versus_uniform=mean(gap)
            )
        saved[str(k)] = out
    res = dict(
        script=sha256_file(__file__),
        source=sha256_file(fn),
        pairs=sha256_file(other),
        size=len(rows),
        subsets=saved,
    )
    print(tag, len(rows), {a: round(r["total"], 4) for a, r in saved["4"].items()}, flush=True)
    path = BASE / ("check_" + tag + ".json")
    if path.exists():
        assert load_json(path) == res
    else:
        save_json(path, res)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    verify(p.parse_args().tag)
