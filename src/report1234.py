"""Verify the original 1219 fits, program pairs, and every link to the forecast commit."""
import os
from pathlib import Path
import sys

import numpy as np
from bxproof import ROOT, load, sha, tasks, freeze
from forecast1234 import SQL, MODELS, G, OUT, original, hx, COMMIT, ORIGINAL
import gempair1234 as w
import stats1234 as stats

COLUMNS = ("success", "gemma", "partner", "valid", "strict", "tokens", "cut", "limit")


def anchors(tags):
    result = {}
    for record in tasks(tags, "ties1219"):
        model, seed, role = w.t.parse(record["args"])
        if role not in w.ROLES:
            continue
        assert (model, seed, role) not in result
        result[model, seed, role] = record
    return result


def compare(record, info, old):
    before, meta, _ = w.t.verified(record)
    for field in ("args", "budget", "training", "state"):
        assert before[field] == info[field], field
    assert info["digests"]["bill.json"] == before["digests"]["bill.json"]
    for env in SQL:
        for field in ("schema", "goals", "n"):
            assert info["population"][env][field] == before["population"][env][field]
    if meta["seed"] == 119301:
        initial = old["runs"][record["job"]]
        assert meta["check"] == initial["check"] and before["state"] == initial["weights"]
    return {k: meta[k] for k in ("tag", "job", "check", "verifier")}


def collect(tags):
    worker = w.engine()
    data, commitments = original()
    base = anchors(tags)
    offers = w.u.bank()
    decoders, runs, fixed = {}, {}, {}
    for task in tasks(tags, "gempair1234"):
        info, meta, raw = worker.verified(task)
        model, seed, role = w.parse(task["args"])
        node = OUT/task["job"]
        meta["reference"] = compare(base[model, seed, role], info, data)
        assert task["job"] not in runs

        def same(key, val):
            assert fixed.setdefault((model, key), val) == val

        same("population", info["population"])
        same("hardware", info["device"])
        same(("initial", seed), info["state"]["before"])
        same(("training", seed), info["training"]["fixed"])
        if model not in decoders:
            decoders[model] = w.l.c.get_tokenizer(model)
        tk = decoders[model]
        size = len(tk)  # Immutable tokenizer. Avoid rebuilding its vocabulary per response.
        response = {}
        for env in SQL:
            part, pop = data["panels"][env], info["population"][env]
            assert commitments["checks"][env] == hx({m: offers[m][env] for m in (*MODELS, G)})
            assert pop["proposals"] == commitments["checks"][env]
            response[env] = {}
            for partner in MODELS:
                keep, columns = pop[partner]["retain"], []
                assert keep == sorted(set(keep)) and pop[partner]["eligible"] == len(keep)
                n = pop["n"]
                for view in w.ORDERS[partner]:
                    name = env+"_"+view
                    metric = info["metrics"][name]
                    same(("inputs", name), metric["inputs"])
                    items = raw[env][view]
                    tokens = w.a.read(node/(name+".jsonl.gz"))
                    assert metric["n"] == len(tokens) == len(keep) and len(items) == n
                    texts, cut, lengths = [None]*n, [0]*n, [0]*n
                    for j, y in zip(keep, tokens, strict=True):
                        texts[j] = w.a.parse(tk, y, size)
                        cut[j], lengths[j] = int(y[-1] != tk.eos_token_id), len(y)
                    assert metric["complete"] == hx(texts)
                    assert metric["out"] == sum(lengths)
                    column = []
                    for i, grade in enumerate(items):
                        assert grade["scorable"] == part["scorable"][i]
                        agreement = []
                        for provider in (G, partner):
                            proposal = offers[provider][env][i]
                            exact = bool(texts[i]) and proposal != w.c.MISSING and proposal == texts[i]
                            if exact:
                                assert grade["success"] == part["proposals"][provider]["correct"][i]
                            agreement.append(int(exact))
                        if not lengths[i]:
                            assert not grade["success"]
                        column.append([int(grade["success"]), *agreement, int(grade["valid"]), int(grade["strict"]),
                                       lengths[i], cut[i], int(grade["status"] == "limit")])
                    columns.append(column)
                matrix = np.stack(columns, axis=1)
                assert matrix.shape == (n, 2, len(COLUMNS))
                response[env][partner] = matrix.tolist()
        runs[task["job"]] = dict(meta, outcomes=response, population=info["population"])
        print("Verified", task["job"], model, role, seed, flush=True)
    assert runs
    return data, commitments, runs


def main(name, tags):
    data, commitments, runs = collect(tags)
    result = stats.report(data, commitments, runs)
    if name == "all":
        assert result["full"]
    for k, r in result["cells"].items():
        observed = r["routes"]["fixed"]["observed"]["H"]["mean"]
        print(k, "forecast", commitments["cells"][k]["predictions"]["fixed"]["gap"],
              "observed", observed, "conditional", r["comparisons"]["conflict"]["D"]["mean"])
    paths = [Path(stats.__file__), Path(__file__), ROOT/"src/bxproof.py"]
    freeze(OUT/(name+".json"), dict(**result, job=os.environ["SLURM_JOB_ID"], runs=runs,
          forecast=sha(COMMIT), calibration=sha(ORIGINAL), columns=COLUMNS, views=["gemma_first", "gemma_last"],
          sources={**w.pins(), **{w.e.localpath(p): sha(p) for p in paths}}))


if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1], sys.argv[2:])
