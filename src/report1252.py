"""Verified public report for Study 1252 (KaggleDBQA and WikiSQL)."""
import os
from pathlib import Path
import sys

import numpy as np

from bxproof import ROOT, freeze, load, sha, tasks
import forecast1252 as fc
import hold1252 as h
import panel1252 as p
import stats1252 as stats
from ties1219 import a, c, hx, l

OUT = p.OUT
COLUMNS = ("success", "match_o", "match_q", "valid", "strict", "tokens", "truncated", "limit")


def collect(tags):
    p.e.cpu()
    inv = p.inventory()
    raw_offers, bank_receipt = h.verified_bank()
    frozen_forecasts = h.verified_forecasts()
    worker = h.engine("reader")
    decoders, runs, fixed = {}, {}, {}
    for task in tasks(tags, "hold1252"):
        if task["args"][2] == "draft":
            continue
        info, meta, grades = worker.verified(task)
        model, seed, role = h.parse_reader(task["args"])
        node = OUT/task["job"]
        assert task["job"] not in runs

        def same(k, val):
            assert fixed.setdefault((model, k), val) == val, (model, k)

        same("population", info["population"])
        same("device", info["device"])
        same((seed, "before"), info["state"]["before"])
        if role != "base":
            same((seed, "training_fixed"), info["training"]["fixed"])
        if model not in decoders:
            a.setup(model)
            decoders[model] = l.c.get_tokenizer(model)
        tk = decoders[model]
        size = len(tk)
        outcomes = {}
        for env in h.DOMAINS:
            n = p.N[env]
            pop = info["population"][env]
            assert pop["proposals"] == bank_receipt["panels"][env]["proposals_hash"]
            keep = h.enroll_reader(env, tk)[0] if pop["eligible"] != n else list(range(n))
            assert hx(keep) == pop["retained"] and len(keep) == pop["eligible"]
            ref_panel = inv["panels"][env]
            bank_panel = bank_receipt["panels"][env]["proposals"]
            columns = []
            for view in h.t.ORDERS:
                name = env+"_"+view
                metric = info["metrics"][name]
                same(("inputs", name), metric["inputs"])
                tokens = a.read(node/(name+".jsonl.gz"))
                assert metric["n"] == len(tokens) == len(keep) and metric["out"] == sum(map(len, tokens))
                texts, cut, lengths = [None]*n, [0]*n, [0]*n
                for idx, y in zip(keep, tokens, strict=True):
                    texts[idx] = a.parse(tk, y, size)
                    cut[idx], lengths[idx] = int(y[-1] != tk.eos_token_id), len(y)
                assert metric["complete"] == hx(texts)
                items = grades[env][view]
                assert len(items) == n
                rows = []
                for i, item in enumerate(items):
                    assert item["scorable"] == bool(ref_panel["scorable"][i])
                    matches = []
                    for solver in h.MODELS:
                        prop = raw_offers[env][solver][i]
                        ok = bool(texts[i]) and prop != c.MISSING and prop == texts[i]
                        if ok:
                            assert int(item["success"]) == bank_panel[solver]["correct"][i]
                        matches.append(int(ok))
                    if not lengths[i]:
                        assert not item["success"]
                    rows.append([int(item["success"]), *matches, int(item["valid"]), int(item["strict"]),
                                 lengths[i], cut[i], int(item["status"] == "limit")])
                columns.append(rows)
            mat = np.stack(columns, axis=1)
            assert mat.shape == (n, 2, len(COLUMNS))
            outcomes[env] = mat.tolist()
        runs[task["job"]] = dict(meta, outcomes=outcomes, population=info["population"])
        print("Verified", task["job"], model, role, seed, flush=True)
    assert runs
    return inv, bank_receipt, frozen_forecasts, runs


def main(version, tags):
    inv, bank_receipt, frozen_forecasts, runs = collect(tags)
    summary = stats.report(inv, bank_receipt, frozen_forecasts, runs)
    if version == "all":
        assert summary["full"]
    for key, cell in sorted(summary["cells"].items()):
        c_d = cell["comparisons"]["conflict"]["D"]["mean"]
        obs_h = cell["forecast"]["observed"]["H"]["mean"]
        pred_h = cell["forecast"]["predictions"]["gap"]
        eq_f = cell["equal_gains"].get("weaker_order", {}).get("mean")
        print(key, f"D/2={c_d:+.2f}", f"pred_H={pred_h:+.2f}", f"obs_H={obs_h:+.2f}", f"eq_floor={eq_f}", flush=True)
    files = [Path(__file__), Path(stats.__file__), Path(fc.__file__), ROOT/"src/bxproof.py"]
    doc = dict(
        **summary,
        tags=list(tags),
        columns=list(COLUMNS),
        views=list(h.t.ORDERS),
        runs=runs,
        inventory=sha(p.INDEX),
        bank_receipt=sha(h.BANK_RECEIPT),
        forecasts=sha(h.FORECAST),
        sources={**h.pins("reader"), **{p.e.localpath(f): sha(f) for f in files}},
    )
    job = os.environ["SLURM_JOB_ID"]
    path = OUT/(version+".json")
    if path.exists():
        prev = load(path)
        assert prev.pop("job") != job and prev == doc
        freeze(OUT/(version+"_checked.json"), dict(job=job, receipt=sha(path)))
    else:
        freeze(path, dict(job=job, **doc))


if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1], sys.argv[2:])
