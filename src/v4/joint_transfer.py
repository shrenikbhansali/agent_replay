"""Test the preregistered value of a paired unaided grade count on public banks."""

import argparse
from itertools import product
import numpy as np

from tiebench import load_json, save_json, sha256_file, hx
from tiebench.categorical import from_counts
from tiebench.check_joint import validate_card, EXTRA, LEVELS
from . import REPORT, ROOT
from .crossover import DIGEST
from .crossover_lock import LOCK, MODELS, PAIR, PY_PAIR, ARMS
from .cross_metrics import Writer, joint
from .report_crossover import assemble, fetch, bank
from .joint_information import summarize

PLAN = ROOT / "prereg/v4_joint_transfer.md"
PRE = "e8522e890a37b54ac014cba6251bf7714a50da640fe8dfa1e375a25625202dbf"
OUT = REPORT / "joint_transfer"
TASKS = ("bird", "spider", "apps")
KEYS = LEVELS + EXTRA + ("grouped",)


def check_plan():
    assert sha256_file(PLAN) == PRE and sha256_file(LOCK) == DIGEST


def selected(parts, reps):
    """Assemble every signed bound from its component seed/source strata."""
    keep = [p for p in parts if p["rep"] in reps]
    assert {p["rep"] for p in keep} in (set(), set(reps))
    observed = {}
    for k, code in (("positive", "110110"), ("reverse", "101101")):
        observed[k] = sum(p["observed"].get(code, 0) for p in keep)
    observed["net"] = observed["positive"] - observed["reverse"]
    observed["both"] = sum(n for p in keep for x, n in p["observed"].items() if x[0] == x[3] == "1")
    result = {}
    for key in KEYS:
        sets = [p["by_group"]["bounds"] if key == "grouped" else p["bounds"][key] for p in keep]
        result[key] = {}
        for k in ("positive", "net"):
            result[key][k] = [sum(x[k][i] for x in sets) for i in (0, 1)]
            assert result[key][k][0] <= observed[k] <= result[key][k][1]
    return dict(total=sum(p["n"] for p in keep), observed=observed, bounds=result)


def check_card(card, n):
    full = selected(card["parts"], range(1, n + 1))
    assert full["observed"] == card["observed"] and full["bounds"] == card["bounds"]
    assert full["total"] == n * card["conflict"]
    if card["conflict"] == 0:
        assert not card["parts"] and card["first_positive"] is None
        return 0
    for p in card["parts"]:
        assert 1 <= p["rep"] <= n
        for k in ("triples", *EXTRA):
            assert from_counts(p["observed"], k) == p["bounds"][k]
    return validate_card(card)


def construct(cluster, labels, feasible, writers, n):
    sample = joint([writers[k] for k in ARMS[:2]], labels, feasible)
    assert sample["positive"].shape == (n, len(cluster))
    if np.all(labels[0] == labels[1]):
        return dict(
            n=len(cluster) * n,
            conflict=0,
            parts=[],
            first_positive=None,
            **{k: v for k, v in selected([], []).items() if k != "total"},
        )
    return summarize(cluster, labels, writers, sample)


def task_fields(task):
    return ("pass", "strict", "replay") if task == "apps" else ("success", "strict")


def build(task, reader, n):
    check_plan()
    assert n in (1, 3) and reader in MODELS and task in TASKS
    choices = PY_PAIR if task == "apps" else PAIR
    reps = range(1, n + 1)
    p = bank(task)
    cache, meta = {}, {}
    for arm, rep in product(ARMS[:2], reps):
        cache[arm, rep], meta[f"{arm}_{rep}"] = fetch(task, reader, arm, rep, p, False)
    unique, outputs, collapsed = {}, {}, {}
    for field, left in product(task_fields(task), choices[:2]):
        pair = (left, choices[2])
        labels = np.array([[r[field] for r in p.by_model[m]] for m in pair], int)
        feasible = np.stack([p.signal[m] for m in pair])
        histories = {
            a: Writer.stack([assemble(cache[a, rep], p, pair, field) for rep in reps]) for a in ARMS[:2]
        }
        signature = hx(
            [labels.tolist()]
            + [x.tolist() for a in ARMS[:2] for x in (histories[a].solo, histories[a].assisted)]
        )
        if signature not in unique:
            card = construct(p.cluster, labels, feasible, histories, n)
            assert card["n"] == n * len(p.rows)
            check_card(card, n)
            unique[signature] = card
        else:
            card = unique[signature]
        name = field + ("_orig" if left == choices[0] else "_upg")
        outputs[name] = signature
        collapsed[name] = selected(card["parts"], reps)
        if n == 3:
            collapsed[name + "_later"] = selected(card["parts"], [2, 3])
        print(task, reader, name, card["observed"], "SS", card["bounds"]["SS"]["net"], flush=True)
    record = dict(
        task=task,
        reader=reader,
        n=n,
        plan=PRE,
        writers=DIGEST,
        proofs=meta,
        bank=p.hashes,
        rows=len(p.rows),
        sources=choices,
        results=outputs,
        tables=unique,
        summary=collapsed,
    )
    save_json(OUT / f"{task}_{reader}_{n}s.json", record, overwrite=True)
    return record


def counts(rows):
    out = {}
    for k in KEYS:
        bounds = [row["bounds"][k]["net"] for row in rows]
        # A zero-conflict panel has only the zero count, width defined to be zero.
        widths = [
            100 * (hi - lo) / max(row["total"], 1) for (lo, hi), row in zip(bounds, rows, strict=True)
        ]
        out[k] = dict(signs=sum(lo > 0 for lo, _ in bounds), width_pp=sum(widths) / len(rows))
    top = max(out[k]["signs"] for k in EXTRA if k != "SS")
    return dict(
        measures=out,
        added=out["SS"]["signs"] - out["triples"]["signs"],
        strongest_other=top,
        strict_win=out["SS"]["signs"] > top,
    )


def combine():
    check_plan()
    panels, paths = {}, {}
    verified = 0
    for task, reader in product(TASKS, MODELS):
        tag = f"{task}_{reader}"
        path = OUT / (tag + "_3s.json")
        rec = load_json(path)
        assert (rec["task"], rec["reader"], rec["n"], rec["plan"], rec["writers"]) == (
            task,
            reader,
            3,
            PRE,
            DIGEST,
        )
        assert rec["sources"] == list(PY_PAIR if task == "apps" else PAIR)
        assert set(rec["results"]) == {
            f + "_" + l for f, l in product(task_fields(task), ("orig", "upg"))
        }
        assert set(rec["results"].values()) == set(rec["tables"])
        paths[tag] = sha256_file(path)
        for card in rec["tables"].values():
            assert card["n"] == rec["rows"] * 3
            verified += check_card(card, 3)
        for key, signature in rec["results"].items():
            c = rec["tables"][signature]
            assert selected(c["parts"], (1, 2, 3)) == rec["summary"][key]
            assert selected(c["parts"], (2, 3)) == rec["summary"][key + "_later"]
        panels[tag] = rec["summary"]
    summary = {}
    for grade, line, subset in product(
        ("primary", "strict", "replay"), ("orig", "upg"), ("", "_later")
    ):
        rows = []
        for task, r in product(TASKS, MODELS):
            f = task_fields(task)[0] if grade == "primary" else grade
            if f in task_fields(task):
                rows.append(panels[f"{task}_{r}"][f + "_" + line + subset])
        summary[grade + "_" + line + subset] = dict(n=len(rows), **counts(rows))
    print("Primary", summary["primary_orig"], "verified endpoints", verified)
    save_json(
        OUT / "decision.json",
        dict(
            plan=PRE,
            sources=paths,
            verified=verified,
            primary="primary_orig",
            panels=panels,
            decision=summary,
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("task", choices=(*TASKS, "combine"))
    q.add_argument("reader", choices=MODELS, nargs="?")
    q.add_argument("--n", choices=(1, 3), type=int, default=3)
    opts = q.parse_args()
    if opts.task == "combine":
        assert opts.reader is None and opts.n == 3
        combine()
    else:
        build(**vars(opts))
