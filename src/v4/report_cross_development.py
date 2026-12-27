"""Text agreement, literal imitation and advice-free fallback on stored development calls.

Reads archived development outputs only. The same analysis code as the new
transfer study consumes canonical six-call records. No generation or regrading.
"""

import argparse
import numpy as np
from tiebench import load_json, sha256_file, save_json
from . import ROOT, REPORT, ARCHIVE
from .banks import load_panel
from .overrides import LINEUPS, HISTORIES, SETS, evidence
from .forecast import prior_run
from .cross_metrics import Writer, sampler, matching, joint, efficiency
from .writer_transitions import READERS
from .literal import PLAN as LITERAL, literal

MODELS = dict(bird=("qwen3", "ms24", "o37"), lcb=("o37", "o332", "phi14"), tab=("phi14", "gr8"))
OTHERS = dict(bird=("equal",), lcb=("equal", "logged", "redraw"), tab=())
PLAN = ROOT / "prereg/v4_crossover.md"


def texts(task, reader, arm, seed, panel):
    real = HISTORIES.get(arm, arm) if task == "tab" else arm
    if task == "lcb":
        folder = ARCHIVE / "runs/oral" / SETS[task][0] / f"lcb_in_domain_{reader}_{arm}_s{seed}__dev"
    else:
        folder = prior_run(task, reader, real, seed)[0]
    assert task == "bird" or folder.name.endswith("__dev")
    record = load_json(folder / "checked.json")
    meta = load_json(folder / "complete.json")
    assert meta["run_id"] == folder.name == record["run_id"] and record["verified"]
    assert meta["scores_sha256"] == record["scores_sha256"] == sha256_file(folder / "scores.json")
    assert meta["seed"] == seed and meta["arm"] == real
    assert meta["eval_bank_sha256"] in panel.hashes.values()
    assert task == "bird" or record["eval_split"] == meta["eval_split"] == "dev"
    path = folder / "private_generations.json"
    assert sha256_file(path) == meta["private_gen_sha256"]
    raw = load_json(path)
    profile = [r["id"] for r in panel.rows]
    if task == "lcb":
        from exp1317_e82_lcb_upgrade import extract_python_code

        fn = lambda v: extract_python_code(v["raw"])
    elif task == "tab":
        fn = lambda v: v["text"]
    else:
        fn = lambda v: v["sql"]
    mapped = {"solo": [fn(v) for v in raw["unaided"]]}
    for line in LINEUPS[task]:
        keys = ("ord_s1_first", "ord_s2_first") if task == "tab" else (line + "_s1", line + "_s2")
        for k in (*keys, "unaided"):
            assert [x["id"] for x in raw[k]] == profile
        mapped[line] = [[fn(v) for v in raw[k]] for k in keys]
    return mapped, dict(
        private=meta["private_gen_sha256"], manifest=sha256_file(folder / "complete.json")
    )


def assemble(task, reader):
    meta, grades, clusters, runs, p = evidence(task, reader, OTHERS[task])
    if p is None:
        p = load_panel(task, models=MODELS[task])
    assert (clusters == p.cluster).all()
    prior = REPORT / "overrides" / f"{task}_{reader}.json"
    source = load_json(prior)
    assert source["seeds"] == meta["seeds"] and source["n"] == meta["n"]
    assert all(meta["inputs"]["scores"][k] == v for k, v in source["inputs"]["scores"].items())
    outputs = {}
    files = {}
    for arm, r in runs.items():
        seeds = meta["seeds"][: len(r["unaided"])]
        loaded = [texts(task, reader, arm, s, p) for s in seeds]
        outputs[arm] = [x for x, _ in loaded]
        files[arm] = [x for _, x in loaded]
    panels = {}
    for j, (line, labels) in enumerate(grades.items()):
        pair = MODELS[task][j], MODELS[task][-1]
        for m, ys in zip(pair, labels):
            np.testing.assert_array_equal(ys, p.ok[m])
            field = {
                "lcb": ("code_replacement" if line == "upg" else "code_incumbent", "code_anchor"),
                "tab": ("cand_s1", "cand_s2"),
            }.get(task)
            expected = [v["cands"][m] if task == "bird" else v[field[pair.index(m)]] for v in p.rows]
            assert p.proposals[m] == expected
        writers = {}
        for arm, r in runs.items():
            eq, copy = zip(
                *[matching(g[line], [p.proposals[x] for x in pair], labels) for g in outputs[arm]]
            )
            writers[arm] = Writer(r["unaided"], r[line], np.stack(copy), np.stack(eq))
        support = [p.signal[m] for m in pair]
        sample = joint([writers["first"], writers["last"]], labels, support)
        theory = source["conditions"][line]
        for k, z in [
            ("positive", "joint_reversal"),
            ("reverse", "opposite_reversal"),
            ("both", "both_solo"),
        ]:
            assert sample[k].sum(1).tolist() == theory["counts"]["first"][z]
        if task == "lcb":
            assert sample["copies"].sum(1).tolist() == theory["counts"]["first"]["joint_exact"]
        words = [[[v["solo"], *v[line]] for v in outputs[a]] for a in ("first", "last")]
        matched = literal(sample, words, [p.proposals[x] for x in pair])
        panels[line] = (pair, writers, sample, labels, support, matched)
    return dict(**meta, receipts=files, bank=p.hashes, prior=sha256_file(prior)), p, panels


def run(task, reader, draws=10000):
    meta, p, panels = assemble(task, reader)
    measure = sampler(p.cluster, draws)
    results = {}
    for line, (pair, writers, sample, labels, support, matched) in panels.items():
        scores = lambda d: {k: measure(x) for k, x in d.items()}
        group = {a: efficiency(w) for a, w in writers.items()}
        group["pooled"] = {k: (group["first"][k] + group["last"][k]) / 2 for k in group["first"]}
        for a, card in group.items():
            for k in ("priority_first", "priority_second", "first_solver", "second_solver"):
                card["fallback_vs_" + k] = card["fallback"] - sample[k][:1]
            np.testing.assert_allclose(card["gain"] - card["loss"], card["vs_assisted"])
        center = group["pooled"]
        for arm in ("base", "equal"):
            if arm not in group:
                continue
            for i in ("assisted", "fallback", "solo"):
                center["fallback_vs_" + arm + "_" + i] = center["fallback"] - group[arm][i]
        if task == "tab":
            for kind in ("cap", "real"):
                a, b = group["logged_" + kind], group["m1_redraw_" + kind]
                a["redraw_plain"] = b["assisted"] - a["assisted"]
                a["redraw_fallback"] = b["fallback"] - a["fallback"]
        item = dict(
            pair=list(pair),
            six=scores(sample),
            literal=scores(matched),
            literal_plan=sha256_file(LITERAL),
            policies={a: scores(row) for a, row in group.items()},
        )
        if "equal" in writers:
            z = writers["equal"]
            noise = joint([z, z.rotate()], labels, support)
            item.update(noise=scores(noise), net_minus_control=measure(sample["net"] - noise["net"]))
        results[line] = item
        print(
            task,
            reader,
            line,
            "events and copying",
            {
                k: int(sample[k].sum())
                for k in ["both", "positive", "copies", "hidden_misses", "reverse"]
            },
            "averages",
            {
                k: round(center[k].mean() * 100, 3)
                for k in [
                    "solo",
                    "assisted",
                    "fallback",
                    "extra",
                    "vs_assisted",
                    "vs_solo",
                    "changed_grade",
                ]
            },
            flush=True,
        )
    path = REPORT / "cross_development" / f"{task}_{reader}.json"
    out = dict(
        **meta, protocol=sha256_file(PLAN), draws=draws, clusters=len(set(p.cluster)), results=results
    )
    save_json(path, out, overwrite=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("task", choices=MODELS)
    q.add_argument("reader", choices=READERS)
    run(**vars(q.parse_args()))
