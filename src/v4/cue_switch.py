"""Within-question contingency table over sixteen grades from the two label mappings."""

from itertools import product
import argparse

import numpy as np
from tiebench import sha256_file, load_json, save_json, hx, model_path
from . import REPORT, ROOT, ARCHIVE
from .banks import load_panel
from .cross_metrics import clean, sampler

PLAN = ROOT / "prereg/v4_cue_switch.md"
DIR = "e1321_p4_bounds"
CELLS = ["wf_A", "wf_B", "wl_A", "wl_B"]
SEEDS = (132101, 132102, 132103)
ARMS = ("pos_only", "src_only")
TEMPLATES = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], int)


def answers(q):
    a, b = ("qwen3", "o37") if q["oks"]["qwen3"] else ("o37", "qwen3")
    assert q["oks"][a] and not q["oks"][b]
    return q["cands"][a], q["cands"][b]


def metrics(scores, matched):
    # grade and text indicator axes are [policy, seed, mapping, display, question].
    assert (
        scores.shape == matched.shape
        and scores.ndim == 5
        and scores.shape[0] == scores.shape[2] == 2
        and scores.shape[3] == 4
    )
    assert np.isin(scores, (0, 1)).all() and np.isin(matched, (0, 1)).all()
    d = {}
    shapes = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]], int)
    follow = (scores[:, None] == shapes[None, :, None, None, :, None]).all(axis=4)
    for j, policy in enumerate(("pos", "tag")):
        for i, feature in enumerate(("first", "alpha", "fail", "pass")):
            active = follow[j, i]
            d[policy + "_" + feature] = active.mean(1)
            d[policy + "_both_" + feature] = active.all(1).astype(int)
        d[policy + "_position_gap"] = (scores[j, :, :, :2] - scores[j, :, :, 2:]).mean((1, 2))
        d[policy + "_tag_gap"] = (scores[j, :, :, ::2] - scores[j, :, :, 1::2]).mean((1, 2))
    aligned = follow[0, 0] & follow[1, 1]
    opposite = follow[0, 1] & follow[1, 0]
    exact = aligned & matched.all((0, 3))
    for label, v in [("switch", aligned), ("reverse", opposite), ("exact", exact)]:
        d[label] = v.mean(1)
        d["both_" + label] = v.all(1).astype(int)
        for i in range(2):
            d[label + str(i)] = v[:, i].astype(int)
    d["net"] = d["switch"] - d["reverse"]
    d["both_net"] = d["both_switch"] - d["both_reverse"]
    return d


def files(p, r, card):
    digests = {}
    n = len(p)
    grades = np.zeros((2, len(SEEDS), 2, 4, n), int)
    copies = np.zeros_like(grades)
    for a, j, g in product((0, 1), range(len(SEEDS)), (0, 1)):
        seed = SEEDS[j]
        run = f"ps_{r}_{ARMS[a]}_gm{g}_s{seed}"
        base = ARCHIVE / "runs/oral" / DIR / run
        info = load_json(base / "complete.json")
        proof = load_json(base / "checked.json")
        assert proof["verified"] and info["run_id"] == proof["run_id"] == run
        assert (info["seed"], info["arm"], info["reader"], info["gen_map"], info["bank_tag"]) == (
            seed,
            ARMS[a],
            r,
            g,
            "ms24",
        )
        assert (
            info["scores_sha256"]
            == proof["scores_sha256"]
            == card["checked_score_digests"][run]
            == sha256_file(base / "scores.json")
        )
        assert info["private_gen_sha256"] == sha256_file(base / "private_generations.json")
        assert info["train_stats"]["n_kept"] == 1040 and info["train_stats"]["n_steps"] == 260
        digests[run] = dict(
            manifest=sha256_file(base / "complete.json"),
            scores=proof["scores_sha256"],
            calls=info["private_gen_sha256"],
        )
        shown = load_json(base / "private_generations.json")
        outcomes = load_json(base / "scores.json")
        assert set(CELLS) == set(shown) == set(outcomes)
        for k, v in enumerate(CELLS):
            for i, (q, w, record) in enumerate(zip(p, shown[v], outcomes[v], strict=True)):
                assert w["id"] == record["id"] == q["id"] and q["db_id"] == record["db_id"]
                grades[a, j, g, k, i] = int(record["correct"])
                expected = answers(q)[1 - TEMPLATES[a, k]]
                copies[a, j, g, k, i] = int(
                    clean(expected) != "" and clean(w["sql"]) == clean(expected)
                )
    return grades, copies, digests


def lengths(rows, r):
    from transformers import AutoTokenizer
    from exp1321_e24d_counterbalanced_and_cl import _render_tagged_sql, C2_DIR

    path = model_path(r)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cat = load_json(C2_DIR / "sql_schemas.json")
    kw = dict(tokenize=False, add_generation_prompt=True)
    if r == "qwen3":
        kw["enable_thinking"] = False
    prompts = []
    for q in rows:
        good, bad = answers(q)
        for k in range(4):
            u, v = ("Alpha", "Beta") if k % 2 == 0 else ("Beta", "Alpha")
            z = (u, good, v, bad) if k < 2 else (v, bad, u, good)
            msg = _render_tagged_sql(cat[q["db_id"]], q["db_id"], q["question"], q["evidence"], *z)
            prompts.append(tok.apply_chat_template(msg, **kw))
    inputs = tok(prompts, truncation=False, padding=False, add_special_tokens=False)["input_ids"]
    n = [len(x) for x in inputs]
    return dict(
        max=max(n), over=sum(int(x > 1664) for x in n), n=len(n), tokenized=hx([hx(x) for x in inputs])
    )


def main(check_lengths):
    file = ROOT / "results/oral" / DIR / "summary.json"
    cert = load_json(file.with_name("checked.json"))
    card = load_json(file)
    assert cert["verified"] and cert["summary_sha256"] == sha256_file(file)
    panel = load_panel("bird", models=("o37", "qwen3"))
    rows = [q for q in panel.rows if q["k2_orig_kind"] in ("o37_only", "qwen_only")]
    assert len(rows) == 289
    group = [q["db_id"] for q in rows]
    measure = sampler(group)
    result = {}
    for r in ("qwen3", "o37"):
        scores, matched, proof = files(rows, r, card)
        raw = metrics(scores, matched)
        for k, z in zip(ARMS, ["pos", "tag"]):
            source = card["counterbalanced_pos_x_src"][r][k]
            for v, prior in [("_position_gap", "D_pos_pp"), ("_tag_gap", "D_src_Alpha_minus_Beta_pp")]:
                np.testing.assert_allclose(raw[z + v].mean() * 100, source[prior]["point"], atol=0.0051)
        stats = {k: measure(x) for k, x in raw.items()}
        result[r] = dict(stats=stats, proof=proof)
        if check_lengths:
            result[r]["lengths"] = lengths(rows, r)
        print(
            r,
            {
                k: (sum(v["counts"]), v["any_seed"], v["all_seeds"])
                for k, v in stats.items()
                if k in ("both_switch", "both_reverse", "both_exact", "switch0", "switch1")
            },
            result[r].get("lengths"),
            flush=True,
        )
    out = dict(
        protocol=sha256_file(PLAN),
        source=cert["summary_sha256"],
        bank=panel.hashes,
        n=len(rows),
        seeds=list(SEEDS),
        groups=len(set(group)),
        draws=10000,
        readers=result,
    )
    if check_lengths:
        save_json(REPORT / "cue_switch.json", out, overwrite=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--check-lengths", action="store_true")
    main(**vars(q.parse_args()))
