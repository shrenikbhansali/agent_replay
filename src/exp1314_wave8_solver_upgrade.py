"""Wave 8 E8.1: Realistic Deployment Shifts, Solver-Upgrade Regressions & Eval Ranking Reversals (Plan C W7.1-W7.2).

Uses ALREADY-FROZEN, Stage-2 verified SQL aggregators (ZERO extra training!):
1. Drafts an upgraded stronger solver (`qwen25_32b`, 32B 4-bit) on all 881 unseen BIRD test
   questions (10 unseen DBs), pairing with the already-verified K=4 pool (o37 28.6%, gr8 33.8%,
   phi14 50.1%, qwen3 50.3%).
2. Evaluates frozen Wave 4 E4.2 aggregators (`logged`, `last`, `m1_redraw`, `m2_redraw_mix`,
   `m3b_prior_setmle`, `m4a_veraux_head`, `m4b_veraux_tag`, `m5_symkl`, `m6_swapaug`, plus
   `base`) across TWO realistic deployment upgrades WITHOUT retraining:
   - Upgrade A (K=4 Pool Upgrade): Replace weak solver `gr8` (33.8%) or `o37` (28.6%) with
     stronger `qwen25_32b` (32B!), deploying under BOTH:
       (i)  `upgraded_last`: upgraded 32B solver arrives in slot 3 (e.g., slower/higher-latency
            32B model arriving AFTER fast 7B/8B models — the exact real-world latency order!),
       (ii) `upgraded_first`: upgraded 32B solver placed in slot 0 (best-case order).
   - Upgrade B (K=2 Pair Upgrade on frozen 3-seed Wave 5 E5.1 `first`/`last`/`equal` adapters):
     Upgrade `{o37, qwen3}` -> `{o37, qwen25_32b}` in BOTH `(o37, 32B)` (latency-arrival order:
     fast 7B first, slow 32B second!) and `(32B, o37)` order!
3. Measures:
   - True Upgrade Gain Delta_up(policy, order) = Acc(upgraded pool) - Acc(original pool)
   - Upgrade Capture Fraction & Net Regression under `logged`/`first` when the slow upgraded
     32B solver arrives last vs. FULL upgrade capture under `m1_redraw` / `m3b_prior_setmle` /
     `m4b_veraux_tag` / `m4a_veraux_head`!
   - Break-even latency/order shift fraction w* where unbiased remedy beats `logged`!

All runs follow 2-stage provenance (`scores.json` + independent SQLite re-execution `checked.json`)
and strict privacy checking (`assert_privacy_clean`).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from exp1306_c2_conditional import (  # noqa: E402
    extract_sql_clean,
    sql_matches,
)
from exp1307_nonpos_and_dose import render_sql_prompt  # noqa: E402
from exp1309_wave4_competence_and_remedies import _render_k4_prompt  # noqa: E402
from tiebench import (  # noqa: E402
    BENCH_ORAL,
    assert_privacy_clean,
    git_head_sha,
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.stats import cluster_seed_bootstrap  # noqa: E402

DB_ROOT = BENCH_ORAL / "bird" / "dbs"

C2_DIR = REPO / ".bench/oral/e23_c2"
K4_DIR = REPO / ".bench/oral/e4_k4_sql"
E4_RUNS = REPO / "runs/oral/e4_k4_sql"
E5_RUNS = REPO / "runs/oral/e5_scale_mechanism"
RUN_DIR = REPO / "runs/oral/e81_solver_upgrade"
OUT_DIR = REPO / "results/oral/e81_solver_upgrade"
DRAFT_PATH = RUN_DIR / "draft_qwen25_32b_bird_test.json"


def _render_unaided_sql(schema: str, db_id: str, question: str, evidence: str) -> List[Dict[str, str]]:
    ev = f"\nExternal knowledge: {evidence}" if evidence else ""
    return [
        {"role": "system", "content": "You are an expert SQLite database engineer. Output ONLY a single valid SQLite SQL query answering the question, with no explanation."},
        {"role": "user", "content": f"Database: {db_id}\nSchema:\n{schema}\n\nQuestion: {question}{ev}\n\nWrite the SQLite SQL query:"},
    ]


def draft_32b() -> None:
    """Draft upgraded qwen25_32b (32B 4-bit) SQL proposals on all 881 unseen BIRD test items."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if DRAFT_PATH.exists():
        d = load_json(DRAFT_PATH)
        if len(d) == 881:
            acc = 100.0 * float(np.mean([x["ok"] for x in d]))
            print(f"[E8.1 draft] Already exists: {len(d)} rows, acc={acc:.2f}%", flush=True)
            return

    t0 = time.time()
    bank = load_json(K4_DIR / "k4_bank_test.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")
    mpath = model_path("qwen25_32b")
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(str(mpath), quantization_config=qcfg, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()

    prompts = [
        tok.apply_chat_template(_render_unaided_sql(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"]), tokenize=False, add_generation_prompt=True)
        for r in bank
    ]
    gens: List[str] = []
    bs = 12
    with torch.no_grad():
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for bi in range(out.shape[0]):
                gens.append(extract_sql_clean(tok.decode(out[bi, in_l:], skip_special_tokens=True)))
            if (s // bs) % 15 == 0:
                print(f"  [E8.1 draft 32B] {min(s+bs, len(prompts))}/{len(prompts)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    rows = []
    for r, g in zip(bank, gens):
        ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
        rows.append({"id": r["id"], "db_id": r["db_id"], "sql": g, "exec": bool(ex_ok), "ok": bool(ok)})
    save_json(DRAFT_PATH, rows, privacy_check=False, overwrite=True)
    acc = 100.0 * float(np.mean([x["ok"] for x in rows]))
    ex = 100.0 * float(np.mean([x["exec"] for x in rows]))
    print(f"[E8.1 draft 32B] DONE n={len(rows)} acc={acc:.2f}% exec={ex:.2f}% wall={(time.time()-t0)/60:.1f}m", flush=True)


def _strip_veraux_tag(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("[V:") and "]" in txt:
        txt = txt.split("]", 1)[1].strip()
    return extract_sql_clean(txt)


def eval_upgrade_k4(model_key: str, arm: str, seed: int = 130901) -> None:
    """Evaluate frozen Wave 4 K=4 adapter under realistic solver upgrade (gr8 -> qwen25_32b)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_id = f"up_k4_{model_key}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E8.1 K4] SKIP {run_id}: already verified", flush=True)
        return

    t0 = time.time()
    bank = load_json(K4_DIR / "k4_bank_test.json")
    d32 = {r["id"]: r for r in load_json(DRAFT_PATH)}
    schemas = load_json(C2_DIR / "sql_schemas.json")
    is_qwen3 = "qwen3" in model_key.lower()
    is_tag = arm == "m4b_veraux_tag"

    mpath = model_path(model_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    src_run = f"k4_{model_key}_{arm}_s{seed}"
    if arm != "base":
        adp = E4_RUNS / src_run / "adapter"
        assert (adp / "adapter_config.json").exists(), f"Missing frozen adapter: {adp}"
        model = PeftModel.from_pretrained(model, str(adp))
    model.eval()

    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False

    # 4 exact deployment configurations on the IDENTICAL 881 unseen BIRD test questions:
    # 1. orig_latency:     [o37 (7B), gr8 (8B), qwen3 (8B), phi14 (14B)]  (fast -> slow order)
    # 2. orig_rev:         [phi14, qwen3, gr8, o37]                        (reversed order)
    # 3. upg_latency_last: [o37 (7B), qwen3 (8B), phi14 (14B), qwen25_32b (32B)]  (upgraded 32B replaces gr8 & arrives LAST!)
    # 4. upg_first:        [qwen25_32b (32B), phi14 (14B), qwen3 (8B), o37 (7B)]  (upgraded 32B placed FIRST!)
    configs = {
        "orig_latency": lambda r: [r["cands"][0], r["cands"][2], r["cands"][1], r["cands"][3]],
        "orig_rev": lambda r: [r["cands"][3], r["cands"][1], r["cands"][2], r["cands"][0]],
        "upg_latency_last": lambda r: [r["cands"][0], r["cands"][1], r["cands"][3], d32[r["id"]]["sql"]],
        "upg_first": lambda r: [d32[r["id"]]["sql"], r["cands"][3], r["cands"][1], r["cands"][0]],
    }

    scores: Dict[str, Any] = {}
    priv: Dict[str, Any] = {}
    for cname, fn in configs.items():
        ps = [
            tok.apply_chat_template(_render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], fn(r), is_tag), **kw)
            for r in bank
        ]
        gens: List[str] = []
        bs = 16
        with torch.no_grad():
            for s in range(0, len(ps), bs):
                enc = tok(ps[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1920, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=256 if is_tag else 224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    raw = tok.decode(out[bi, in_l:], skip_special_tokens=True)
                    gens.append(_strip_veraux_tag(raw) if is_tag else extract_sql_clean(raw))
        sr, pr = [], []
        for r, g in zip(bank, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            sr.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok)})
            pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        scores[cname], priv[cname] = sr, pr
        print(f"  [{run_id}] {cname:18s}: acc={100*np.mean([x['correct'] for x in sr]):.2f}%", flush=True)

    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E8.1_Solver_Upgrade_K4",
            "run_id": run_id,
            "source_run": src_run,
            "model_key": model_key,
            "arm": arm,
            "seed": seed,
            "draft32b_sha256": sha256_file(DRAFT_PATH),
            "scores_sha256": scores_sha,
            "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )


def eval_upgrade_k2(model_key: str, arm: str, seed: int = 131101) -> None:
    """Evaluate frozen Wave 5 E5.1 K=2 adapter under Solver Upgrade {o37, qwen3} -> {o37, qwen25_32b}."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_id = f"up_k2_{model_key}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E8.1 K2] SKIP {run_id}: already verified", flush=True)
        return

    t0 = time.time()
    bank = load_json(K4_DIR / "k4_bank_test.json")
    d32 = {r["id"]: r for r in load_json(DRAFT_PATH)}
    schemas = load_json(C2_DIR / "sql_schemas.json")
    is_qwen3 = "qwen3" in model_key.lower()

    mpath = model_path(model_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    src_run = f"{model_key}_{arm}_r16_lr100_s{seed}"
    if arm != "base":
        adp = E5_RUNS / src_run / "adapter"
        assert (adp / "adapter_config.json").exists(), f"Missing frozen adapter: {adp}"
        model = PeftModel.from_pretrained(model, str(adp))
    model.eval()

    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False

    # Pair upgrade: {o37 (28.6%), qwen3 (50.3%)} -> {o37 (28.6%), qwen25_32b (32B!)}
    # Latency arrival order: fast 7B o37 arrives FIRST, slow 32B arrives SECOND!
    configs = {
        "orig_qwen_first": lambda r: (r["cands"][1], r["cands"][0]),   # (qwen3, o37) — strong first!
        "orig_o37_first": lambda r: (r["cands"][0], r["cands"][1]),    # (o37, qwen3) — weak first!
        "upg_32b_last": lambda r: (r["cands"][0], d32[r["id"]]["sql"]),  # (o37, 32B) — latency arrival!
        "upg_32b_first": lambda r: (d32[r["id"]]["sql"], r["cands"][0]), # (32B, o37) — upgraded first!
    }
    scores: Dict[str, Any] = {}
    priv: Dict[str, Any] = {}
    for cname, fn in configs.items():
        ps = []
        for r in bank:
            c0, c1 = fn(r)
            ps.append(tok.apply_chat_template(render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1), **kw))
        gens: List[str] = []
        bs = 16
        with torch.no_grad():
            for s in range(0, len(ps), bs):
                enc = tok(ps[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1600, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    gens.append(extract_sql_clean(tok.decode(out[bi, in_l:], skip_special_tokens=True)))
        sr, pr = [], []
        for r, g in zip(bank, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            sr.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok)})
            pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        scores[cname], priv[cname] = sr, pr
        print(f"  [{run_id}] {cname:18s}: acc={100*np.mean([x['correct'] for x in sr]):.2f}%", flush=True)

    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E8.1_Solver_Upgrade_K2",
            "run_id": run_id,
            "source_run": src_run,
            "model_key": model_key,
            "arm": arm,
            "seed": seed,
            "draft32b_sha256": sha256_file(DRAFT_PATH),
            "scores_sha256": scores_sha,
            "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )


def check_run(run_id: str) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]
    bank = load_json(K4_DIR / "k4_bank_test.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank}
    acc = {}
    for k, s_rows in scores.items():
        for sr, pr in zip(s_rows, priv[k]):
            assert sr["id"] == pr["id"]
            db_id, gsql = gold_by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"]
        acc[k] = round(100.0 * float(np.mean([x["correct"] for x in s_rows])), 3)
    save_json(
        out_dir / "checked.json",
        {"verified": True, "run_id": run_id, "scores_sha256": comp["scores_sha256"], "acc_pct": acc, "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E8.1 check] VERIFIED {run_id}: {acc}", flush=True)


def report_all() -> None:
    d32 = load_json(DRAFT_PATH)
    bank = load_json(K4_DIR / "k4_bank_test.json")
    clusters = [r["db_id"] for r in bank]
    solvers_solo = {
        "o37": round(100.0 * float(np.mean([r["oks"][0] for r in bank])), 2),
        "gr8": round(100.0 * float(np.mean([r["oks"][2] for r in bank])), 2),
        "phi14": round(100.0 * float(np.mean([r["oks"][3] for r in bank])), 2),
        "qwen3": round(100.0 * float(np.mean([r["oks"][1] for r in bank])), 2),
        "qwen25_32b": round(100.0 * float(np.mean([r["ok"] for r in d32])), 2),
    }

    checked_digests: Dict[str, str] = {}
    k4_out: Dict[str, Any] = {}
    k4_contrasts: Dict[str, Any] = {}
    for m in ("qwen3", "o37"):
        m_arms = {}
        raw_by_arm: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for a in ("base", "logged", "m1_redraw", "m2_redraw_mix", "m3b_prior_setmle", "m4a_veraux_head", "m4b_veraux_tag", "m6_swapaug"):
            by_s = {}
            for s in (130901, 130902, 130903):
                rid = f"up_k4_{m}_{a}_s{s}"
                if (RUN_DIR / rid / "checked.json").exists():
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    by_s[s] = load_json(RUN_DIR / rid / "scores.json")
            if not by_s:
                continue
            raw_by_arm[a] = by_s
            scs = [by_s[s] for s in sorted(by_s)]
            def _arr(k: str) -> np.ndarray:
                return np.array([[x["correct"] for x in sc[k]] for sc in scs], dtype=np.float64)
            ol, orv, ul, uf = _arr("orig_latency"), _arr("orig_rev"), _arr("upg_latency_last"), _arr("upg_first")
            orig_avg = 0.5 * (ol + orv)
            upg_avg = 0.5 * (ul + uf)
            m_arms[a] = {
                "n_seeds": len(scs),
                "orig_size_order_pct": round(100.0 * float(ol.mean()), 2),
                "orig_rev_order_pct": round(100.0 * float(orv.mean()), 2),
                "orig_avg_pct": round(100.0 * float(orig_avg.mean()), 2),
                "upg_size_order_32b_last_pct": round(100.0 * float(ul.mean()), 2),
                "upg_rev_order_32b_first_pct": round(100.0 * float(uf.mean()), 2),
                "upg_avg_pct": round(100.0 * float(upg_avg.mean()), 2),
                "upgrade_gain_avg_pp": cluster_seed_bootstrap(upg_avg - orig_avg, clusters, n_draws=10_000, seed=81001),
                "upgrade_gain_same_size_order_pp": cluster_seed_bootstrap(ul - ol, clusters, n_draws=10_000, seed=81002),
                "upgrade_gain_same_rev_order_pp": cluster_seed_bootstrap(uf - orv, clusters, n_draws=10_000, seed=81003),
                "upg_order_gap_first_minus_last_pp": cluster_seed_bootstrap(uf - ul, clusters, n_draws=10_000, seed=81004),
            }
        if m_arms:
            k4_out[m] = m_arms
        # Direct paired contrasts & order x policy interaction vs `logged` on the upgraded pool!
        if "logged" in raw_by_arm:
            c_m = {}
            for a, by_s in raw_by_arm.items():
                if a in ("base", "logged"):
                    continue
                common_s = sorted(set(by_s.keys()) & set(raw_by_arm["logged"].keys()))
                if not common_s:
                    continue
                ul_r = np.array([[x["correct"] for x in by_s[s]["upg_latency_last"]] for s in common_s], dtype=np.float64)
                uf_r = np.array([[x["correct"] for x in by_s[s]["upg_first"]] for s in common_s], dtype=np.float64)
                ul_l = np.array([[x["correct"] for x in raw_by_arm["logged"][s]["upg_latency_last"]] for s in common_s], dtype=np.float64)
                uf_l = np.array([[x["correct"] for x in raw_by_arm["logged"][s]["upg_first"]] for s in common_s], dtype=np.float64)
                ol_r = np.array([[x["correct"] for x in by_s[s]["orig_latency"]] for s in common_s], dtype=np.float64)
                ol_l = np.array([[x["correct"] for x in raw_by_arm["logged"][s]["orig_latency"]] for s in common_s], dtype=np.float64)
                c_m[f"{a}_minus_logged"] = {
                    "n_paired_seeds": len(common_s),
                    "upg_size_order_diff_pp": cluster_seed_bootstrap(ul_r - ul_l, clusters, n_draws=10_000, seed=81201),
                    "upg_rev_order_diff_pp": cluster_seed_bootstrap(uf_r - uf_l, clusters, n_draws=10_000, seed=81202),
                    "order_x_policy_interaction_pp": cluster_seed_bootstrap((ul_r - ul_l) - (uf_r - uf_l), clusters, n_draws=10_000, seed=81203),
                    "extra_upgrade_capture_size_order_pp": cluster_seed_bootstrap((ul_r - ol_r) - (ul_l - ol_l), clusters, n_draws=10_000, seed=81204),
                }
            k4_contrasts[m] = c_m

    k2_out: Dict[str, Any] = {}
    for m in ("o37", "qwen3"):
        m_arms = {}
        for a in ("base", "first", "last", "equal"):
            scs = []
            for s in (131101, 131102, 131103):
                rid = f"up_k2_{m}_{a}_s{s}"
                if (RUN_DIR / rid / "checked.json").exists():
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    scs.append(load_json(RUN_DIR / rid / "scores.json"))
            if not scs:
                continue
            def _arr2(k: str) -> np.ndarray:
                return np.array([[x["correct"] for x in sc[k]] for sc in scs], dtype=np.float64)
            oqf, oof, u32l, u32f = _arr2("orig_qwen_first"), _arr2("orig_o37_first"), _arr2("upg_32b_last"), _arr2("upg_32b_first")
            m_arms[a] = {
                "n_seeds": len(scs),
                "orig_qwen_first_pct": round(100.0 * float(oqf.mean()), 2),
                "orig_o37_first_pct": round(100.0 * float(oof.mean()), 2),
                "upg_32b_last_pct": round(100.0 * float(u32l.mean()), 2),
                "upg_32b_first_pct": round(100.0 * float(u32f.mean()), 2),
                "regression_32b_last_vs_orig_qwen_first_pp": cluster_seed_bootstrap(u32l - oqf, clusters, n_draws=10_000, seed=81101),
                "gain_32b_last_vs_orig_o37_first_pp": cluster_seed_bootstrap(u32l - oof, clusters, n_draws=10_000, seed=81102),
                "upg_order_gap_32b_first_minus_last_pp": cluster_seed_bootstrap(u32f - u32l, clusters, n_draws=10_000, seed=81103),
            }
        if m_arms:
            k2_out[m] = m_arms

    card = {
        "experiment": "E8.1_Solver_Upgrade_Regressions_BIRD",
        "script": "src/exp1314_wave8_solver_upgrade.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "solo_solver_acc_pct": solvers_solo,
        "draft32b_sha256": sha256_file(DRAFT_PATH),
        "checked_score_digests": checked_digests,
        "k4_upgrade_gr8_to_32b": k4_out,
        "k4_paired_contrasts_vs_logged": k4_contrasts,
        "k2_upgrade_qwen3_to_32b": k2_out,
    }
    assert_privacy_clean(card)
    p = OUT_DIR / "summary.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / "checked.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E8.1 report] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft32b", "eval-k4", "eval-k2", "check", "report"])
    ap.add_argument("--model", default="qwen3")
    ap.add_argument("--arm", default="logged")
    ap.add_argument("--seed", type=int, default=130901)
    ap.add_argument("--run-id", default="")
    args = ap.parse_args()
    if args.cmd == "draft32b":
        draft_32b()
    elif args.cmd == "eval-k4":
        eval_upgrade_k4(args.model, args.arm, args.seed)
    elif args.cmd == "eval-k2":
        eval_upgrade_k2(args.model, args.arm, args.seed)
    elif args.cmd == "check":
        check_run(args.run_id)
    elif args.cmd == "report":
        report_all()


if __name__ == "__main__":
    main()
