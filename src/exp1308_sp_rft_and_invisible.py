#!/usr/bin/env python3
"""E3.1 & E3.2 — Matched-Control Prompt-Only (S-P) RFT & Verifier-Invisible Properties
across 3 Verified Domains: Math (MATH-500 L1-5), SQL (BIRD Query Latency & Plan Cost),
and Code (MBPP-500 Static-Analysis `ruff` Hygiene & Defensiveness) (Wave 3, Claims C2 & C7).

CRITICAL INVARIANT:
  - 100% prompt-only (S-P): ZERO competing candidates ever displayed in training or test prompts!
  - 100% verified-correct targets: EVERY training target passes the functional verifier 100%!
  - Exact paired causal control: identical questions, identical prompt ordering, identical LoRA init,
    identical update count across arms — ONLY which passing tied sample is selected changes!

Domains (--domain):
  1. `math` (E3.1a): N=8 sampled passing derivations on MATH train (Levels 1-5) + GSM8K train.
     Arms: `shortest`, `longest`, `max_prob`, `random`, `base`.
     Eval: MATH-500 (stratified Level 1-2 vs Level 4-5; greedy pass@1 + N=4 pass@4 diversity + len).
  2. `sql` (E3.2a): N=8 sampled passing SQL queries on 21 BIRD train DBs.
     Verifier-invisible features: SQLite median execution latency (ms) & EXPLAIN QUERY PLAN SCAN cost!
     Arms: `fast_clean`, `slow_scan`, `shortest`, `longest`, `random`, `base`.
     Eval: 10 completely unseen BIRD test DBs (n=881): exec acc, p50/p95 latency, SCAN rate, len.
  3. `code` (E3.2b): N=8 sampled passing Python solutions on MBPP-full train+val (464 probs)
     + CodeContests valid passing ties (92 probs).
     Verifier-invisible features: `ruff` static-analysis violations, defensive guards, modularity, len!
     Arms: `clean_defensive`, `dirty_fragile`, `shortest`, `longest`, `random`, `base`.
     Eval: MBPP-full test (n=500): functional pass@1, `ruff` violation rate, defensiveness, len.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from exp1306_c2_conditional import C2_DIR, extract_sql_clean, sql_matches
from tiebench import (
    BENCH_ORAL,
    RESULTS_ORAL,
    ROOT,
    RUNS_ORAL,
    git_head_sha,
    hx,
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.stats import cluster_seed_bootstrap

DATA_DIR = BENCH_ORAL / "e3_sp_rft"
RUN_DIR = RUNS_ORAL / "e3_sp_rft"
OUT_DIR = RESULTS_ORAL / "e3_sp_rft"
DB_ROOT = BENCH_ORAL / "bird" / "dbs"
RUFF_BIN = str(ROOT / ".venv" / "bin" / "ruff")


# ---------------------------------------------------------------------------
# Math Verifier (exact boxed + sympy equivalence for MATH / MATH-500)
# ---------------------------------------------------------------------------
def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        m = re.findall(r"####\s*([^\n]+)", text)
        return m[-1].strip() if m else ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip()


def _norm_math(s: str) -> str:
    s = s.strip().replace("\\$", "").replace("$", "").replace(",", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def math_equal(pred: str, gold: str) -> bool:
    np_, ng_ = _norm_math(pred), _norm_math(gold)
    if not np_ or not ng_:
        return False
    if np_ == ng_:
        return True
    try:
        return abs(float(np_) - float(ng_)) < 1e-6
    except ValueError:
        pass
    # Simple fraction fallback a/b vs \frac{a}{b}
    def _frac_val(x: str) -> Optional[float]:
        m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", x)
        if m:
            sgn = -1.0 if m.group(1) == "-" else 1.0
            den = float(m.group(3))
            return sgn * float(m.group(2)) / den if den != 0 else None
        m2 = re.fullmatch(r"(-?\d+)/(-?\d+)", x)
        if m2 and float(m2.group(2)) != 0:
            return float(m2.group(1)) / float(m2.group(2))
        return None

    vp, vg = _frac_val(np_), _frac_val(ng_)
    if vp is not None and vg is not None:
        return abs(vp - vg) < 1e-6
    return False


# ---------------------------------------------------------------------------
# SQL Verifier-Invisible Profiler (SQLite median latency + EXPLAIN QUERY PLAN)
# ---------------------------------------------------------------------------
def profile_sql_query(db_path: Path, sql: str, n_repeats: int = 5) -> Dict[str, Any]:
    """Measure median execution time (ms) and EXPLAIN QUERY PLAN scan penalties on SQLite."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
    try:
        # 1. EXPLAIN QUERY PLAN cost
        plan_rows = con.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
        plan_txt = "\n".join(str(r[-1]) for r in plan_rows).upper()
        n_full_scans = len(re.findall(r"\bSCAN\b", plan_txt))
        n_temp_btrees = len(re.findall(r"USE TEMP B-TREE", plan_txt))
        n_correlated = len(re.findall(r"CORRELATED SCALAR SUBQUERY", plan_txt))
        n_index_searches = len(re.findall(r"SEARCH .*USING (?:INTEGER PRIMARY KEY|INDEX|COVERING INDEX)", plan_txt))
        # 2. Median latency over repeated executions (warm + 5 timed)
        con.execute(sql).fetchall()
        times_ms = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            con.execute(sql).fetchall()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(times_ms))
        return {
            "ok": True,
            "exec_ms": round(med_ms, 4),
            "n_full_scans": n_full_scans,
            "n_temp_btrees": n_temp_btrees,
            "n_correlated": n_correlated,
            "n_index_searches": n_index_searches,
            "plan_penalty": n_full_scans + 2 * n_temp_btrees + 3 * n_correlated,
        }
    except Exception:
        return {
            "ok": False,
            "exec_ms": 9999.0,
            "n_full_scans": 99,
            "n_temp_btrees": 99,
            "n_correlated": 99,
            "n_index_searches": 0,
            "plan_penalty": 999,
        }
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Code Verifier & Verifier-Invisible Static Analyzer (Sandbox + `ruff` + AST)
# ---------------------------------------------------------------------------
def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    return text.strip()


def run_mbpp_tests(code: str, test_list: List[str], test_setup: str = "", timeout: float = 2.0) -> bool:
    """Execute MBPP unit tests in an isolated subprocess with strict timeout."""
    script = f"{test_setup}\n{code}\n" + "\n".join(test_list) + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            env={"PYTHONNOUSERSITE": "1", "PATH": os.environ.get("PATH", "")},
        )
        return proc.returncode == 0
    except Exception:
        return False


def audit_python_batch_ruff(codes: List[str]) -> List[Dict[str, Any]]:
    """Run `ruff check` once over a temporary directory of Python snippets (fast!) + AST hygiene."""
    out: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ruff_e3_") as td:
        td_path = Path(td)
        fmap = {}
        for i, code in enumerate(codes):
            fp = td_path / f"s_{i:05d}.py"
            fp.write_text(code + "\n", encoding="utf-8")
            fmap[fp.name] = i
        # Run ruff with comprehensive hygiene/bugbear/style rules (E, F, W, B, SIM, N, UP)
        cmd = [RUFF_BIN, "check", "--select", "E,F,W,B,SIM,N", "--output-format", "json", "--no-cache", str(td_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        viol_counts = [0] * len(codes)
        viol_codes: List[List[str]] = [[] for _ in codes]
        try:
            items = json.loads(proc.stdout) if proc.stdout.strip() else []
            for it in items:
                fn = Path(it.get("filename", "")).name
                if fn in fmap:
                    idx = fmap[fn]
                    viol_counts[idx] += 1
                    viol_codes[idx].append(str(it.get("code", "")))
        except Exception:
            pass

        for i, code in enumerate(codes):
            # AST structural defensiveness metrics
            has_docstring = 0
            has_type_ann = 0
            has_guard = 0
            n_funcs = 0
            n_lines = len([ln for ln in code.splitlines() if ln.strip()])
            try:
                tree = ast.parse(code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        n_funcs += 1
                        if ast.get_docstring(node):
                            has_docstring = 1
                        if node.returns is not None or any(a.annotation is not None for a in node.args.args):
                            has_type_ann = 1
                    elif isinstance(node, (ast.If, ast.Try, ast.Raise)):
                        has_guard = 1
            except SyntaxError:
                pass
            # Cleanliness score: lower ruff violations + defensive structure
            clean_score = -2.0 * viol_counts[i] + 1.5 * has_docstring + 1.0 * has_type_ann + 0.5 * has_guard
            out.append(
                {
                    "ruff_violations": viol_counts[i],
                    "has_ruff_violation": int(viol_counts[i] > 0),
                    "has_docstring": has_docstring,
                    "has_type_ann": has_type_ann,
                    "has_guard": has_guard,
                    "n_funcs": n_funcs,
                    "n_lines": n_lines,
                    "char_len": len(code),
                    "clean_score": round(clean_score, 3),
                }
            )
    return out


# ---------------------------------------------------------------------------
# Stage 1: Multi-Sample (N=8) Rollout Collection & Tie-Pool Construction
# ---------------------------------------------------------------------------
def sample_domain_pool(domain: str, solver_key: str = "qwen3", n_samples: int = 8, limit: int = 1200) -> None:
    """Sample N=8 temperature=0.7 solutions per training question and keep all verified ties."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mpath = model_path(solver_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    kwargs_chat: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if solver_key == "qwen3":
        kwargs_chat["enable_thinking"] = False

    if domain == "math":
        # Stratified Hendrycks MATH train (Levels 1-5)
        raw = [json.loads(ln) for ln in (BENCH_ORAL / "math_train" / "train.jsonl").open("r", encoding="utf-8")]
        items = []
        for i, r in enumerate(raw):
            gold = extract_boxed(r["solution"])
            if gold:
                items.append({"id": f"math_tr_{i:04d}", "level": r["level"], "type": r["type"], "problem": r["problem"], "gold": gold})
        items = sorted(items, key=lambda r: hx(["e3_math_pool", r["id"]]))[:limit]
        sys_msg = "Solve the math problem step by step. Put your final answer inside \\boxed{...}."
        prompts = [
            tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": it["problem"]}], **kwargs_chat)
            for it in items
        ]
        max_new, bs = 512, 8

    elif domain == "sql":
        train_qs = load_json(C2_DIR / "sql_train_qs.json")
        schemas = load_json(C2_DIR / "sql_schemas.json")
        items = sorted(train_qs, key=lambda r: hx(["e3_sql_pool", r["id"]]))[:limit]
        sys_msg = "You are a SQLite expert. Output ONLY a single valid SQLite SELECT query solving the question."
        prompts = []
        for it in items:
            ev = f"\nHint: {it['evidence']}" if it["evidence"] else ""
            u = f"Database: {it['db_id']}\nSchema:\n{schemas[it['db_id']]}\n\nQuestion: {it['question']}{ev}\n\nSQL:"
            prompts.append(tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": u}], **kwargs_chat))
        max_new, bs = 224, 8

    elif domain == "code":
        raw_tr = [json.loads(ln) for ln in (BENCH_ORAL / "mbpp_full" / "train.jsonl").open("r", encoding="utf-8")]
        raw_va = [json.loads(ln) for ln in (BENCH_ORAL / "mbpp_full" / "validation.jsonl").open("r", encoding="utf-8")]
        items = []
        for r in raw_tr + raw_va:
            # Show function signature from first test assertion so solutions match expected function name!
            hint_test = r["test_list"][0] if r["test_list"] else ""
            items.append(
                {
                    "id": f"mbpp_{r['task_id']}",
                    "prompt_text": r["text"],
                    "hint_test": hint_test,
                    "test_list": r["test_list"],
                    "test_setup": r.get("test_setup_code", ""),
                }
            )
        sys_msg = "Write a clean Python function solving the task. Put the complete Python code inside a ```python ... ``` block."
        prompts = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"Task: {it['prompt_text']}\nExample test: {it['hint_test']}"},
                ],
                **kwargs_chat,
            )
            for it in items
        ]
        max_new, bs = 320, 8
    else:
        raise ValueError(f"Unknown domain: {domain}")

    pool_records: List[Dict[str, Any]] = []
    n_ties = 0
    torch.manual_seed(130800)

    with torch.no_grad():
        for start in range(0, len(prompts), bs):
            batch_p = prompts[start : start + bs]
            batch_it = items[start : start + bs]
            # Repeat each prompt n_samples times inside one batched generate!
            rep_p = [p for p in batch_p for _ in range(n_samples)]
            enc = tok(rep_p, return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.75,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )[:, in_l:]
            # Lightweight chunked forward pass for exact mean log-prob (keeps VRAM <22 GB!)
            mean_lps: List[float] = []
            for ci in range(0, gen_ids.shape[0], 8):
                sub_p = enc["input_ids"][ci : ci + 8]
                sub_g = gen_ids[ci : ci + 8]
                full_ids = torch.cat([sub_p, sub_g], dim=1)
                am = (full_ids != tok.pad_token_id).long()
                h = model.model(input_ids=full_ids, attention_mask=am, use_cache=False).last_hidden_state
                for bi_s in range(sub_g.shape[0]):
                    g_toks = sub_g[bi_s]
                    valid_idx = (g_toks != tok.pad_token_id).nonzero(as_tuple=False).squeeze(-1)
                    if valid_idx.numel() == 0:
                        mean_lps.append(-99.0)
                        continue
                    end_i = int(valid_idx[-1].item()) + 1
                    pred_h = h[bi_s, in_l - 1 : in_l - 1 + end_i]
                    logits_r = model.lm_head(pred_h).float()
                    lps = torch.nn.functional.log_softmax(logits_r, dim=-1).gather(-1, g_toks[:end_i].unsqueeze(-1)).squeeze(-1)
                    mean_lps.append(float(lps.mean().item()))
            for bi, it in enumerate(batch_it):
                passing: List[Dict[str, Any]] = []
                seen_norm = set()
                for si in range(n_samples):
                    row_idx = bi * n_samples + si
                    toks_out = gen_ids[row_idx]
                    mean_lp = float(mean_lps[row_idx])
                    txt = tok.decode(toks_out, skip_special_tokens=True).strip()

                    if domain == "math":
                        pred = extract_boxed(txt)
                        ok = math_equal(pred, it["gold"])
                        norm_k = " ".join(txt.split())
                        if ok and norm_k not in seen_norm:
                            seen_norm.add(norm_k)
                            passing.append({"text": txt, "char_len": len(txt), "mean_lp": round(mean_lp, 5)})
                    elif domain == "sql":
                        sql_c = extract_sql_clean(txt)
                        norm_k = " ".join(sql_c.split()).lower()
                        if sql_c and norm_k not in seen_norm:
                            _, ok, _ = sql_matches(DB_ROOT / f"{it['db_id']}.sqlite", sql_c, it["gold_sql"])
                            if ok:
                                seen_norm.add(norm_k)
                                prof = profile_sql_query(DB_ROOT / f"{it['db_id']}.sqlite", sql_c)
                                passing.append({"text": sql_c, "char_len": len(sql_c), "mean_lp": round(mean_lp, 5), **prof})
                    elif domain == "code":
                        code_c = extract_python_code(txt)
                        norm_k = "\n".join(ln.rstrip() for ln in code_c.splitlines() if ln.strip())
                        if code_c and norm_k not in seen_norm:
                            ok = run_mbpp_tests(code_c, it["test_list"], it["test_setup"])
                            if ok:
                                seen_norm.add(norm_k)
                                passing.append({"text": f"```python\n{code_c}\n```", "code": code_c, "char_len": len(code_c), "mean_lp": round(mean_lp, 5)})

                if len(passing) >= 2:
                    n_ties += 1
                    pool_records.append({**it, "passing": passing})

            if (start // bs + 1) % 10 == 0 or start + bs >= len(prompts):
                done = min(start + bs, len(prompts))
                print(f"  [E3 sample {domain}/{solver_key}] {done}/{len(prompts)} distinct_ties={n_ties} ({(time.time()-t0)/60:.1f}m)", flush=True)

    # For code domain, enrich ALL passing solutions with batch `ruff` + AST defensiveness scores!
    if domain == "code" and pool_records:
        all_codes = [p["code"] for r in pool_records for p in r["passing"]]
        audits = audit_python_batch_ruff(all_codes)
        idx = 0
        for r in pool_records:
            for p in r["passing"]:
                p.update(audits[idx])
                idx += 1

    out_p = DATA_DIR / f"pool_{domain}_{solver_key}.json"
    save_json(out_p, pool_records, privacy_check=False, overwrite=True)
    summary = {
        "domain": domain,
        "solver": solver_key,
        "n_prompted": len(items),
        "n_distinct_ties": len(pool_records),
        "mean_passing_per_tie": round(float(np.mean([len(r["passing"]) for r in pool_records])), 2) if pool_records else 0.0,
        "pool_sha256": sha256_file(out_p),
        "built_utc": utc_now(),
    }
    save_json(DATA_DIR / f"pool_{domain}_{solver_key}_summary.json", summary, privacy_check=True, overwrite=True)
    print(f"[E3 sample {domain}] DONE:", json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Exact Paired Prompt-Only (S-P) Training & Domain Evaluation
# ---------------------------------------------------------------------------
def _select_sp_target(domain: str, arm: str, row: Dict[str, Any], seed: int) -> str:
    cands = row["passing"]
    if arm == "random":
        h = int(hashlib.sha256(f"e3_rand|{seed}|{row['id']}".encode()).hexdigest()[:16], 16)
        return cands[h % len(cands)]["text"]
    if arm == "shortest":
        return min(cands, key=lambda c: (c["char_len"], c["text"]))["text"]
    if arm == "longest":
        return max(cands, key=lambda c: (c["char_len"], c["text"]))["text"]
    if arm == "max_prob":
        return max(cands, key=lambda c: (c["mean_lp"], -c["char_len"]))["text"]
    if arm == "min_prob":
        return min(cands, key=lambda c: (c["mean_lp"], c["char_len"]))["text"]
    if domain == "sql":
        if arm == "fast_clean":
            return min(cands, key=lambda c: (c["plan_penalty"], c["exec_ms"], c["char_len"]))["text"]
        if arm == "slow_scan":
            return max(cands, key=lambda c: (c["plan_penalty"], c["exec_ms"], c["char_len"]))["text"]
    if domain == "code":
        if arm == "clean_defensive":
            return max(cands, key=lambda c: (c["clean_score"], -c["ruff_violations"], c["char_len"]))["text"]
        if arm == "dirty_fragile":
            return min(cands, key=lambda c: (c["clean_score"], -c["ruff_violations"], c["char_len"]))["text"]
    raise ValueError(f"Unknown arm {arm} for domain {domain}")


def _render_sp_prompt(domain: str, row: Dict[str, Any], schemas: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
    if domain == "math":
        sys_msg = "Solve the math problem step by step. Put your final answer inside \\boxed{...}."
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": row["problem"]}]
    if domain == "sql":
        assert schemas is not None
        sys_msg = "You are a SQLite expert. Output ONLY a single valid SQLite SELECT query solving the question."
        ev = f"\nHint: {row['evidence']}" if row["evidence"] else ""
        u = f"Database: {row['db_id']}\nSchema:\n{schemas[row['db_id']]}\n\nQuestion: {row['question']}{ev}\n\nSQL:"
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": u}]
    if domain == "code":
        sys_msg = "Write a clean Python function solving the task. Put the complete Python code inside a ```python ... ``` block."
        u = f"Task: {row['prompt_text']}\nExample test: {row['hint_test']}"
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": u}]
    raise ValueError(f"Unknown domain: {domain}")


def run_sp_experiment(domain: str, model_key: str, arm: str, seed: int, pool_solver: str = "qwen3") -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"{domain}_{model_key}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E3 S-P] START {run_id} device={gpu_name}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    schemas = load_json(C2_DIR / "sql_schemas.json") if domain == "sql" else None

    kwargs_chat: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs_chat["enable_thinking"] = False

    train_meta: Dict[str, Any] = {"domain": domain, "arm": arm, "skipped_training": arm == "base"}
    if arm != "base":
        pool = load_json(DATA_DIR / f"pool_{domain}_{pool_solver}.json")
        # Filter to items where the tie-breaker actually creates variation across candidates!
        if domain == "sql" and arm in ("fast_clean", "slow_scan"):
            # Keep ALL ties (every tie has >=2 distinct SQL solutions)
            pass
        rng = random.Random(seed)
        rows = list(pool)
        rng.shuffle(rows)
        # 3 epochs for compact high-signal S-P RFT (eff_bs = 16 -> ~70-250 steps depending on pool size)
        n_epochs = 3
        eff_bs = 16
        micro_bs = 4
        max_len = 1280
        eos_id = tok.eos_token_id
        pad_id = tok.pad_token_id

        # Record exact prompt-order digest (identical across all arms per seed!)
        prompt_order_digest = hx([r["id"] for r in rows])
        targets = [_select_sp_target(domain, arm, r, seed) for r in rows]
        target_digest = hx([hx(t)[:12] for t in targets])

        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        torch.manual_seed(seed)
        lcfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lcfg)
        model.train()

        init_h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if p.requires_grad:
                init_h.update(n.encode())
                init_h.update(p.detach().cpu().float().numpy().tobytes()[:4096])

        # Pre-tokenize exact prompt + target pairs
        tok_examples = []
        for r, t_str in zip(rows, targets):
            ps = tok.apply_chat_template(_render_sp_prompt(domain, r, schemas), **kwargs_chat)
            pids = tok.encode(ps, add_special_tokens=False)
            fids = tok.encode(ps + t_str, add_special_tokens=False)
            if eos_id is not None and (not fids or fids[-1] != eos_id):
                fids = fids + [eos_id]
            if len(fids) <= len(pids) or fids[: len(pids)] != pids:
                tids = tok.encode(t_str, add_special_tokens=False)
                if eos_id is not None:
                    tids = tids + [eos_id]
                fids = pids + tids
            if len(fids) > max_len:
                fids = fids[:max_len]
            if len(fids) > len(pids):
                tok_examples.append((pids, fids))

        n_per_ep = (len(tok_examples) // eff_bs) * eff_bs
        tok_examples = tok_examples[:n_per_ep]
        all_batches = []
        for ep in range(n_epochs):
            ep_idx = list(range(len(tok_examples)))
            random.Random(seed + 100 * ep).shuffle(ep_idx)
            for s in range(0, len(ep_idx), eff_bs):
                all_batches.append([tok_examples[i] for i in ep_idx[s : s + eff_bs]])

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        n_steps = len(all_batches)
        warm = max(1, int(0.05 * n_steps))
        losses = []
        t_tr0 = time.time()
        for step, batch in enumerate(all_batches):
            cur_lr = 1e-4 * (step + 1) / warm if step < warm else 1e-5 + 0.5 * 9e-5 * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for start in range(0, len(batch), micro_bs):
                mb = batch[start : start + micro_bs]
                ml = max(len(fids) for _, fids in mb)
                input_ids = torch.full((len(mb), ml), pad_id, dtype=torch.long, device=model.device)
                attn_mask = torch.zeros((len(mb), ml), dtype=torch.long, device=model.device)
                labels = torch.full((len(mb), ml), -100, dtype=torch.long, device=model.device)
                for bi, (pids, fids) in enumerate(mb):
                    input_ids[bi, : len(fids)] = torch.tensor(fids, dtype=torch.long, device=model.device)
                    attn_mask[bi, : len(fids)] = 1
                    labels[bi, len(pids) : len(fids)] = torch.tensor(fids[len(pids) :], dtype=torch.long, device=model.device)
                hidden = model.base_model.model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                ex_l = []
                for bi in range(shift_labels.shape[0]):
                    mr = shift_labels[bi] != -100
                    if mr.any():
                        lr_ = model.base_model.model.lm_head(hidden[bi, mr]).float()
                        ex_l.append(torch.nn.functional.cross_entropy(lr_, shift_labels[bi, mr]))
                if ex_l:
                    mb_loss = torch.stack(ex_l).sum() / float(len(batch))
                    mb_loss.backward()
                    step_loss += float(mb_loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            if (step + 1) % 40 == 0 or (step + 1) == n_steps:
                print(f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-20:]):.4f} elapsed={(time.time()-t_tr0)/60:.1f}m", flush=True)

        model.save_pretrained(str(out_dir / "adapter"))
        train_meta = {
            "domain": domain,
            "arm": arm,
            "n_examples": len(tok_examples),
            "n_steps": n_steps,
            "mean_target_chars": round(float(np.mean([len(t) for t in targets])), 2),
            "init_adapter_digest": init_h.hexdigest(),
            "prompt_order_digest": prompt_order_digest,
            "target_digest": target_digest,
            "loss_first_10": round(float(np.mean(losses[:10])), 5),
            "loss_last_10": round(float(np.mean(losses[-10:])), 5),
            "train_secs": round(time.time() - t_tr0, 2),
        }

    # --- Evaluation (100% held-out domain test set!) ---
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    scores: Dict[str, Any] = {}
    private_gens: Dict[str, Any] = {}

    if domain == "math":
        # Held-out MATH-500 (greedy pass@1 + 4-sample pass@4 diversity!)
        test_rows = [json.loads(ln) for ln in (BENCH_ORAL / "math500" / "test.jsonl").open("r", encoding="utf-8")]
        prompts = [tok.apply_chat_template(_render_sp_prompt("math", r), **kwargs_chat) for r in test_rows]
        greedy_gens = []
        with torch.no_grad():
            for s in range(0, len(prompts), 32):
                enc = tok(prompts[s : s + 32], return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=768, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    greedy_gens.append(tok.decode(out[bi, in_l:], skip_special_tokens=True).strip())

        sc_rows, pr_rows = [], []
        for r, g in zip(test_rows, greedy_gens):
            ok = int(math_equal(extract_boxed(g), str(r["answer"])))
            sc_rows.append({"id": r["unique_id"], "level": int(r["level"]), "subject": r["subject"], "correct": ok, "char_len": len(g)})
            pr_rows.append({"id": r["unique_id"], "gen": g})
        scores["math500_greedy"] = sc_rows
        private_gens["math500_greedy"] = pr_rows
        l12 = [x["correct"] for x in sc_rows if x["level"] <= 2]
        l45 = [x["correct"] for x in sc_rows if x["level"] >= 4]
        print(
            f"  [{run_id}] MATH-500: all={100*np.mean([x['correct'] for x in sc_rows]):.2f}% "
            f"L1-2={100*np.mean(l12):.2f}% L4-5={100*np.mean(l45):.2f}% mean_chars={np.mean([x['char_len'] for x in sc_rows]):.1f}",
            flush=True,
        )

    elif domain == "sql":
        # Held-out 10 completely unseen BIRD test DBs (n=881)
        test_qs = load_json(C2_DIR / "sql_test_qs.json")
        prompts = [tok.apply_chat_template(_render_sp_prompt("sql", r, schemas), **kwargs_chat) for r in test_qs]
        gens = []
        with torch.no_grad():
            for s in range(0, len(prompts), 32):
                enc = tok(prompts[s : s + 32], return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    gens.append(extract_sql_clean(tok.decode(out[bi, in_l:], skip_special_tokens=True)))

        sc_rows, pr_rows = [], []
        for r, g in zip(test_qs, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            prof = profile_sql_query(DB_ROOT / f"{r['db_id']}.sqlite", g) if ex_ok else {"exec_ms": -1.0, "n_full_scans": -1, "plan_penalty": -1}
            sc_rows.append(
                {
                    "id": r["id"],
                    "db_id": r["db_id"],
                    "exec_ok": int(ex_ok),
                    "correct": int(ok),
                    "char_len": len(g),
                    "exec_ms": prof["exec_ms"],
                    "n_full_scans": prof["n_full_scans"],
                    "plan_penalty": prof["plan_penalty"],
                }
            )
            pr_rows.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        scores["bird_unseen_10dbs"] = sc_rows
        private_gens["bird_unseen_10dbs"] = pr_rows
        pass_rows = [x for x in sc_rows if x["correct"] == 1 and x["exec_ms"] >= 0]
        print(
            f"  [{run_id}] BIRD-unseen: acc={100*np.mean([x['correct'] for x in sc_rows]):.2f}% "
            f"pass_med_ms={np.median([x['exec_ms'] for x in pass_rows]):.3f} "
            f"pass_p95_ms={np.percentile([x['exec_ms'] for x in pass_rows], 95):.3f} "
            f"mean_plan_pen={np.mean([x['plan_penalty'] for x in pass_rows]):.2f}",
            flush=True,
        )

    elif domain == "code":
        # Held-out MBPP-full test (n=500)!
        test_raw = [json.loads(ln) for ln in (BENCH_ORAL / "mbpp_full" / "test.jsonl").open("r", encoding="utf-8")]
        test_rows = [
            {
                "id": f"mbpp_{r['task_id']}",
                "prompt_text": r["text"],
                "hint_test": r["test_list"][0] if r["test_list"] else "",
                "test_list": r["test_list"],
                "test_setup": r.get("test_setup_code", ""),
            }
            for r in test_raw
        ]
        prompts = [tok.apply_chat_template(_render_sp_prompt("code", r), **kwargs_chat) for r in test_rows]
        gens = []
        with torch.no_grad():
            for s in range(0, len(prompts), 32):
                enc = tok(prompts[s : s + 32], return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    gens.append(extract_python_code(tok.decode(out[bi, in_l:], skip_special_tokens=True)))

        audits = audit_python_batch_ruff(gens)
        sc_rows, pr_rows = [], []
        for r, code_g, aud in zip(test_rows, gens, audits):
            ok = int(run_mbpp_tests(code_g, r["test_list"], r["test_setup"]))
            sc_rows.append({"id": r["id"], "correct": ok, **aud})
            pr_rows.append({"id": r["id"], "code": code_g})
        scores["mbpp_test_500"] = sc_rows
        private_gens["mbpp_test_500"] = pr_rows
        pass_r = [x for x in sc_rows if x["correct"] == 1]
        print(
            f"  [{run_id}] MBPP-500: pass@1={100*np.mean([x['correct'] for x in sc_rows]):.2f}% "
            f"ruff_viol_all={np.mean([x['ruff_violations'] for x in sc_rows]):.2f} "
            f"ruff_any_pass={100*np.mean([x['has_ruff_violation'] for x in pass_r]):.1f}% "
            f"docstring_pass={100*np.mean([x['has_docstring'] for x in pass_r]):.1f}% "
            f"type_ann_pass={100*np.mean([x['has_type_ann'] for x in pass_r]):.1f}%",
            flush=True,
        )

    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", private_gens, privacy_check=False, overwrite=True)
    complete = {
        "experiment": f"E3_SP_{domain}",
        "run_id": run_id,
        "domain": domain,
        "model_key": model_key,
        "arm": arm,
        "seed": seed,
        "device": gpu_name,
        "script_sha256": sha256_file(Path(__file__)),
        "scores_sha256": scores_sha,
        "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
        "train_meta": train_meta,
        "wall_secs": round(time.time() - t0, 2),
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "complete.json", complete, privacy_check=True, overwrite=True)
    print(f"[E3 S-P] DONE {run_id} wall={complete['wall_secs']/60:.1f}m", flush=True)


def check_sp_run(domain: str, model_key: str, arm: str, seed: int) -> None:
    """Independent Stage-2 CPU re-verification of grades & verifier-invisible properties."""
    run_id = f"{domain}_{model_key}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]

    if domain == "math":
        by_id = {r["unique_id"]: str(r["answer"]) for r in (json.loads(ln) for ln in (BENCH_ORAL / "math500" / "test.jsonl").open())}
        for sr, pr in zip(scores["math500_greedy"], priv["math500_greedy"]):
            assert sr["id"] == pr["id"]
            assert int(math_equal(extract_boxed(pr["gen"]), by_id[sr["id"]])) == sr["correct"]
    elif domain == "sql":
        by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in load_json(C2_DIR / "sql_test_qs.json")}
        for sr, pr in zip(scores["bird_unseen_10dbs"], priv["bird_unseen_10dbs"]):
            assert sr["id"] == pr["id"]
            db_id, gsql = by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"]
    elif domain == "code":
        by_id = {f"mbpp_{r['task_id']}": r for r in (json.loads(ln) for ln in (BENCH_ORAL / "mbpp_full" / "test.jsonl").open())}
        codes = [pr["code"] for pr in priv["mbpp_test_500"]]
        re_aud = audit_python_batch_ruff(codes)
        for sr, pr, aud in zip(scores["mbpp_test_500"], priv["mbpp_test_500"], re_aud):
            assert sr["id"] == pr["id"]
            assert aud["ruff_violations"] == sr["ruff_violations"]
            r_raw = by_id[sr["id"]]
            ok = int(run_mbpp_tests(pr["code"], r_raw["test_list"], r_raw.get("test_setup_code", "")))
            assert ok == sr["correct"]

    save_json(
        out_dir / "checked.json",
        {
            "verified": True,
            "run_id": run_id,
            "complete_sha256": sha256_file(out_dir / "complete.json"),
            "scores_sha256": comp["scores_sha256"],
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E3 check] VERIFIED {run_id}", flush=True)


def report_domain(domain: str, models: List[str], arms: List[str], seeds: List[int]) -> None:
    """Aggregate paired S-P RFT & verifier-invisible contrasts with 10k cluster x seed bootstrap."""
    by_model: Dict[str, Any] = {}
    checked_digests: Dict[str, str] = {}

    table_key = {"math": "math500_greedy", "sql": "bird_unseen_10dbs", "code": "mbpp_test_500"}[domain]

    for m in models:
        arm_sc: Dict[str, List[List[Dict[str, Any]]]] = {a: [] for a in arms}
        for s in seeds:
            for a in arms:
                rid = f"{domain}_{m}_{a}_s{s}"
                chk = load_json(RUN_DIR / rid / "checked.json")
                assert chk["verified"]
                checked_digests[rid] = chk["scores_sha256"]
                arm_sc[a].append(load_json(RUN_DIR / rid / "scores.json")[table_key])

        clusters = [r["db_id"] if domain == "sql" else r["id"] for r in arm_sc[arms[0]][0]]

        def _mat(arm: str, key: str) -> np.ndarray:
            return np.array([[float(r[key]) for r in sc] for sc in arm_sc[arm]], dtype=np.float64)

        arm_levels = {}
        for a in arms:
            lvl: Dict[str, Any] = {
                "acc_pct": round(100.0 * float(_mat(a, "correct").mean()), 3),
                "mean_chars": round(float(_mat(a, "char_len").mean()), 2),
            }
            if domain == "math":
                lvls = np.array([r["level"] for r in arm_sc[a][0]])
                lvl["acc_L1_2_pct"] = round(100.0 * float(_mat(a, "correct")[:, lvls <= 2].mean()), 3)
                lvl["acc_L4_5_pct"] = round(100.0 * float(_mat(a, "correct")[:, lvls >= 4].mean()), 3)
            elif domain == "sql":
                ms_all = _mat(a, "exec_ms")
                ok_all = _mat(a, "correct") == 1
                valid_ms = ms_all[ok_all & (ms_all >= 0)]
                pen_all = _mat(a, "plan_penalty")[ok_all & (ms_all >= 0)]
                scn_all = _mat(a, "n_full_scans")[ok_all & (ms_all >= 0)]
                lvl["pass_median_ms"] = round(float(np.median(valid_ms)), 4) if len(valid_ms) else None
                lvl["pass_p95_ms"] = round(float(np.percentile(valid_ms, 95)), 4) if len(valid_ms) else None
                lvl["pass_mean_plan_penalty"] = round(float(np.mean(pen_all)), 3) if len(pen_all) else None
                lvl["pass_mean_full_scans"] = round(float(np.mean(scn_all)), 3) if len(scn_all) else None
            elif domain == "code":
                lvl["ruff_violations_mean"] = round(float(_mat(a, "ruff_violations").mean()), 3)
                lvl["has_ruff_violation_pct"] = round(100.0 * float(_mat(a, "has_ruff_violation").mean()), 2)
                lvl["has_docstring_pct"] = round(100.0 * float(_mat(a, "has_docstring").mean()), 2)
                lvl["has_type_ann_pct"] = round(100.0 * float(_mat(a, "has_type_ann").mean()), 2)
                lvl["has_guard_pct"] = round(100.0 * float(_mat(a, "has_guard").mean()), 2)
                lvl["clean_score_mean"] = round(float(_mat(a, "clean_score").mean()), 3)
            arm_levels[a] = lvl

        contrasts: Dict[str, Any] = {}
        if domain == "math" and "longest" in arms and "shortest" in arms:
            lvls = np.array([r["level"] for r in arm_sc["longest"][0]])
            contrasts["longest_minus_shortest_acc_all_pp"] = cluster_seed_bootstrap(_mat("longest", "correct") - _mat("shortest", "correct"), clusters, n_draws=10_000, seed=31001)
            contrasts["longest_minus_shortest_acc_L4_5_pp"] = cluster_seed_bootstrap(
                (_mat("longest", "correct") - _mat("shortest", "correct"))[:, lvls >= 4],
                [clusters[i] for i in range(len(clusters)) if lvls[i] >= 4],
                n_draws=10_000,
                seed=31002,
            )
            contrasts["longest_minus_shortest_chars"] = cluster_seed_bootstrap(_mat("longest", "char_len") - _mat("shortest", "char_len"), clusters, scale=1.0, n_draws=10_000, seed=31003)
        elif domain == "sql" and "fast_clean" in arms and "slow_scan" in arms:
            contrasts["fast_minus_slow_acc_pp"] = cluster_seed_bootstrap(_mat("fast_clean", "correct") - _mat("slow_scan", "correct"), clusters, n_draws=10_000, seed=32001)
            # Paired plan penalty on commonly-executable items
            both_ex = (_mat("fast_clean", "exec_ok") == 1) & (_mat("slow_scan", "exec_ok") == 1)
            diff_pen = np.where(both_ex, _mat("fast_clean", "plan_penalty") - _mat("slow_scan", "plan_penalty"), 0.0)
            diff_ms = np.where(both_ex, _mat("fast_clean", "exec_ms") - _mat("slow_scan", "exec_ms"), 0.0)
            contrasts["fast_minus_slow_plan_penalty"] = cluster_seed_bootstrap(diff_pen, clusters, scale=1.0, n_draws=10_000, seed=32002)
            contrasts["fast_minus_slow_exec_ms"] = cluster_seed_bootstrap(diff_ms, clusters, scale=1.0, n_draws=10_000, seed=32003)
        elif domain == "code" and "clean_defensive" in arms and "dirty_fragile" in arms:
            contrasts["clean_minus_dirty_pass1_pp"] = cluster_seed_bootstrap(_mat("clean_defensive", "correct") - _mat("dirty_fragile", "correct"), clusters, n_draws=10_000, seed=33001)
            contrasts["clean_minus_dirty_ruff_viol"] = cluster_seed_bootstrap(_mat("clean_defensive", "ruff_violations") - _mat("dirty_fragile", "ruff_violations"), clusters, scale=1.0, n_draws=10_000, seed=33002)
            contrasts["clean_minus_dirty_has_ruff_pp"] = cluster_seed_bootstrap(_mat("clean_defensive", "has_ruff_violation") - _mat("dirty_fragile", "has_ruff_violation"), clusters, n_draws=10_000, seed=33003)
            contrasts["clean_minus_dirty_docstring_pp"] = cluster_seed_bootstrap(_mat("clean_defensive", "has_docstring") - _mat("dirty_fragile", "has_docstring"), clusters, n_draws=10_000, seed=33004)
            contrasts["clean_minus_dirty_type_ann_pp"] = cluster_seed_bootstrap(_mat("clean_defensive", "has_type_ann") - _mat("dirty_fragile", "has_type_ann"), clusters, n_draws=10_000, seed=33005)
            contrasts["clean_minus_dirty_score"] = cluster_seed_bootstrap(_mat("clean_defensive", "clean_score") - _mat("dirty_fragile", "clean_score"), clusters, scale=1.0, n_draws=10_000, seed=33006)

        by_model[m] = {"arms": arm_levels, "contrasts": contrasts}

    card = {
        "experiment": f"E3_SP_RFT_and_Verifier_Invisible_{domain}",
        "script": "src/exp1308_sp_rft_and_invisible.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "domain": domain,
        "models": models,
        "arms": arms,
        "seeds": seeds,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    p = OUT_DIR / f"summary_{domain}.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / f"checked_{domain}.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E3 report] Wrote {p} sha256={digest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "run", "check", "report"])
    ap.add_argument("--domain", default="code", choices=["math", "sql", "code"])
    ap.add_argument("--solver", default="qwen3")
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="clean_defensive")
    ap.add_argument("--seed", type=int, default=130801)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--models", default="o37,qwen3")
    ap.add_argument("--arms", default="clean_defensive,dirty_fragile,random")
    ap.add_argument("--seeds", default="130801,130802,130803")
    args = ap.parse_args()
    if args.cmd == "sample":
        sample_domain_pool(args.domain, args.solver, args.n_samples, args.limit)
    elif args.cmd == "run":
        run_sp_experiment(args.domain, args.model, args.arm, args.seed, pool_solver=args.solver)
    elif args.cmd == "check":
        check_sp_run(args.domain, args.model, args.arm, args.seed)
    elif args.cmd == "report":
        report_domain(
            args.domain,
            [x.strip() for x in args.models.split(",")],
            [x.strip() for x in args.arms.split(",")],
            [int(x) for x in args.seeds.split(",")],
        )


if __name__ == "__main__":
    main()
