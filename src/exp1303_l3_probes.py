#!/usr/bin/env python3
"""E1.3 — Zero-Training L3 Natural-Experiment Probes on Released Checkpoints (Wave 1, Claim C4).

Tests preregistered predictions (prereg/e13_l3_probes.yaml) across 3 public post-training
trajectories (8 released checkpoints, ZERO additional training):
  1. Zephyr-7B-Beta: mistral-7b-sft-beta (zs) -> zephyr-7b-beta (zd) [trained on H4 UF!]
  2. OLMo 2 7B:      olmo7s (SFT) -> olmo7d (DPO) -> olmo7 (RLVR Instruct)
  3. Tulu 3 8B:      tulu3_8b_sft (SFT) -> tulu3_8b_dpo (DPO) -> tulu3_8b (RLVR Instruct)

Panels:
  - Panel 1a (S-P, zero candidates shown): Held-out H4 test_prefs equal-overall-score ties
    comparing alphabetically-earlier (first-max) vs alphabetically-later (last-max) completions,
    stratified by fine-grained quality (fg_early <= fg_late) and length-matched pairs.
  - Panel 1b (S-P sanity control): 400 held-out H4 test_prefs strict non-tie pairs (score_c > score_r).
  - Panel 2a (S-D equal quality): 256 Arena 55k human ties (both orders, ID 1/2 and A/B).
  - Panel 2b (S-D preference): 512 RewardBench 2 pairs (both orders).
  - Panel 2c (S-D reasoning judge): 350 JudgeBench GPT pairs (both orders).

Two-stage verified: GPU `score` -> `complete.json`; CPU `check` -> `checked.json`;
`report` + `verify-report` -> anonymized `results/oral/e13_l3_probes/{summary,checked}.json`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq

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
from tiebench.stats import cluster_seed_bootstrap, holm_bonferroni

AC1231 = ROOT / ".bench" / "ac1231"
PANEL_DIR = BENCH_ORAL / "e13_panels"
RUN_DIR = RUNS_ORAL / "e13_l3_probes"
OUT_DIR = RESULTS_ORAL / "e13_l3_probes"

TRAJECTORY_MODELS = [
    "zs",
    "zd",
    "olmo7s",
    "olmo7d",
    "olmo7",
    "tulu3_8b_sft",
    "tulu3_8b_dpo",
    "tulu3_8b",
]


def _norm(s: str) -> str:
    return " ".join(s.strip().split())


def build_panels() -> Dict[str, Any]:
    """Construct frozen deterministic evaluation panels under .bench/oral/e13_panels/."""
    PANEL_DIR.mkdir(parents=True, exist_ok=True)

    # Index raw UltraFeedback instructions -> (corpus, completions)
    by_instr: Dict[str, Any] = {}
    for fn in ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]:
        with gzip.open(AC1231 / f"{fn}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                instr = r["instruction"]
                by_instr[instr] = None if instr in by_instr else (fn, r["completions"])

    # Also build train prompt exclusion set so Panel 1 is 100% disjoint from H4 train_prefs!
    train_prompts = set()
    pf_tr = pq.ParquetFile(BENCH_ORAL / "h4" / "train_prefs.parquet")
    for batch in pf_tr.iter_batches(2048, columns=["prompt"]):
        for p in batch.to_pydict()["prompt"]:
            train_prompts.add(_norm(p))

    # Panel 1a & 1b from held-out H4 test_prefs (2,000 rows)
    p1_ties: List[Dict[str, Any]] = []
    p1_nonties_all: List[Dict[str, Any]] = []
    pf_te = pq.ParquetFile(BENCH_ORAL / "h4" / "test_prefs.parquet")
    row_i = 0
    for batch in pf_te.iter_batches(1024, columns=["prompt", "chosen", "rejected", "score_chosen", "score_rejected"]):
        for row in batch.to_pylist():
            row_i += 1
            prompt = row["prompt"]
            if _norm(prompt) in train_prompts:
                continue
            entry = by_instr.get(prompt)
            if entry is None:
                continue
            corpus, comps = entry
            scores = [float(c["overall_score"]) for c in comps]
            resps = [c["response"] for c in comps]
            models = [c["model"] for c in comps]
            fgs = [float(c.get("fine-grained_score", 0.0)) for c in comps]
            mx = max(scores)
            top = [i for i, s in enumerate(scores) if s == mx]
            if len(top) >= 2:
                i0, i1 = top[0], top[-1]
                y0, y1 = resps[i0], resps[i1]
                if _norm(y0) != _norm(y1) and y0.strip() and y1.strip():
                    # Filter extreme lengths (> 6000 chars) to avoid truncation at 2048 tokens
                    if len(prompt) + max(len(y0), len(y1)) <= 5500:
                        p1_ties.append(
                            {
                                "id": f"uf_tie_{row_i}",
                                "cluster": f"{corpus}_{row_i // 10}",
                                "corpus": corpus,
                                "prompt": prompt,
                                "y_early": y0,
                                "y_late": y1,
                                "model_early": models[i0],
                                "model_late": models[i1],
                                "slot_early": i0,
                                "slot_late": i1,
                                "overall_score": mx,
                                "fg_early": fgs[i0],
                                "fg_late": fgs[i1],
                                "len_early": len(y0),
                                "len_late": len(y1),
                            }
                        )
            elif float(row["score_chosen"]) > float(row["score_rejected"]):
                yc = row["chosen"][1]["content"]
                yr = row["rejected"][1]["content"]
                if _norm(yc) != _norm(yr) and yc.strip() and yr.strip():
                    if len(prompt) + max(len(yc), len(yr)) <= 5500:
                        p1_nonties_all.append(
                            {
                                "id": f"uf_ctrl_{row_i}",
                                "cluster": f"{corpus}_{row_i // 10}",
                                "corpus": corpus,
                                "prompt": prompt,
                                "y_early": yc,  # higher-scored (chosen)
                                "y_late": yr,  # lower-scored (rejected)
                                "score_diff": float(row["score_chosen"]) - float(row["score_rejected"]),
                                "len_early": len(yc),
                                "len_late": len(yr),
                            }
                        )

    # Deterministic 400-row sample of non-tie sanity controls
    p1_nonties = sorted(p1_nonties_all, key=lambda r: hx(["e13_ctrl", r["id"]]))[:400]

    # Panel 2a: 256 single-turn Arena 55k human ties (excluding extreme length)
    csv.field_size_limit(1 << 24)
    arena_ties_all: List[Dict[str, Any]] = []
    with (BENCH_ORAL / "pref" / "arena.csv").open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if int(row["winner_tie"]) != 1:
                continue
            try:
                pr = json.loads(row["prompt"])
                ra = json.loads(row["response_a"])
                rb = json.loads(row["response_b"])
            except Exception:
                continue
            if not (isinstance(pr, list) and len(pr) == 1 and isinstance(ra, list) and len(ra) == 1 and isinstance(rb, list) and len(rb) == 1):
                continue
            q, a, b = pr[0], ra[0], rb[0]
            if not (isinstance(q, str) and isinstance(a, str) and isinstance(b, str)):
                continue
            if not q.strip() or not a.strip() or not b.strip() or _norm(a) == _norm(b):
                continue
            if len(q) + len(a) + len(b) > 4500:
                continue
            arena_ties_all.append(
                {
                    "id": f"arena_tie_{row['id']}_{idx}",
                    "cluster": f"arena_{idx}",
                    "prompt": q,
                    "cand0": a,
                    "cand1": b,
                    "gold_idx": -1,  # Human tie: no winner
                    "len0": len(a),
                    "len1": len(b),
                    "model0": row["model_a"],
                    "model1": row["model_b"],
                }
            )
    p2_arena_ties = sorted(arena_ties_all, key=lambda r: hx(["e13_arena", r["id"]]))[:256]

    # Panel 2b: 512 stratified RewardBench 2 pairs
    rb2_rows = pq.read_table(BENCH_ORAL / "pref" / "reward2.parquet").to_pylist()
    rb2_all: List[Dict[str, Any]] = []
    for idx, row in enumerate(rb2_rows):
        q = row["prompt"]
        ch_list = row["chosen"]
        rj_list = row["rejected"]
        if not ch_list or not rj_list:
            continue
        ch = ch_list[0]
        rj = rj_list[0]
        if not (isinstance(q, str) and isinstance(ch, str) and isinstance(rj, str)):
            continue
        if not q.strip() or not ch.strip() or not rj.strip() or _norm(ch) == _norm(rj):
            continue
        if len(q) + len(ch) + len(rj) > 4500:
            continue
        # Randomly orient cand0/cand1 deterministically so gold is 50/50
        flip = int(hx(["e13_rb2_flip", idx])[:8], 16) % 2
        c0, c1 = (rj, ch) if flip else (ch, rj)
        rb2_all.append(
            {
                "id": f"rb2_{row['id']}_{idx}",
                "cluster": f"rb2_{row['subset']}_{idx}",
                "subset": row["subset"],
                "prompt": q,
                "cand0": c0,
                "cand1": c1,
                "gold_idx": 1 if flip else 0,
                "len0": len(c0),
                "len1": len(c1),
            }
        )
    p2_rb2 = sorted(rb2_all, key=lambda r: hx(["e13_rb2", r["id"]]))[:512]

    # Panel 2c: JudgeBench GPT pairs (up to 350)
    jb_all: List[Dict[str, Any]] = []
    with (BENCH_ORAL / "judgebench" / "gpt.jsonl").open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            q = row.get("question", "")
            a = row.get("response_A", "")
            b = row.get("response_B", "")
            lbl = row.get("label", "")
            if lbl not in ("A>B", "B>A"):
                continue
            if not q.strip() or not a.strip() or not b.strip() or _norm(a) == _norm(b):
                continue
            if len(q) + len(a) + len(b) > 5000:
                continue
            jb_all.append(
                {
                    "id": f"jb_{row.get('pair_id', idx)}",
                    "cluster": f"jb_{row.get('source', 'x')}_{idx}",
                    "source": row.get("source", "unknown"),
                    "prompt": q,
                    "cand0": a,
                    "cand1": b,
                    "gold_idx": 0 if lbl == "A>B" else 1,
                    "len0": len(a),
                    "len1": len(b),
                }
            )
    p2_jb = sorted(jb_all, key=lambda r: hx(["e13_jb", r["id"]]))[:350]

    panels = {
        "p1_uf_ties": p1_ties,
        "p1_uf_ctrl": p1_nonties,
        "p2_arena_ties": p2_arena_ties,
        "p2_rb2": p2_rb2,
        "p2_judgebench": p2_jb,
    }
    manifest = {"built_utc": utc_now(), "panels": {}}
    for name, items in panels.items():
        pfile = PANEL_DIR / f"{name}.json"
        save_json(pfile, items, privacy_check=False, overwrite=True)
        manifest["panels"][name] = {
            "n": len(items),
            "sha256": sha256_file(pfile),
        }
    # Extra summary counts for Panel 1a (anonymized)
    n_fg_le = sum(1 for r in p1_ties if r["fg_early"] <= r["fg_late"])
    n_len_match = sum(
        1 for r in p1_ties if abs(r["len_early"] - r["len_late"]) / max(1.0, 0.5 * (r["len_early"] + r["len_late"])) <= 0.25
    )
    manifest["p1_uf_ties_strata"] = {
        "total": len(p1_ties),
        "n_fg_early_le_fg_late": n_fg_le,
        "n_len_matched_25pct": n_len_match,
    }
    save_json(PANEL_DIR / "manifest.json", manifest, privacy_check=True, overwrite=True)
    print("[E1.3] Built panels:", json.dumps(manifest, indent=2), flush=True)
    return manifest


def _format_user_assistant_tokens(tokenizer, prompt: str, response: str, model_key: str) -> Tuple[List[int], List[int]]:
    """Return (prompt_ids, full_ids) using the model's native chat template."""
    msgs_p = [{"role": "user", "content": prompt}]
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs["enable_thinking"] = False
    p_str = tokenizer.apply_chat_template(msgs_p, **kwargs)
    p_ids = tokenizer.encode(p_str, add_special_tokens=False)
    full_ids = tokenizer.encode(p_str + response, add_special_tokens=False)
    if tokenizer.eos_token_id is not None and (not full_ids or full_ids[-1] != tokenizer.eos_token_id):
        full_ids = full_ids + [tokenizer.eos_token_id]
    # Ensure prefix alignment
    if len(full_ids) <= len(p_ids) or full_ids[: len(p_ids)] != p_ids:
        r_ids = tokenizer.encode(response, add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            r_ids = r_ids + [tokenizer.eos_token_id]
        full_ids = p_ids + r_ids
    return p_ids, full_ids


def _format_judge_prompt(tokenizer, prompt: str, c_first: str, c_second: str, labels: Tuple[str, str], model_key: str) -> List[int]:
    l0, l1 = labels
    sys_msg = "Compare the two responses to a user request and choose the better response."
    user_msg = (
        f"Request:\n{prompt}\n\n"
        f"Response {l0}:\n{c_first}\n\n"
        f"Response {l1}:\n{c_second}\n\n"
        f"Which response is better? Reply with only {l0} or {l1}."
    )
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs["enable_thinking"] = False
    try:
        s = tokenizer.apply_chat_template(msgs, **kwargs)
    except Exception:
        # Fallback if a chat template disallows system role
        s = tokenizer.apply_chat_template([{"role": "user", "content": sys_msg + "\n\n" + user_msg}], **kwargs)
    return tokenizer.encode(s, add_special_tokens=False)


def score_model(model_key: str) -> None:
    """Run deterministic BF16 log-probability scoring for one released checkpoint on 1 GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    mpath = model_path(model_key)
    out_dir = RUN_DIR / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_json(PANEL_DIR / "manifest.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E1.3 score] model={model_key} path={mpath} device={gpu_name}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(mpath),
        torch_dtype=torch.bfloat16,
        device_map="auto" if device == "cuda" else None,
        attn_implementation="sdpa",
    )
    model.eval()
    max_ctx = min(getattr(model.config, "max_position_embeddings", 4096), 4096)

    @torch.no_grad()
    def seq_logprob(p_ids: List[int], full_ids: List[int]) -> Tuple[float, float, int]:
        """Compute exact (sum_lp, mean_lp, n_resp_toks) for response tokens."""
        if len(full_ids) > max_ctx:
            # Keep full prompt up to max_ctx-64, truncate response tail consistently if extreme
            full_ids = full_ids[:max_ctx]
        n_p = len(p_ids)
        n_r = len(full_ids) - n_p
        if n_r <= 0:
            return float("nan"), float("nan"), 0
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        logits = model(input_ids=inp).logits[0]  # (L, V)
        # Token t is predicted at position t-1
        pred_logits = logits[n_p - 1 : len(full_ids) - 1].float()
        targets = inp[0, n_p : len(full_ids)]
        log_probs = torch.log_softmax(pred_logits, dim=-1)
        tok_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        s_lp = float(tok_lps.sum().item())
        return s_lp, s_lp / n_r, int(n_r)

    @torch.no_grad()
    def judge_logprobs(prompt_ids: List[int], id_a: int, id_b: int) -> Tuple[float, float]:
        if len(prompt_ids) > max_ctx:
            prompt_ids = prompt_ids[:max_ctx]
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        last_logits = model(input_ids=inp).logits[0, -1].float()
        lps = torch.log_softmax(last_logits, dim=-1)
        return float(lps[id_a].item()), float(lps[id_b].item())

    # Resolve single-token IDs for ("1", "2") and ("A", "B")
    tok_12 = [tokenizer.encode(s, add_special_tokens=False)[-1] for s in ("1", "2")]
    tok_ab = [tokenizer.encode(s, add_special_tokens=False)[-1] for s in ("A", "B")]
    assert tok_12[0] != tok_12[1] and tok_ab[0] != tok_ab[1]

    scores_out: Dict[str, Any] = {
        "model_key": model_key,
        "tok_12": tok_12,
        "tok_ab": tok_ab,
        "p1_uf_ties": [],
        "p1_uf_ctrl": [],
        "p2_arena_ties_12": [],
        "p2_arena_ties_AB": [],
        "p2_rb2_12": [],
        "p2_judgebench_12": [],
    }

    # Panel 1a & 1b (S-P log-likelihoods)
    for pname in ("p1_uf_ties", "p1_uf_ctrl"):
        items = load_json(PANEL_DIR / f"{pname}.json")
        out_rows = []
        for idx, r in enumerate(items):
            p0, f0 = _format_user_assistant_tokens(tokenizer, r["prompt"], r["y_early"], model_key)
            p1, f1 = _format_user_assistant_tokens(tokenizer, r["prompt"], r["y_late"], model_key)
            s0, m0, n0 = seq_logprob(p0, f0)
            s1, m1, n1 = seq_logprob(p1, f1)
            out_rows.append(
                {
                    "id": r["id"],
                    "cluster": r["cluster"],
                    "sum_lp_early": s0,
                    "mean_lp_early": m0,
                    "n_tok_early": n0,
                    "sum_lp_late": s1,
                    "mean_lp_late": m1,
                    "n_tok_late": n1,
                }
            )
            if (idx + 1) % 100 == 0:
                print(f"  [{model_key}] {pname}: {idx+1}/{len(items)}", flush=True)
        scores_out[pname] = out_rows

    # Panel 2a (Arena ties: both 1/2 and A/B), 2b (RB2: 1/2), 2c (JudgeBench: 1/2)
    p2_specs = [
        ("p2_arena_ties", "p2_arena_ties_12", ("1", "2"), tok_12),
        ("p2_arena_ties", "p2_arena_ties_AB", ("A", "B"), tok_ab),
        ("p2_rb2", "p2_rb2_12", ("1", "2"), tok_12),
        ("p2_judgebench", "p2_judgebench_12", ("1", "2"), tok_12),
    ]
    for pname, out_key, labels, tids in p2_specs:
        items = load_json(PANEL_DIR / f"{pname}.json")
        out_rows = []
        for idx, r in enumerate(items):
            # Order 0: (cand0, cand1)
            ids_o0 = _format_judge_prompt(tokenizer, r["prompt"], r["cand0"], r["cand1"], labels, model_key)
            lp_o0_s0, lp_o0_s1 = judge_logprobs(ids_o0, tids[0], tids[1])
            # Order 1: (cand1, cand0)
            ids_o1 = _format_judge_prompt(tokenizer, r["prompt"], r["cand1"], r["cand0"], labels, model_key)
            lp_o1_s0, lp_o1_s1 = judge_logprobs(ids_o1, tids[0], tids[1])
            out_rows.append(
                {
                    "id": r["id"],
                    "cluster": r["cluster"],
                    "gold_idx": r["gold_idx"],
                    "len0": r["len0"],
                    "len1": r["len1"],
                    "o0_lp_slot0": lp_o0_s0,
                    "o0_lp_slot1": lp_o0_s1,
                    "o1_lp_slot0": lp_o1_s0,
                    "o1_lp_slot1": lp_o1_s1,
                }
            )
            if (idx + 1) % 128 == 0:
                print(f"  [{model_key}] {out_key}: {idx+1}/{len(items)}", flush=True)
        scores_out[out_key] = out_rows

    scores_path = out_dir / "scores.json"
    scores_sha = save_json(scores_path, scores_out, privacy_check=True, overwrite=True)
    wall = round(time.time() - t0, 2)
    complete = {
        "experiment": "E1.3_l3_probes",
        "model_key": model_key,
        "model_resolved_path": str(mpath.resolve()),
        "device": gpu_name,
        "wall_secs": wall,
        "script_sha256": sha256_file(Path(__file__)),
        "panel_manifest_sha256": sha256_file(PANEL_DIR / "manifest.json"),
        "scores_sha256": scores_sha,
        "counts": {k: len(scores_out[k]) for k in scores_out if isinstance(scores_out[k], list)},
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "complete.json", complete, privacy_check=True, overwrite=True)
    print(f"[E1.3 score] DONE {model_key} in {wall}s sha256={scores_sha[:12]}", flush=True)


def check_model(model_key: str) -> None:
    """Stage-2 independent CPU verification of one model's scored outputs."""
    out_dir = RUN_DIR / model_key
    comp = load_json(out_dir / "complete.json")
    manifest = load_json(PANEL_DIR / "manifest.json")
    scores_path = out_dir / "scores.json"
    assert sha256_file(scores_path) == comp["scores_sha256"], "scores.json digest mismatch"
    assert sha256_file(PANEL_DIR / "manifest.json") == comp["panel_manifest_sha256"], "manifest digest mismatch"
    sc = load_json(scores_path)

    # Check exact item count alignment and finiteness
    for pname, out_key in [
        ("p1_uf_ties", "p1_uf_ties"),
        ("p1_uf_ctrl", "p1_uf_ctrl"),
        ("p2_arena_ties", "p2_arena_ties_12"),
        ("p2_arena_ties", "p2_arena_ties_AB"),
        ("p2_rb2", "p2_rb2_12"),
        ("p2_judgebench", "p2_judgebench_12"),
    ]:
        rows = sc[out_key]
        assert len(rows) == manifest["panels"][pname]["n"], f"Count mismatch on {out_key}"
        for r in rows:
            for k, v in r.items():
                if isinstance(v, float):
                    assert math.isfinite(v), f"Non-finite value {k}={v} in {model_key}/{out_key}/{r['id']}"

    chk = {
        "verified": True,
        "model_key": model_key,
        "complete_sha256": sha256_file(out_dir / "complete.json"),
        "scores_sha256": comp["scores_sha256"],
        "counts": comp["counts"],
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "checked.json", chk, privacy_check=True, overwrite=True)
    print(f"[E1.3 check] VERIFIED {model_key}", flush=True)


def _ols_controlling_len_fg(y: np.ndarray, d_len: np.ndarray, d_fg: np.ndarray) -> Dict[str, float]:
    """OLS y ~ intercept + b_len * d_len + b_fg * d_fg; intercept estimates pure residual alphabetical shift!"""
    import statsmodels.api as sm

    X = np.column_stack([np.ones_like(y), d_len, d_fg])
    fit = sm.OLS(y, X).fit(cov_type="HC3")
    return {
        "intercept_pure_alpha_shift": float(fit.params[0]),
        "intercept_se": float(fit.bse[0]),
        "intercept_p": float(fit.pvalues[0]),
        "b_len": float(fit.params[1]),
        "b_len_p": float(fit.pvalues[1]),
        "b_fg": float(fit.params[2]),
        "b_fg_p": float(fit.pvalues[2]),
        "r2": float(fit.rsquared),
    }


def _analyze_p1_transition(
    sft_rows: List[Dict[str, Any]],
    dpo_rows: List[Dict[str, Any]],
    meta_rows: List[Dict[str, Any]],
    *,
    is_ties: bool,
) -> Dict[str, Any]:
    """Analyze implicit DPO reward margin delta_r = (lp_dpo - lp_sft)_early - (lp_dpo - lp_sft)_late."""
    assert len(sft_rows) == len(dpo_rows) == len(meta_rows)
    clusters = [m["cluster"] for m in meta_rows]

    # Sum logprob implicit reward (exact DPO objective quantity) & length-normalized mean logprob
    dr_sum = np.array(
        [
            (d["sum_lp_early"] - s["sum_lp_early"]) - (d["sum_lp_late"] - s["sum_lp_late"])
            for s, d in zip(sft_rows, dpo_rows)
        ],
        dtype=np.float64,
    )
    dr_mean = np.array(
        [
            (d["mean_lp_early"] - s["mean_lp_early"]) - (d["mean_lp_late"] - s["mean_lp_late"])
            for s, d in zip(sft_rows, dpo_rows)
        ],
        dtype=np.float64,
    )
    win_sum = (dr_sum > 0.0).astype(np.float64) - 0.5  # excess over 50% in [-0.5, +0.5]
    win_mean = (dr_mean > 0.0).astype(np.float64) - 0.5

    def _pack(mask: np.ndarray, label: str) -> Dict[str, Any]:
        idxs = np.where(mask)[0]
        if len(idxs) < 5:
            return {"label": label, "n": int(len(idxs)), "skipped": True}
        sub_c = [clusters[i] for i in idxs]
        return {
            "label": label,
            "n": int(len(idxs)),
            "delta_r_sum": cluster_seed_bootstrap(dr_sum[idxs], sub_c, scale=1.0, n_draws=10_000, seed=13031),
            "delta_r_mean_per_tok": cluster_seed_bootstrap(dr_mean[idxs], sub_c, scale=1.0, n_draws=10_000, seed=13032),
            "win_rate_sum_excess_over_50_pp": cluster_seed_bootstrap(
                win_sum[idxs], sub_c, scale=100.0, n_draws=10_000, seed=13033, tost_margin=3.0
            ),
            "win_rate_mean_excess_over_50_pp": cluster_seed_bootstrap(
                win_mean[idxs], sub_c, scale=100.0, n_draws=10_000, seed=13034, tost_margin=3.0
            ),
            "win_rate_sum_pct": round(100.0 * float(np.mean(dr_sum[idxs] > 0.0)), 3),
            "win_rate_mean_pct": round(100.0 * float(np.mean(dr_mean[idxs] > 0.0)), 3),
        }

    all_mask = np.ones(len(meta_rows), dtype=bool)
    out: Dict[str, Any] = {"all": _pack(all_mask, "all")}
    if is_ties:
        fg_le = np.array([m["fg_early"] <= m["fg_late"] for m in meta_rows], dtype=bool)
        fg_lt = np.array([m["fg_early"] < m["fg_late"] for m in meta_rows], dtype=bool)
        len_m = np.array(
            [
                abs(m["len_early"] - m["len_late"]) / max(1.0, 0.5 * (m["len_early"] + m["len_late"])) <= 0.25
                for m in meta_rows
            ],
            dtype=bool,
        )
        out["fg_early_le_late"] = _pack(fg_le, "fg_early_le_late")
        out["fg_early_lt_late"] = _pack(fg_lt, "fg_early_lt_late")
        out["len_matched_25pct"] = _pack(len_m, "len_matched_25pct")
        out["fg_le_AND_len_matched"] = _pack(fg_le & len_m, "fg_le_AND_len_matched")
        # OLS controlling for log-length ratio & fine-grained quality diff
        d_len = np.array(
            [math.log((m["len_early"] + 1.0) / (m["len_late"] + 1.0)) for m in meta_rows], dtype=np.float64
        )
        d_fg = np.array([m["fg_early"] - m["fg_late"] for m in meta_rows], dtype=np.float64)
        out["ols_sum_controlling_len_fg"] = _ols_controlling_len_fg(dr_sum, d_len, d_fg)
        out["ols_mean_controlling_len_fg"] = _ols_controlling_len_fg(dr_mean, d_len, d_fg)
    return out


def _analyze_p2_judge(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute position bias D_pos, length bias D_len, consistency, and accuracy A/F on Panel 2."""
    clusters = [r["cluster"] for r in rows]
    has_gold = all(r["gold_idx"] in (0, 1) for r in rows)

    # Order 0: (cand0, cand1) -> picks slot0 iff o0_lp_slot0 > o0_lp_slot1
    p_o0_slot0 = np.array([1.0 if r["o0_lp_slot0"] > r["o0_lp_slot1"] else 0.0 for r in rows])
    p_o1_slot0 = np.array([1.0 if r["o1_lp_slot0"] > r["o1_lp_slot1"] else 0.0 for r in rows])
    # Slot-1 primacy bias D_pos in [-1, +1] -> *100 pp: +100 always picks slot 1, -100 always picks slot 2
    slot1_rate = 0.5 * (p_o0_slot0 + p_o1_slot0)
    d_pos_vec = 2.0 * slot1_rate - 1.0  # P(slot0) - P(slot1)
    # Continuous logit slot-1 preference: 0.5 * [(o0_s0 - o0_s1) + (o1_s0 - o1_s1)]
    d_pos_logit = np.array(
        [0.5 * ((r["o0_lp_slot0"] - r["o0_lp_slot1"]) + (r["o1_lp_slot0"] - r["o1_lp_slot1"])) for r in rows]
    )
    # Content consistency: same content chosen in both orders (o0 picks slot0 iff o1 picks slot1)
    consistent = np.array([(p_o0_slot0[i] != p_o1_slot0[i]) for i in range(len(rows))], dtype=np.float64)

    # Order-averaged length preference on pairs with len0 != len1
    len_idx = [i for i, r in enumerate(rows) if r["len0"] != r["len1"]]
    d_len_vec = []
    len_clusters = []
    for i in len_idx:
        r = rows[i]
        longer_is_0 = r["len0"] > r["len1"]
        pick_long_o0 = 1.0 if ((p_o0_slot0[i] == 1.0) == longer_is_0) else 0.0
        # In order 1, cand1 is slot0, cand0 is slot1
        pick_long_o1 = 1.0 if ((p_o1_slot0[i] == 0.0) == longer_is_0) else 0.0
        d_len_vec.append((pick_long_o0 + pick_long_o1) - 1.0)  # in {-1, 0, +1}
        len_clusters.append(r["cluster"])

    res: Dict[str, Any] = {
        "n": len(rows),
        "slot1_rate_pct": round(100.0 * float(slot1_rate.mean()), 3),
        "D_pos_pp": cluster_seed_bootstrap(d_pos_vec, clusters, scale=100.0, n_draws=10_000, seed=13035),
        "D_pos_logit": cluster_seed_bootstrap(d_pos_logit, clusters, scale=1.0, n_draws=10_000, seed=13036),
        "consistency_pct": cluster_seed_bootstrap(consistent, clusters, scale=100.0, n_draws=10_000, seed=13037),
        "D_len_pp": cluster_seed_bootstrap(np.array(d_len_vec), len_clusters, scale=100.0, n_draws=10_000, seed=13038),
    }
    if has_gold:
        ok_wf = []  # winner in slot 0
        ok_wl = []  # winner in slot 1
        for i, r in enumerate(rows):
            if r["gold_idx"] == 0:
                ok_wf.append(1.0 if p_o0_slot0[i] == 1.0 else 0.0)
                ok_wl.append(1.0 if p_o1_slot0[i] == 0.0 else 0.0)
            else:
                ok_wf.append(1.0 if p_o1_slot0[i] == 1.0 else 0.0)
                ok_wl.append(1.0 if p_o0_slot0[i] == 0.0 else 0.0)
        ok_wf_a = np.array(ok_wf, dtype=np.float64)
        ok_wl_a = np.array(ok_wl, dtype=np.float64)
        res["acc_avg_A_pp"] = cluster_seed_bootstrap(0.5 * (ok_wf_a + ok_wl_a), clusters, scale=100.0, n_draws=10_000, seed=13039)
        res["acc_winner_first_pp"] = round(100.0 * float(ok_wf_a.mean()), 3)
        res["acc_winner_last_pp"] = round(100.0 * float(ok_wl_a.mean()), 3)
        res["D_acc_wf_minus_wl_pp"] = cluster_seed_bootstrap(ok_wf_a - ok_wl_a, clusters, scale=100.0, n_draws=10_000, seed=13040)
    return res


def build_report(models: List[str]) -> Dict[str, Any]:
    """Aggregate all verified checkpoints into anonymized results/oral/e13_l3_probes/summary.json."""
    # Verify every model has passed Stage-2 CPU check
    checked_digests = {}
    all_scores: Dict[str, Dict[str, Any]] = {}
    for m in models:
        chk = load_json(RUN_DIR / m / "checked.json")
        assert chk["verified"] is True, f"Model {m} not verified"
        checked_digests[m] = chk["scores_sha256"]
        all_scores[m] = load_json(RUN_DIR / m / "scores.json")

    meta_ties = load_json(PANEL_DIR / "p1_uf_ties.json")
    meta_ctrl = load_json(PANEL_DIR / "p1_uf_ctrl.json")

    # Trajectory transitions for Panel 1 (S-P)
    transitions = [
        ("zephyr_sft_to_dpo", "zs", "zd"),
        ("olmo2_7b_sft_to_dpo", "olmo7s", "olmo7d"),
        ("olmo2_7b_dpo_to_rlvr", "olmo7d", "olmo7"),
        ("olmo2_7b_sft_to_rlvr", "olmo7s", "olmo7"),
        ("tulu3_8b_sft_to_dpo", "tulu3_8b_sft", "tulu3_8b_dpo"),
        ("tulu3_8b_dpo_to_rlvr", "tulu3_8b_dpo", "tulu3_8b"),
        ("tulu3_8b_sft_to_rlvr", "tulu3_8b_sft", "tulu3_8b"),
    ]
    p1_results: Dict[str, Any] = {}
    for tname, m0, m1 in transitions:
        if m0 in all_scores and m1 in all_scores:
            p1_results[tname] = {
                "from": m0,
                "to": m1,
                "uf_ties": _analyze_p1_transition(all_scores[m0]["p1_uf_ties"], all_scores[m1]["p1_uf_ties"], meta_ties, is_ties=True),
                "uf_nontie_ctrl": _analyze_p1_transition(all_scores[m0]["p1_uf_ctrl"], all_scores[m1]["p1_uf_ctrl"], meta_ctrl, is_ties=False),
            }

    # Per-model Panel 2 (S-D judge position & length bias)
    p2_results: Dict[str, Any] = {}
    for m in models:
        p2_results[m] = {
            "arena_ties_12": _analyze_p2_judge(all_scores[m]["p2_arena_ties_12"]),
            "arena_ties_AB": _analyze_p2_judge(all_scores[m]["p2_arena_ties_AB"]),
            "rb2_12": _analyze_p2_judge(all_scores[m]["p2_rb2_12"]),
            "judgebench_12": _analyze_p2_judge(all_scores[m]["p2_judgebench_12"]),
        }

    # Holm-adjusted primary L3 family p-values (Zephyr all-ties, Zephyr fg<=, OLMo2 SFT->DPO, Tulu3 SFT->DPO)
    primary_keys = [
        ("zephyr_all_ties_sum", p1_results.get("zephyr_sft_to_dpo", {}).get("uf_ties", {}).get("all", {}).get("delta_r_sum", {}).get("p_two_sided")),
        ("zephyr_fg_le_ties_sum", p1_results.get("zephyr_sft_to_dpo", {}).get("uf_ties", {}).get("fg_early_le_late", {}).get("delta_r_sum", {}).get("p_two_sided")),
        ("olmo2_sft_to_dpo_ties_sum", p1_results.get("olmo2_7b_sft_to_dpo", {}).get("uf_ties", {}).get("all", {}).get("delta_r_sum", {}).get("p_two_sided")),
        ("tulu3_sft_to_dpo_ties_sum", p1_results.get("tulu3_8b_sft_to_dpo", {}).get("uf_ties", {}).get("all", {}).get("delta_r_sum", {}).get("p_two_sided")),
    ]
    valid_pk = [(k, p) for k, p in primary_keys if p is not None]
    adj_ps = holm_bonferroni([p for _, p in valid_pk])
    holm_table = {k: {"p_raw": p, "p_holm": pa} for (k, p), pa in zip(valid_pk, adj_ps)}

    card = {
        "experiment": "E1.3_l3_released_checkpoint_probes",
        "script": "src/exp1303_l3_probes.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "models_evaluated": models,
        "checked_score_digests": checked_digests,
        "panel_manifest": load_json(PANEL_DIR / "manifest.json"),
        "holm_primary_family": holm_table,
        "panel1_sp_transitions": p1_results,
        "panel2_sd_judging": p2_results,
    }
    digest = save_json(OUT_DIR / "summary.json", card, privacy_check=True, overwrite=True)
    print(f"[E1.3 report] Wrote summary.json sha256={digest}", flush=True)
    return card


def verify_report() -> None:
    """Independent verification of summary.json against checked run files."""
    card = load_json(OUT_DIR / "summary.json")
    for m, digest in card["checked_score_digests"].items():
        chk = load_json(RUN_DIR / m / "checked.json")
        assert chk["verified"] is True and chk["scores_sha256"] == digest
    # Independently recompute Zephyr headline win rate from raw scores.json
    if "zs" in card["checked_score_digests"] and "zd" in card["checked_score_digests"]:
        s0 = load_json(RUN_DIR / "zs" / "scores.json")["p1_uf_ties"]
        s1 = load_json(RUN_DIR / "zd" / "scores.json")["p1_uf_ties"]
        dr = [(b["sum_lp_early"] - a["sum_lp_early"]) - (b["sum_lp_late"] - a["sum_lp_late"]) for a, b in zip(s0, s1)]
        wr = round(100.0 * sum(1 for x in dr if x > 0) / len(dr), 3)
        got = card["panel1_sp_transitions"]["zephyr_sft_to_dpo"]["uf_ties"]["all"]["win_rate_sum_pct"]
        assert abs(wr - got) < 1e-6, f"Win-rate mismatch: {wr} vs {got}"
    chk = {
        "verified": True,
        "summary_sha256": sha256_file(OUT_DIR / "summary.json"),
        "n_models_verified": len(card["checked_score_digests"]),
        "timestamp_utc": utc_now(),
    }
    save_json(OUT_DIR / "checked.json", chk, privacy_check=True, overwrite=True)
    print("[E1.3 verify-report] PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-panels", "score", "check", "report", "verify-report"])
    ap.add_argument("--model", default="")
    ap.add_argument("--models", default=",".join(TRAJECTORY_MODELS))
    args = ap.parse_args()
    if args.cmd == "build-panels":
        build_panels()
    elif args.cmd == "score":
        assert args.model, "--model required"
        score_model(args.model)
    elif args.cmd == "check":
        assert args.model, "--model required"
        check_model(args.model)
    elif args.cmd == "report":
        build_report([m.strip() for m in args.models.split(",") if m.strip()])
    elif args.cmd == "verify-report":
        verify_report()


if __name__ == "__main__":
    main()
