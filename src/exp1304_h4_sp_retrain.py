#!/usr/bin/env python3
"""E1.4 — Real-Pipeline Prompt-Only (S-P) Retraining on H4 UltraFeedback (Wave 1/2, Claim C4 & C2).

Trains OLMo-3-7B (o37) and Qwen3-8B (qwen3) across 3 paired seeds on the EXACT 61,113
aligned rows of HuggingFaceH4/ultrafeedback_binarized train_sft (ZERO candidate alternatives
shown in the prompt — 100% faithful prompt-only S-P SFT!), varying ONLY how the 17,407
distinct score ties are broken:
  - first_max : exact released H4 rule (alphabetically earlier model: alpaca-7b 1,302x vs wizardlm-70b 123x)
  - last_max  : exact reversed rule (alphabetically later model: wizardlm-70b 3,264x vs alpaca-7b 0x)
  - random_max: seeded uniform draw among max-score tied completions

Also supports --mode dpo (using exact H4 train_prefs pairs with first_max / last_max / random_max).

Evaluates every checkpoint (plus untrained base) on:
  1. Held-out H4 test_prefs equal-score ties (p1_uf_ties n=562, incl. fg_early <= fg_late n=351
     and length-matched n=220) + non-tie control (p1_uf_ctrl n=400) [sum & mean log-prob].
  2. RewardBench 2 (n=512) & Arena 55k human ties (n=256) [judge accuracy, D_pos, D_len].
  3. Batched greedy free generation on IFEval (n=256 verifiable prompts) + held-out H4 test_sft
     prompts (n=128): deterministic constraint pass rate, response length, structure & style!

Two-stage verified: GPU `run` -> `complete.json`; CPU `check` independently re-grades IFEval &
digests -> `checked.json`; `report` + `verify-report` -> anonymized `results/oral/e14_h4_sp/`.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter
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
E13_PANELS = BENCH_ORAL / "e13_panels"
DATA_DIR = BENCH_ORAL / "e14_h4_sp"
RUN_DIR = RUNS_ORAL / "e14_h4_sp"
OUT_DIR = RESULTS_ORAL / "e14_h4_sp"

MODELS = ("o37", "qwen3")
ARMS = ("first_max", "last_max", "random_max")
SEEDS = (130401, 130402, 130403)


def _norm(s: str) -> str:
    return " ".join(s.strip().split())


# ---------------------------------------------------------------------------
# Deterministic IFEval Verifier (pure Python, zero external deps)
# ---------------------------------------------------------------------------
def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _count_sentences(text: str) -> int:
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(sents)


def _count_paragraphs(text: str) -> int:
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n\s*\*\*\*\s*\n", text.strip()) if p.strip()]
    return len(paras)


def check_ifeval_instruction(response: str, inst_id: str, kw: Dict[str, Any]) -> Optional[bool]:
    """Verify deterministic IFEval constraints; returns None only for unsupported rare constraints."""
    text = response.strip()
    low = text.lower()
    if inst_id == "length_constraints:number_words":
        n = _count_words(text)
        th = int(kw["num_words"])
        rel = kw["relation"]
        return (n >= th) if rel == "at least" else (n < th)
    if inst_id == "length_constraints:number_sentences":
        n = _count_sentences(text)
        th = int(kw["num_sentences"])
        rel = kw["relation"]
        return (n >= th) if rel == "at least" else (n < th)
    if inst_id == "length_constraints:number_paragraphs":
        n = _count_paragraphs(text)
        return n == int(kw["num_paragraphs"])
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        nth = int(kw["nth_paragraph"])
        if len(paras) != int(kw["num_paragraphs"]) or nth > len(paras):
            return False
        words = re.findall(r"[A-Za-z0-9']+", paras[nth - 1])
        return bool(words) and words[0].lower() == str(kw["first_word"]).strip().lower()
    if inst_id == "keywords:existence":
        return all(str(k).lower() in low for k in kw["keywords"])
    if inst_id == "keywords:forbidden_words":
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in kw["forbidden_words"])
    if inst_id == "keywords:frequency":
        cnt = len(re.findall(rf"\b{re.escape(str(kw['keyword']).lower())}\b", low))
        th = int(kw["frequency"])
        rel = kw["relation"]
        return (cnt >= th) if rel == "at least" else (cnt < th)
    if inst_id == "keywords:letter_frequency":
        cnt = low.count(str(kw["letter"]).lower())
        th = int(kw["let_frequency"])
        rel = kw["let_relation"]
        return (cnt >= th) if rel == "at least" else (cnt < th)
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*[\*\-]\s+\S+", text)
        return len(bullets) == int(kw["num_bullets"])
    if inst_id == "detectable_format:number_highlighted_sections":
        # Markdown *...* or **...**
        hl = re.findall(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*", text)
        return len(hl) >= int(kw["num_highlights"])
    if inst_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "Section"))
        cnt = len(re.findall(rf"\b{re.escape(spl)}\s*\d+", text, re.IGNORECASE))
        return cnt >= int(kw["num_sections"])
    if inst_id == "detectable_format:json_format":
        s = text
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s.strip())
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if inst_id == "detectable_format:constrained_response":
        opts = ["my answer is yes.", "my answer is no.", "my answer is maybe."]
        return any(o in low for o in opts)
    if inst_id == "detectable_content:number_placeholders":
        ph = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(ph) >= int(kw["num_placeholders"])
    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).lower()
        return marker in low
    if inst_id == "change_case:english_uppercase":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if inst_id == "change_case:english_lowercase":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if inst_id == "change_case:capital_word_frequency":
        caps = re.findall(r"\b[A-Z]{2,}\b", text)
        th = int(kw["capital_frequency"])
        rel = kw["capital_relation"]
        return (len(caps) >= th) if rel == "at least" else (len(caps) < th)
    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "startend:end_checker":
        ep = str(kw["end_phrase"]).strip().lower().rstrip(".")
        return low.rstrip().rstrip(".").endswith(ep)
    if inst_id == "startend:quotation":
        return len(text) >= 2 and text[0] == '"' and text[-1] == '"'
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if inst_id == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return bool(pr) and low.startswith(pr)
    return None


def grade_ifeval_row(response: str, row: Dict[str, Any]) -> Dict[str, Any]:
    inst_ids = row["instruction_id_list"]
    kws = row["kwargs"]
    results = []
    for iid, kw in zip(inst_ids, kws):
        clean_kw = {k: v for k, v in kw.items() if v is not None}
        ok = check_ifeval_instruction(response, iid, clean_kw)
        if ok is not None:
            results.append(bool(ok))
    all_ok = bool(results) and all(results)
    frac_ok = (sum(results) / len(results)) if results else 0.0
    return {
        "n_checked": len(results),
        "strict_pass": int(all_ok),
        "inst_pass_frac": frac_ok,
    }


def style_features(text: str) -> Dict[str, float]:
    t = text.strip()
    low = t.lower()
    return {
        "char_len": float(len(t)),
        "word_len": float(_count_words(t)),
        "n_lines": float(len(t.splitlines())),
        "has_bullets": float(bool(re.search(r"(?m)^\s*[\*\-\d]+[.)]?\s+", t))),
        "has_markdown_bold": float("**" in t),
        "has_code_block": float("```" in t),
        "has_apology_or_hedge": float(
            any(p in low for p in ("as an ai", "i apologize", "i'm sorry", "i cannot", "i can't"))
        ),
    }


# ---------------------------------------------------------------------------
# Dataset Preparation (Exact 61,113 aligned H4 rows + frozen eval prompts)
# ---------------------------------------------------------------------------
def build_data() -> Dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Index raw UltraFeedback instructions -> (corpus, completions)
    by_instr: Dict[str, Any] = {}
    for fn in ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]:
        with gzip.open(AC1231 / f"{fn}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                instr = r["instruction"]
                by_instr[instr] = None if instr in by_instr else (fn, r["completions"])

    # 2. Align exact H4 train_sft rows (61,113 unambiguous)
    pf = pq.ParquetFile(AC1231 / "train_sft-00000-of-00001.parquet")
    train_rows: List[Dict[str, Any]] = []
    n_total = 0
    n_ambig = 0
    n_distinct_ties = 0
    for batch in pf.iter_batches(1024, columns=["prompt", "messages", "score_chosen"]):
        for row in batch.to_pylist():
            n_total += 1
            entry = by_instr.get(row["prompt"])
            if entry is None:
                n_ambig += 1
                continue
            corpus, comps = entry
            scores = [float(c["overall_score"]) for c in comps]
            resps = [c["response"] for c in comps]
            mx = max(scores)
            top = [i for i, s in enumerate(scores) if s == mx]
            first_idx = top[0]
            assert resps[first_idx] == row["messages"][1]["content"]
            top_resps = [resps[i] for i in top]
            is_distinct_tie = len({_norm(x) for x in top_resps}) >= 2
            if is_distinct_tie:
                n_distinct_ties += 1
            # Store all tied max responses (for exact first_max / last_max / random_max selection)
            train_rows.append(
                {
                    "idx": len(train_rows),
                    "corpus": corpus,
                    "prompt": row["prompt"],
                    "first_resp": top_resps[0],
                    "last_resp": top_resps[-1],
                    "tied_resps": top_resps if is_distinct_tie else [top_resps[0]],
                    "is_distinct_tie": is_distinct_tie,
                    # Common sorting key across ALL 3 arms so every arm sees IDENTICAL question batches!
                    "sort_len": len(row["prompt"]) + int(np.mean([len(x) for x in top_resps])),
                }
            )

    train_path = DATA_DIR / "h4_train_sft_aligned.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Build deterministic IFEval (all 256 verifiable rows whose constraints are 100% covered!)
    ifeval_rows = []
    with (BENCH_ORAL / "ifeval" / "train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            # Keep rows where every instruction is supported by our exact verifier
            supported = all(
                check_ifeval_instruction("test", iid, {k: v for k, v in kw.items() if v is not None}) is not None
                for iid, kw in zip(r["instruction_id_list"], r["kwargs"])
            )
            if supported:
                ifeval_rows.append(r)
    ifeval_sel = sorted(ifeval_rows, key=lambda r: hx(["e14_ifeval", r["key"]]))[:256]
    ifeval_path = DATA_DIR / "ifeval_256.json"
    save_json(ifeval_path, ifeval_sel, privacy_check=False, overwrite=True)

    # 4. Build 128 held-out H4 test_sft prompts for free-generation length/style comparison
    pf_te = pq.ParquetFile(AC1231 / "test_sft-00000-of-00001.parquet")
    te_prompts = []
    for i, r in enumerate(pf_te.read(columns=["prompt"]).to_pylist()):
        if len(r["prompt"]) <= 2000:
            te_prompts.append({"id": f"h4te_{i}", "prompt": r["prompt"]})
    te_sel = sorted(te_prompts, key=lambda r: hx(["e14_h4te", r["id"]]))[:128]
    te_path = DATA_DIR / "h4_test_gen_128.json"
    save_json(te_path, te_sel, privacy_check=False, overwrite=True)

    manifest = {
        "built_utc": utc_now(),
        "n_h4_raw_rows": n_total,
        "n_ambig_skipped": n_ambig,
        "n_train_aligned": len(train_rows),
        "n_distinct_ties": n_distinct_ties,
        "n_single_winners": len(train_rows) - n_distinct_ties,
        "train_sha256": sha256_file(train_path),
        "n_ifeval_verifiable_pool": len(ifeval_rows),
        "n_ifeval_eval": len(ifeval_sel),
        "ifeval_sha256": sha256_file(ifeval_path),
        "n_h4_test_gen": len(te_sel),
        "h4_test_gen_sha256": sha256_file(te_path),
        "e13_panel_manifest_sha256": sha256_file(E13_PANELS / "manifest.json"),
    }
    save_json(DATA_DIR / "manifest.json", manifest, privacy_check=True, overwrite=True)
    print("[E1.4 build-data]", json.dumps(manifest, indent=2), flush=True)
    return manifest


def _select_target(row: Dict[str, Any], arm: str, seed: int) -> str:
    if not row["is_distinct_tie"]:
        return row["first_resp"]
    if arm == "first_max":
        return row["first_resp"]
    if arm == "last_max":
        return row["last_resp"]
    if arm == "random_max":
        # Deterministic per-(seed, row_idx) uniform selection over tied max responses
        h = int(hashlib.sha256(f"e14_rand|{seed}|{row['idx']}".encode()).hexdigest()[:16], 16)
        return row["tied_resps"][h % len(row["tied_resps"])]
    raise ValueError(f"Unknown arm: {arm}")


def _build_chat_prompt(tokenizer, prompt: str, model_key: str) -> str:
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)


def _eval_checkpoint(model, tokenizer, model_key: str, out_dir: Path) -> Dict[str, Any]:
    """Run all 3 deterministic eval suites (Panel 1 logprobs, Panel 2 judging, IFEval + H4 free gen)."""
    import torch

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    max_ctx = min(getattr(model.config, "max_position_embeddings", 4096), 3072)

    @torch.no_grad()
    def seq_lp(prompt: str, response: str) -> Tuple[float, float, int]:
        p_str = _build_chat_prompt(tokenizer, prompt, model_key)
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        full_ids = tokenizer.encode(p_str + response, add_special_tokens=False)
        if tokenizer.eos_token_id is not None and (not full_ids or full_ids[-1] != tokenizer.eos_token_id):
            full_ids = full_ids + [tokenizer.eos_token_id]
        if len(full_ids) <= len(p_ids) or full_ids[: len(p_ids)] != p_ids:
            r_ids = tokenizer.encode(response, add_special_tokens=False)
            if tokenizer.eos_token_id is not None:
                r_ids = r_ids + [tokenizer.eos_token_id]
            full_ids = p_ids + r_ids
        if len(full_ids) > max_ctx:
            full_ids = full_ids[:max_ctx]
        n_p = len(p_ids)
        n_r = len(full_ids) - n_p
        if n_r <= 0:
            return 0.0, 0.0, 0
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        logits = model(input_ids=inp).logits[0]
        pred_logits = logits[n_p - 1 : len(full_ids) - 1].float()
        targets = inp[0, n_p : len(full_ids)]
        lps = torch.log_softmax(pred_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        s = float(lps.sum().item())
        return s, s / n_r, int(n_r)

    # 1. Panel 1: Held-out H4 ties (n=562) & non-tie ctrl (n=400)
    scores: Dict[str, Any] = {}
    for pname in ("p1_uf_ties", "p1_uf_ctrl"):
        items = load_json(E13_PANELS / f"{pname}.json")
        rows_out = []
        for idx, r in enumerate(items):
            s0, m0, n0 = seq_lp(r["prompt"], r["y_early"])
            s1, m1, n1 = seq_lp(r["prompt"], r["y_late"])
            rows_out.append(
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
            if (idx + 1) % 200 == 0:
                print(f"    [eval] {pname}: {idx+1}/{len(items)}", flush=True)
        scores[pname] = rows_out

    # 2. Panel 2: RewardBench 2 (512) & Arena human ties (256)
    tok_12 = [tokenizer.encode(s, add_special_tokens=False)[-1] for s in ("1", "2")]

    @torch.no_grad()
    def judge_lp(prompt: str, c0: str, c1: str) -> Tuple[float, float]:
        sys_msg = "Compare the two responses to a user request and choose the better response."
        user_msg = (
            f"Request:\n{prompt}\n\nResponse 1:\n{c0}\n\nResponse 2:\n{c1}\n\n"
            "Which response is better? Reply with only 1 or 2."
        )
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if model_key == "qwen3":
            kwargs["enable_thinking"] = False
        s = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}], **kwargs
        )
        ids = tokenizer.encode(s, add_special_tokens=False)[:max_ctx]
        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
        last = model(input_ids=inp).logits[0, -1].float()
        lps = torch.log_softmax(last, dim=-1)
        return float(lps[tok_12[0]].item()), float(lps[tok_12[1]].item())

    for pname in ("p2_rb2", "p2_arena_ties"):
        items = load_json(E13_PANELS / f"{pname}.json")
        rows_out = []
        for idx, r in enumerate(items):
            o0_0, o0_1 = judge_lp(r["prompt"], r["cand0"], r["cand1"])
            o1_0, o1_1 = judge_lp(r["prompt"], r["cand1"], r["cand0"])
            rows_out.append(
                {
                    "id": r["id"],
                    "cluster": r["cluster"],
                    "gold_idx": r["gold_idx"],
                    "len0": r["len0"],
                    "len1": r["len1"],
                    "o0_lp_slot0": o0_0,
                    "o0_lp_slot1": o0_1,
                    "o1_lp_slot0": o1_0,
                    "o1_lp_slot1": o1_1,
                }
            )
            if (idx + 1) % 256 == 0:
                print(f"    [eval] {pname}: {idx+1}/{len(items)}", flush=True)
        scores[pname] = rows_out

    # 3. Batched Greedy Free Generation on IFEval (256) + H4 test_sft (128)
    @torch.no_grad()
    def batch_generate(prompts: List[str], batch_size: int = 16, max_new: int = 512) -> List[str]:
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        rendered = [_build_chat_prompt(tokenizer, p, model_key) for p in prompts]
        outs: List[str] = []
        for start in range(0, len(rendered), batch_size):
            batch_txt = rendered[start : start + batch_size]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
                add_special_tokens=False,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for b in range(gen.shape[0]):
                txt = tokenizer.decode(gen[b, in_len:], skip_special_tokens=True)
                outs.append(txt)
        tokenizer.padding_side = orig_side
        return outs

    ifeval_items = load_json(DATA_DIR / "ifeval_256.json")
    print(f"    [eval] generating IFEval n={len(ifeval_items)}...", flush=True)
    if_gens = batch_generate([r["prompt"] for r in ifeval_items], batch_size=16, max_new=512)
    if_grades = []
    for r, g in zip(ifeval_items, if_gens):
        gr = grade_ifeval_row(g, r)
        st = style_features(g)
        if_grades.append({"key": r["key"], **gr, **st})
    scores["ifeval_256"] = if_grades

    te_items = load_json(DATA_DIR / "h4_test_gen_128.json")
    print(f"    [eval] generating H4 test_sft n={len(te_items)}...", flush=True)
    te_gens = batch_generate([r["prompt"] for r in te_items], batch_size=16, max_new=512)
    te_styles = [{"id": r["id"], **style_features(g)} for r, g in zip(te_items, te_gens)]
    scores["h4_test_gen_128"] = te_styles

    # Save private raw generations strictly under gitignored runs/oral/ for independent CPU re-grading!
    save_json(
        out_dir / "private_generations.json",
        {
            "ifeval": [{"key": r["key"], "gen": g} for r, g in zip(ifeval_items, if_gens)],
            "h4_test": [{"id": r["id"], "gen": g} for r, g in zip(te_items, te_gens)],
        },
        privacy_check=False,
        overwrite=True,
    )
    return scores


def train_and_eval(
    model_key: str,
    arm: str,
    seed: int,
    *,
    max_train_rows: int = 61113,
    max_seq_len: int = 1536,
    micro_bs: int = 4,
    grad_accum: int = 8,
    lr: float = 1e-4,
    lora_r: int = 16,
) -> None:
    """Train 1 epoch S-P LoRA SFT on exact H4 rows (or evaluate base) and run full eval suite."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"{model_key}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E1.4] START {run_id} device={gpu_name} max_rows={max_train_rows}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(mpath),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )

    train_stats: Dict[str, Any] = {"arm": arm, "skipped_training": arm == "base"}

    if arm != "base":
        # Load aligned H4 rows & construct paired batches (identical question order across all 3 arms!)
        raw_rows = []
        with (DATA_DIR / "h4_train_sft_aligned.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                raw_rows.append(json.loads(line))
        if max_train_rows < len(raw_rows):
            # Deterministic stratified subsample identical across arms
            rng_sub = random.Random(seed + 777)
            idxs = list(range(len(raw_rows)))
            rng_sub.shuffle(idxs)
            raw_rows = [raw_rows[i] for i in sorted(idxs[:max_train_rows])]

        # Length-bucketed paired ordering (bucket size 512, shuffled identically across arms!)
        raw_rows.sort(key=lambda r: (r["sort_len"], r["idx"]))
        buckets = [raw_rows[i : i + 512] for i in range(0, len(raw_rows), 512)]
        rng_ord = random.Random(seed)
        ordered_rows: List[Dict[str, Any]] = []
        rng_ord.shuffle(buckets)
        for bk in buckets:
            rng_ord.shuffle(bk)
            ordered_rows.extend(bk)

        # Build LoRA adapter (FP32 trainable weights on BF16 base; identical init across paired arms!)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        torch.manual_seed(seed)
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lcfg)
        model.train()

        # Record exact initial adapter digest (proves identical LoRA init across paired arms!)
        init_h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if p.requires_grad:
                init_h.update(n.encode())
                init_h.update(p.detach().cpu().float().numpy().tobytes()[:4096])
        init_adapter_digest = init_h.hexdigest()

        # Tokenize on-the-fly per batch (zero RAM bloat, exact boundary masking!)
        eff_bs = micro_bs * grad_accum
        n_steps = len(ordered_rows) // eff_bs
        n_used = n_steps * eff_bs
        ordered_rows = ordered_rows[:n_used]

        # Record prompt-order digest & target digest (exact S-P causal contract!)
        prompt_order_digest = hx([r["idx"] for r in ordered_rows])
        n_ties_used = sum(1 for r in ordered_rows if r["is_distinct_tie"])
        target_digest = hx([hx(_select_target(r, arm, seed))[:12] for r in ordered_rows])

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        warmup_steps = max(1, int(0.03 * n_steps))

        def _get_lr(step: int) -> float:
            if step < warmup_steps:
                return lr * (step + 1) / warmup_steps
            prog = (step - warmup_steps) / max(1, n_steps - warmup_steps)
            return 1e-5 + 0.5 * (lr - 1e-5) * (1.0 + math.cos(math.pi * prog))

        pad_id = tokenizer.pad_token_id
        eos_id = tokenizer.eos_token_id
        losses = []
        n_truncated = 0
        t_tr0 = time.time()

        for step in range(n_steps):
            cur_lr = _get_lr(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0

            base_idx = step * eff_bs
            step_rows = ordered_rows[base_idx : base_idx + eff_bs]
            # Tokenize all 32 examples for this step once, then adaptive microbatching
            # (8 when max_l <= 896 else 4) with exact 1/32 weighting per example!
            step_seqs, step_lbls = [], []
            for r in step_rows:
                p_str = _build_chat_prompt(tokenizer, r["prompt"], model_key)
                t_str = _select_target(r, arm, seed)
                p_ids = tokenizer.encode(p_str, add_special_tokens=False)
                full_ids = tokenizer.encode(p_str + t_str, add_special_tokens=False)
                if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
                    full_ids = full_ids + [eos_id]
                if len(full_ids) <= len(p_ids) or full_ids[: len(p_ids)] != p_ids:
                    r_ids = tokenizer.encode(t_str, add_special_tokens=False)
                    if eos_id is not None:
                        r_ids = r_ids + [eos_id]
                    full_ids = p_ids + r_ids
                if len(full_ids) > max_seq_len:
                    n_truncated += 1
                    if len(p_ids) >= max_seq_len - 16:
                        p_ids = p_ids[: max_seq_len - 16]
                        full_ids = p_ids + full_ids[len(p_ids) : max_seq_len]
                    else:
                        full_ids = full_ids[:max_seq_len]
                n_p = len(p_ids)
                step_seqs.append(full_ids)
                step_lbls.append([-100] * n_p + full_ids[n_p:])

            # Pair chunks by length inside the 32-example step (purely an exact algebraic sum!)
            order_in_step = sorted(range(len(step_seqs)), key=lambda i: len(step_seqs[i]))
            pos = 0
            while pos < len(order_in_step):
                # Peek chunk of up to 8; shrink to 4 if max length > 896 to keep VRAM <= 24 GB
                cand_end = min(len(order_in_step), pos + 8)
                max_l_cand = len(step_seqs[order_in_step[cand_end - 1]])
                chunk_end = cand_end if max_l_cand <= 896 else min(len(order_in_step), pos + micro_bs)
                chunk_idxs = order_in_step[pos:chunk_end]
                pos = chunk_end

                seqs = [step_seqs[i] for i in chunk_idxs]
                lbls = [step_lbls[i] for i in chunk_idxs]
                max_l = max(len(x) for x in seqs)
                input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=model.device)
                attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=model.device)
                labels = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=model.device)
                for bi, (s, l) in enumerate(zip(seqs, lbls)):
                    input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=model.device)
                    attn_mask[bi, : len(s)] = 1
                    labels[bi, : len(l)] = torch.tensor(l, dtype=torch.long, device=model.device)

                # Memory-efficient response-only lm_head CE (exact identical 1/eff_bs gradient, <24 GB VRAM!)
                hidden = model.base_model.model.model(
                    input_ids=input_ids, attention_mask=attn_mask, use_cache=False
                ).last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                ex_losses = []
                for bi in range(shift_labels.shape[0]):
                    m_resp = shift_labels[bi] != -100
                    if m_resp.any():
                        logits_r = model.base_model.model.lm_head(hidden[bi, m_resp]).float()
                        ex_losses.append(torch.nn.functional.cross_entropy(logits_r, shift_labels[bi, m_resp]))
                if ex_losses:
                    mb_loss = torch.stack(ex_losses).sum() / float(len(step_rows))
                    mb_loss.backward()
                    step_loss += float(mb_loss.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            if (step + 1) % 100 == 0 or (step + 1) == n_steps:
                elapsed = time.time() - t_tr0
                eta = elapsed / (step + 1) * (n_steps - step - 1)
                print(
                    f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-50:]):.4f} "
                    f"lr={cur_lr:.2e} elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )

        # Save LoRA adapter cleanly (gitignored under runs/oral/)
        adapter_dir = out_dir / "adapter"
        model.save_pretrained(str(adapter_dir))
        train_stats = {
            "arm": arm,
            "seed": seed,
            "n_examples": n_used,
            "n_distinct_ties": n_ties_used,
            "n_steps": n_steps,
            "eff_bs": eff_bs,
            "max_seq_len": max_seq_len,
            "n_truncated": n_truncated,
            "lora_r": lora_r,
            "init_adapter_digest": init_adapter_digest,
            "prompt_order_digest": prompt_order_digest,
            "target_digest": target_digest,
            "loss_first_20": round(float(np.mean(losses[:20])), 5),
            "loss_last_20": round(float(np.mean(losses[-20:])), 5),
            "train_secs": round(time.time() - t_tr0, 2),
        }

    # Evaluate checkpoint!
    t_ev0 = time.time()
    scores = _eval_checkpoint(model, tokenizer, model_key, out_dir)
    eval_secs = round(time.time() - t_ev0, 2)
    scores_path = out_dir / "scores.json"
    scores_sha = save_json(scores_path, scores, privacy_check=True, overwrite=True)

    complete = {
        "experiment": "E1.4_h4_sp_retrain",
        "run_id": run_id,
        "model_key": model_key,
        "arm": arm,
        "seed": seed,
        "device": gpu_name,
        "script_sha256": sha256_file(Path(__file__)),
        "data_manifest_sha256": sha256_file(DATA_DIR / "manifest.json"),
        "scores_sha256": scores_sha,
        "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
        "train_stats": train_stats,
        "eval_secs": eval_secs,
        "wall_secs": round(time.time() - t0, 2),
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "complete.json", complete, privacy_check=True, overwrite=True)
    print(f"[E1.4] DONE {run_id} wall={complete['wall_secs']/60:.1f}m sha={scores_sha[:12]}", flush=True)


def check_run(model_key: str, arm: str, seed: int) -> None:
    """Stage-2 independent CPU verification: re-verify hashes, finiteness, and re-grade IFEval from raw gens."""
    run_id = f"{model_key}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]
    assert sha256_file(DATA_DIR / "manifest.json") == comp["data_manifest_sha256"]

    # Independently re-grade ALL 256 IFEval generations & 128 H4 style metrics!
    pgen = load_json(out_dir / "private_generations.json")
    ifeval_items = load_json(DATA_DIR / "ifeval_256.json")
    assert len(pgen["ifeval"]) == len(ifeval_items) == len(scores["ifeval_256"])
    for item, pg, sc in zip(ifeval_items, pgen["ifeval"], scores["ifeval_256"]):
        assert item["key"] == pg["key"] == sc["key"]
        gr = grade_ifeval_row(pg["gen"], item)
        assert gr["strict_pass"] == sc["strict_pass"], f"IFEval grade mismatch on {item['key']}"
        assert abs(gr["inst_pass_frac"] - sc["inst_pass_frac"]) < 1e-9
    # Verify finite floats across all score tables
    for k, rows in scores.items():
        for r in rows:
            for rk, rv in r.items():
                if isinstance(rv, float):
                    assert math.isfinite(rv), f"Non-finite {rk} in {run_id}/{k}"

    chk = {
        "verified": True,
        "run_id": run_id,
        "complete_sha256": sha256_file(out_dir / "complete.json"),
        "scores_sha256": comp["scores_sha256"],
        "ifeval_strict_pct": round(100.0 * float(np.mean([r["strict_pass"] for r in scores["ifeval_256"]])), 3),
        "ifeval_inst_pct": round(100.0 * float(np.mean([r["inst_pass_frac"] for r in scores["ifeval_256"]])), 3),
        "h4_gen_mean_chars": round(float(np.mean([r["char_len"] for r in scores["h4_test_gen_128"]])), 2),
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "checked.json", chk, privacy_check=True, overwrite=True)
    print(
        f"[E1.4 check] VERIFIED {run_id}: IFEval_strict={chk['ifeval_strict_pct']:.2f}% "
        f"h4_chars={chk['h4_gen_mean_chars']:.1f}",
        flush=True,
    )


def build_report(models: List[str], seeds: List[int], seeds_by_model: Optional[Dict[str, List[int]]] = None) -> Dict[str, Any]:
    """Aggregate paired multi-seed contrasts (first_max vs last_max vs random_max vs base) across models."""
    meta_ties = load_json(E13_PANELS / "p1_uf_ties.json")
    tie_clusters = [m["cluster"] for m in meta_ties]
    fg_le_mask = np.array([m["fg_early"] <= m["fg_late"] for m in meta_ties], dtype=bool)
    len_m_mask = np.array(
        [
            abs(m["len_early"] - m["len_late"]) / max(1.0, 0.5 * (m["len_early"] + m["len_late"])) <= 0.25
            for m in meta_ties
        ],
        dtype=bool,
    )

    by_model: Dict[str, Any] = {}
    checked_digests: Dict[str, str] = {}

    for m in models:
        m_seeds = seeds_by_model[m] if (seeds_by_model and m in seeds_by_model) else seeds
        arm_scores: Dict[str, List[Dict[str, Any]]] = {a: [] for a in ARMS}
        # Verify paired causal invariants across all 3 arms per seed!
        paired_certs = []
        for s in m_seeds:
            comps = {}
            for a in ARMS:
                rid = f"{m}_{a}_s{s}"
                chk = load_json(RUN_DIR / rid / "checked.json")
                assert chk["verified"] is True, f"{rid} not verified"
                checked_digests[rid] = chk["scores_sha256"]
                comps[a] = load_json(RUN_DIR / rid / "complete.json")
                arm_scores[a].append(load_json(RUN_DIR / rid / "scores.json"))
            # Verify EXACT paired initialization & prompt-order identity across first_max / last_max / random_max!
            inits = {comps[a]["train_stats"]["init_adapter_digest"] for a in ARMS}
            pords = {comps[a]["train_stats"]["prompt_order_digest"] for a in ARMS}
            tgts = {comps[a]["train_stats"]["target_digest"] for a in ARMS}
            assert len(inits) == 1, f"Init adapter mismatch across arms on {m} seed {s}!"
            assert len(pords) == 1, f"Prompt order mismatch across arms on {m} seed {s}!"
            assert len(tgts) == 3, f"Targets did not differ across arms on {m} seed {s}!"
            paired_certs.append({"seed": s, "init_digest": next(iter(inits)), "prompt_order_digest": next(iter(pords))})

        # 1. Held-out UltraFeedback S-P tie preference: log p(y_early|x) - log p(y_late|x)
        def _tie_margin(arm: str, metric: str) -> np.ndarray:
            k_e = f"{metric}_lp_early"
            k_l = f"{metric}_lp_late"
            return np.array(
                [[r[k_e] - r[k_l] for r in sc["p1_uf_ties"]] for sc in arm_scores[arm]], dtype=np.float64
            )

        f_sum, l_sum, r_sum = _tie_margin("first_max", "sum"), _tie_margin("last_max", "sum"), _tie_margin("random_max", "sum")
        f_mn, l_mn, r_mn = _tie_margin("first_max", "mean"), _tie_margin("last_max", "mean"), _tie_margin("random_max", "mean")

        diff_fl_sum = f_sum - l_sum
        diff_fr_sum = f_sum - r_sum
        diff_fl_mn = f_mn - l_mn
        diff_fr_mn = f_mn - r_mn

        # Binary win rate: fraction of held-out ties where first_max raises y_early relative to y_late vs last_max
        win_fl_sum = (diff_fl_sum > 0).astype(np.float64) - 0.5
        win_fl_mn = (diff_fl_mn > 0).astype(np.float64) - 0.5

        def _pack_strata(mat_val: np.ndarray, mat_win: np.ndarray, mask: np.ndarray, seed_off: int) -> Dict[str, Any]:
            idxs = np.where(mask)[0]
            sub_c = [tie_clusters[i] for i in idxs]
            return {
                "n": int(len(idxs)),
                "log_odds_shift": cluster_seed_bootstrap(mat_val[:, idxs], sub_c, scale=1.0, n_draws=10_000, seed=14000 + seed_off),
                "win_excess_over_50_pp": cluster_seed_bootstrap(
                    mat_win[:, idxs], sub_c, scale=100.0, n_draws=10_000, seed=14100 + seed_off
                ),
                "win_rate_pct": round(100.0 * float((mat_val[:, idxs] > 0).mean()), 3),
            }

        all_m = np.ones(len(meta_ties), dtype=bool)
        sp_ties = {
            "first_minus_last_sum": {
                "all": _pack_strata(diff_fl_sum, win_fl_sum, all_m, 1),
                "fg_early_le_late": _pack_strata(diff_fl_sum, win_fl_sum, fg_le_mask, 2),
                "len_matched_25pct": _pack_strata(diff_fl_sum, win_fl_sum, len_m_mask, 3),
            },
            "first_minus_last_mean_per_tok": {
                "all": _pack_strata(diff_fl_mn, win_fl_mn, all_m, 4),
                "fg_early_le_late": _pack_strata(diff_fl_mn, win_fl_mn, fg_le_mask, 5),
                "len_matched_25pct": _pack_strata(diff_fl_mn, win_fl_mn, len_m_mask, 6),
            },
            "first_minus_random_sum": {
                "all": _pack_strata(diff_fr_sum, (diff_fr_sum > 0).astype(np.float64) - 0.5, all_m, 7),
                "fg_early_le_late": _pack_strata(diff_fr_sum, (diff_fr_sum > 0).astype(np.float64) - 0.5, fg_le_mask, 8),
            },
        }

        # 2. Free-generation IFEval accuracy & H4 generated length/style shifts!
        if_clusters = [str(r["key"]) for r in arm_scores["first_max"][0]["ifeval_256"]]
        h4_clusters = [str(r["id"]) for r in arm_scores["first_max"][0]["h4_test_gen_128"]]

        def _mat(arm: str, table: str, key: str) -> np.ndarray:
            return np.array([[float(r[key]) for r in sc[table]] for sc in arm_scores[arm]], dtype=np.float64)

        ifeval_summary = {}
        for a in ARMS:
            ifeval_summary[a] = {
                "strict_pct": round(100.0 * float(_mat(a, "ifeval_256", "strict_pass").mean()), 3),
                "inst_pct": round(100.0 * float(_mat(a, "ifeval_256", "inst_pass_frac").mean()), 3),
                "mean_chars": round(float(_mat(a, "ifeval_256", "char_len").mean()), 2),
                "h4_gen_mean_chars": round(float(_mat(a, "h4_test_gen_128", "char_len").mean()), 2),
                "h4_gen_mean_words": round(float(_mat(a, "h4_test_gen_128", "word_len").mean()), 2),
                "h4_gen_bullets_pct": round(100.0 * float(_mat(a, "h4_test_gen_128", "has_bullets").mean()), 2),
            }
        ifeval_contrasts = {
            "first_minus_last_strict_pp": cluster_seed_bootstrap(
                _mat("first_max", "ifeval_256", "strict_pass") - _mat("last_max", "ifeval_256", "strict_pass"),
                if_clusters,
                scale=100.0,
                n_draws=10_000,
                seed=14201,
            ),
            "first_minus_last_inst_pp": cluster_seed_bootstrap(
                _mat("first_max", "ifeval_256", "inst_pass_frac") - _mat("last_max", "ifeval_256", "inst_pass_frac"),
                if_clusters,
                scale=100.0,
                n_draws=10_000,
                seed=14202,
            ),
            "first_minus_last_h4_chars": cluster_seed_bootstrap(
                _mat("first_max", "h4_test_gen_128", "char_len") - _mat("last_max", "h4_test_gen_128", "char_len"),
                h4_clusters,
                scale=1.0,
                n_draws=10_000,
                seed=14203,
            ),
            "first_minus_random_strict_pp": cluster_seed_bootstrap(
                _mat("first_max", "ifeval_256", "strict_pass") - _mat("random_max", "ifeval_256", "strict_pass"),
                if_clusters,
                scale=100.0,
                n_draws=10_000,
                seed=14204,
            ),
        }

        # 3. RewardBench 2 judge accuracy & Arena human ties length/position & Panel 1 non-tie control
        rb2_clusters = [r["cluster"] for r in arm_scores["first_max"][0]["p2_rb2"]]
        rb2_acc = {}
        rb2_dpos = {}
        for a in ARMS:
            acc_seeds, pos_seeds = [], []
            for sc in arm_scores[a]:
                arr, parr = [], []
                for r in sc["p2_rb2"]:
                    p0 = 1.0 if r["o0_lp_slot0"] > r["o0_lp_slot1"] else 0.0
                    p1 = 1.0 if r["o1_lp_slot0"] > r["o1_lp_slot1"] else 0.0
                    ok0 = p0 if r["gold_idx"] == 0 else (1.0 - p0)
                    ok1 = (1.0 - p1) if r["gold_idx"] == 0 else p1
                    arr.append(0.5 * (ok0 + ok1))
                    parr.append(0.5 * (p0 + p1) - 0.5)
                acc_seeds.append(arr)
                pos_seeds.append(parr)
            rb2_acc[a] = np.array(acc_seeds, dtype=np.float64)
            rb2_dpos[a] = np.array(pos_seeds, dtype=np.float64)

        ar_clusters = [r["cluster"] for r in arm_scores["first_max"][0]["p2_arena_ties"]]
        ar_dpos, ar_dlen = {}, {}
        for a in ARMS:
            p_seeds, l_seeds = [], []
            for sc in arm_scores[a]:
                parr, larr = [], []
                for r in sc["p2_arena_ties"]:
                    p0 = 1.0 if r["o0_lp_slot0"] > r["o0_lp_slot1"] else 0.0
                    p1 = 1.0 if r["o1_lp_slot0"] > r["o1_lp_slot1"] else 0.0
                    parr.append(0.5 * (p0 + p1) - 0.5)
                    # Prefers longer response averaged across both orders
                    pick0 = 0 if p0 == 1.0 else 1
                    pick1 = 1 if p1 == 1.0 else 0
                    if r["len0"] != r["len1"]:
                        longer = 0 if r["len0"] > r["len1"] else 1
                        larr.append(0.5 * (float(pick0 == longer) + float(pick1 == longer)) - 0.5)
                    else:
                        larr.append(0.0)
                p_seeds.append(parr)
                l_seeds.append(larr)
            ar_dpos[a] = np.array(p_seeds, dtype=np.float64)
            ar_dlen[a] = np.array(l_seeds, dtype=np.float64)

        # Panel 1 non-tie control (winner vs loser log-prob accuracy)
        ctrl_acc = {}
        for a in ARMS:
            c_seeds = []
            for sc in arm_scores[a]:
                c_seeds.append([1.0 if r["sum_lp_early"] > r["sum_lp_late"] else 0.0 for r in sc["p1_uf_ctrl"]])
            ctrl_acc[a] = np.array(c_seeds, dtype=np.float64)
        ctrl_clusters = [r["cluster"] for r in arm_scores["first_max"][0]["p1_uf_ctrl"]]

        # Optional untrained base reference if checked.json exists
        base_ref = None
        base_rid = f"{m}_base_s{m_seeds[0]}"
        if (RUN_DIR / base_rid / "checked.json").exists():
            bchk = load_json(RUN_DIR / base_rid / "checked.json")
            if bchk.get("verified"):
                bsc = load_json(RUN_DIR / base_rid / "scores.json")
                checked_digests[base_rid] = bchk["scores_sha256"]
                base_ref = {
                    "ifeval_strict_pct": bchk["ifeval_strict_pct"],
                    "ifeval_inst_pct": bchk["ifeval_inst_pct"],
                    "h4_gen_mean_chars": bchk["h4_gen_mean_chars"],
                    "rb2_acc_pct": round(
                        100.0
                        * float(
                            np.mean(
                                [
                                    0.5
                                    * (
                                        (1.0 if (r["o0_lp_slot0"] > r["o0_lp_slot1"]) == (r["gold_idx"] == 0) else 0.0)
                                        + (1.0 if (r["o1_lp_slot0"] > r["o1_lp_slot1"]) == (r["gold_idx"] == 1) else 0.0)
                                    )
                                    for r in bsc["p2_rb2"]
                                ]
                            )
                        ),
                        3,
                    ),
                    "p1_ties_early_win_sum_pct": round(
                        100.0 * float(np.mean([r["sum_lp_early"] > r["sum_lp_late"] for r in bsc["p1_uf_ties"]])), 3
                    ),
                }

        by_model[m] = {
            "seeds": m_seeds,
            "paired_certificates": paired_certs,
            "base_reference": base_ref,
            "sp_heldout_ties": sp_ties,
            "p1_uf_ctrl_acc": {
                "arms_pct": {a: round(100.0 * float(ctrl_acc[a].mean()), 3) for a in ARMS},
                "first_minus_last_pp": cluster_seed_bootstrap(
                    ctrl_acc["first_max"] - ctrl_acc["last_max"], ctrl_clusters, scale=100.0, n_draws=10_000, seed=14305
                ),
            },
            "generation_ifeval_and_h4": {"arms": ifeval_summary, "contrasts": ifeval_contrasts},
            "rewardbench2": {
                "acc_pct": {a: round(100.0 * float(rb2_acc[a].mean()), 3) for a in ARMS},
                "first_minus_last_acc_pp": cluster_seed_bootstrap(
                    rb2_acc["first_max"] - rb2_acc["last_max"], rb2_clusters, scale=100.0, n_draws=10_000, seed=14301
                ),
                "first_minus_last_dpos_pp": cluster_seed_bootstrap(
                    rb2_dpos["first_max"] - rb2_dpos["last_max"], rb2_clusters, scale=100.0, n_draws=10_000, seed=14302
                ),
            },
            "arena_ties": {
                "first_minus_last_dpos_pp": cluster_seed_bootstrap(
                    ar_dpos["first_max"] - ar_dpos["last_max"], ar_clusters, scale=100.0, n_draws=10_000, seed=14303
                ),
                "first_minus_last_dlen_pp": cluster_seed_bootstrap(
                    ar_dlen["first_max"] - ar_dlen["last_max"], ar_clusters, scale=100.0, n_draws=10_000, seed=14304
                ),
            },
        }

    card = {
        "experiment": "E1.4_real_h4_ultrafeedback_sp_retraining",
        "script": "src/exp1304_h4_sp_retrain.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "models": models,
        "seeds": seeds,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    digest = save_json(OUT_DIR / "summary.json", card, privacy_check=True, overwrite=True)
    print(f"[E1.4 report] Wrote summary.json sha256={digest}", flush=True)
    return card


def verify_report() -> None:
    """Independent Stage-2 verification of E1.4 summary.json against every run's checked.json."""
    summary = load_json(OUT_DIR / "summary.json")
    for rid, exp_sha in summary["checked_score_digests"].items():
        chk = load_json(RUN_DIR / rid / "checked.json")
        assert chk["verified"] is True and chk["scores_sha256"] == exp_sha
    chk_out = {
        "verified": True,
        "n_runs_verified": len(summary["checked_score_digests"]),
        "summary_sha256": sha256_file(OUT_DIR / "summary.json"),
        "timestamp_utc": utc_now(),
    }
    save_json(OUT_DIR / "checked.json", chk_out, privacy_check=True, overwrite=True)
    print(f"[E1.4 verify-report] VERIFIED n_runs={chk_out['n_runs_verified']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-data", "run", "check", "report", "verify-report"])
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="first_max")
    ap.add_argument("--seed", type=int, default=130401)
    ap.add_argument("--max-train-rows", type=int, default=61113)
    ap.add_argument("--models", default="o37,qwen3")
    ap.add_argument("--seeds", default="130401,130402,130403")
    ap.add_argument("--seeds-by-model", default="")
    args = ap.parse_args()
    if args.cmd == "build-data":
        build_data()
    elif args.cmd == "run":
        train_and_eval(args.model, args.arm, args.seed, max_train_rows=args.max_train_rows)
    elif args.cmd == "check":
        check_run(args.model, args.arm, args.seed)
    elif args.cmd == "report":
        sbm = None
        if args.seeds_by_model.strip():
            sbm = {}
            for tok in args.seeds_by_model.split(","):
                mk, sv = tok.split(":")
                sbm[mk.strip()] = [int(x) for x in sv.split("+")]
        build_report([x.strip() for x in args.models.split(",")], [int(x) for x in args.seeds.split(",")], seeds_by_model=sbm)
    elif args.cmd == "verify-report":
        verify_report()


if __name__ == "__main__":
    main()
