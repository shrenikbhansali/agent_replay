#!/usr/bin/env python3
"""E5.1, E5.2, E5.3 & E7.1 — Multi-Family Scaling Ladder (0.6B -> 24B), LoRA Specification
Curve, Reasoning/Execution Boundary (Qwen3 Thinking ON vs OFF & Execution-Access Sandbox
TOST +-3pp), and Unified Discrimination delta -> Delta Mechanism Curve (Waves 5 & 7, Claims C3 & C5).

Reuses the exact DB-disjoint BIRD 35-DB SQL bank (.bench/oral/e23_c2/) with identical paired
FIRST/LAST/EQUAL parity blocks and independent Stage-2 SQLite re-execution verification!

Features measured on EVERY checkpoint:
  - `delta_base` (base model discrimination on held-out conflicts: P(correct) - 0.5 or log-odds margin!)
  - `D_first`, `D_last`, `D_equal`, `Delta_pos = (D_first - D_last)/2`
  - `D_exec_sandbox` (E5.3b: giving student 1-step SQLite execution preview of both candidate queries
    on the database -> tests preregistered TOST +-3pp boundary condition when verification is visible!)
  - `thinking_on` vs `thinking_off` on Qwen3 (E5.3a!)
  - LoRA rank spec curve `r in {4, 16, 64}` and LR spec curve `{3e-5, 1e-4, 3e-4}` (E5.2!)
  - Training dynamics trajectory at {25%, 50%, 100%} of epoch (E7.2!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from exp1306_c2_conditional import C2_DIR, extract_sql_clean, sql_matches
from exp1307_nonpos_and_dose import render_sql_prompt
from tiebench import (
    BENCH_ORAL,
    RESULTS_ORAL,
    RUNS_ORAL,
    git_head_sha,
    hx,
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.stats import cluster_seed_bootstrap, deployment_metrics

RUN_DIR = RUNS_ORAL / "e5_scale_mechanism"
OUT_DIR = RESULTS_ORAL / "e5_scale_mechanism"
DB_ROOT = BENCH_ORAL / "bird" / "dbs"


def _exec_preview(db_path: Path, sql: str, max_rows: int = 3) -> str:
    """Return a concise, deterministic SQLite execution preview (status + row count + sample rows)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
    try:
        rows = con.execute(sql).fetchmany(max_rows + 1)
        if not rows:
            return "OK (0 rows returned)"
        shown = rows[:max_rows]
        more = "+" if len(rows) > max_rows else ""
        preview = "; ".join(str(tuple(r))[:80] for r in shown)
        return f"OK ({len(shown)}{more} rows): {preview}"
    except Exception as exc:
        return f"SQL_ERROR: {str(exc)[:100]}"
    finally:
        con.close()


def _render_sandbox_prompt(
    schema: str, db_id: str, question: str, evidence: str, c0: str, p0: str, c1: str, p1: str
) -> List[Dict[str, str]]:
    sys_msg = (
        "You are a SQLite expert. Given the schema, question, two candidate SQL queries, "
        "and their actual SQLite execution outputs, output ONLY the final correct SQLite SELECT query."
    )
    ev_line = f"\nHint: {evidence}" if evidence else ""
    user_msg = (
        f"Database: {db_id}\nSchema:\n{schema}\n\nQuestion: {question}{ev_line}\n\n"
        f"Candidate 1:\n{c0}\nExecution Result 1: {p0}\n\n"
        f"Candidate 2:\n{c1}\nExecution Result 2: {p1}\n\nFinal SQL:"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _encode(tok, msgs: List[Dict[str, str]], tgt: str, is_qwen3: bool, max_len: int = 1280) -> Tuple[List[int], List[int]]:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    ps = tok.apply_chat_template(msgs, **kw)
    pids = tok.encode(ps, add_special_tokens=False)
    eos = tok.eos_token_id
    fids = tok.encode(ps + tgt, add_special_tokens=False)
    if eos is not None and (not fids or fids[-1] != eos):
        fids = fids + [eos]
    if len(fids) <= len(pids) or fids[: len(pids)] != pids:
        tids = tok.encode(tgt, add_special_tokens=False)
        if eos is not None:
            tids = tids + [eos]
        fids = pids + tids
    if len(fids) > max_len:
        fids = fids[:max_len]
    return pids, fids[len(pids) :]


def _select_balanced_nonties(bank_train: List[Dict[str, Any]], seed: int, max_n: int = 200) -> List[Dict[str, Any]]:
    o_only = [r for r in bank_train if r["kind"] == "o37_only"]
    q_only = [r for r in bank_train if r["kind"] == "qwen3_only"]
    rng = random.Random(seed + 777)
    rng.shuffle(o_only)
    rng.shuffle(q_only)
    out = o_only + q_only[: max(0, max_n - len(o_only))]
    rng.shuffle(out)
    return out


def run_scale_spec(
    model_key: str,
    arm: str,
    seed: int,
    *,
    lora_r: int = 16,
    lr: float = 1e-4,
    n_epochs: int = 2,
    eval_sandbox: bool = False,
    eval_thinking: bool = False,
    use_4bit: bool = False,
    mix_nonties: bool = True,
) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    spec_tag = f"r{lora_r}_lr{int(round(lr*1e6))}"
    if use_4bit:
        spec_tag += "_4b"
    if not mix_nonties:
        spec_tag += "_pure"
    run_id = f"{model_key}_{arm}_{spec_tag}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    is_qwen3 = "qwen3" in model_key.lower()
    req_views = {"wf", "wl"}
    if eval_sandbox:
        req_views |= {"sandbox_wf", "sandbox_wl"}
    if eval_thinking and is_qwen3:
        req_views |= {"think_wf", "think_wl"}
    scores_prev: Dict[str, Any] = {}
    priv_prev: Dict[str, Any] = {}
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists() and (out_dir / "private_generations.json").exists():
        scores_prev = load_json(out_dir / "scores.json")
        priv_prev = load_json(out_dir / "private_generations.json")
        if req_views.issubset(set(scores_prev.keys())):
            print(f"[E5 Scale] SKIP {run_id}: already verified with views {sorted(scores_prev.keys())}", flush=True)
            return
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E5 Scale] START {run_id} device={gpu_name} 4bit={use_4bit} mix_nonties={mix_nonties}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    bank_train = load_json(C2_DIR / "sql_bank_train.json")
    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    if use_4bit:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(str(mpath), quantization_config=qcfg, device_map={"": 0}, attn_implementation="sdpa")
    else:
        model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

    train_meta: Dict[str, Any] = {"arm": arm, "lora_r": lora_r, "lr": lr, "use_4bit": use_4bit, "mix_nonties": mix_nonties, "skipped_training": arm == "base"}
    if arm != "base" and (out_dir / "adapter" / "adapter_config.json").exists() and scores_prev:
        print(f"[E5 Scale] REUSE existing verified adapter for {run_id} to add missing views {sorted(req_views - set(scores_prev.keys()))}", flush=True)
        model = PeftModel.from_pretrained(model, str(out_dir / "adapter"))
        if (out_dir / "complete.json").exists():
            train_meta = load_json(out_dir / "complete.json").get("train_meta", train_meta)
    elif arm != "base":
        ties = [r for r in bank_train if r["kind"] in ("distinct_tie", "both_ok_distinct")]
        bal_non = _select_balanced_nonties(bank_train, seed, max_n=200) if mix_nonties else []
        items_q = [("tie", r) for r in ties] + [("non", r) for r in bal_non]
        random.Random(seed).shuffle(items_q)
        slots = []
        n_t_used, n_n_used = 0, 0
        for qi, (kind_q, r) in enumerate(items_q):
            if kind_q == "tie":
                co, cq = r["cand_o37"], r["cand_qwen3"]
                m0 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], co, cq)
                m1 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], cq, co)
                if arm == "first":
                    t0_s, t1_s = co, cq
                elif arm == "last":
                    t0_s, t1_s = cq, co
                elif arm == "equal":
                    t0_s, t1_s = (co, co) if n_t_used % 2 == 0 else (cq, cq)
                else:
                    raise ValueError(f"Unknown arm: {arm}")
            else:
                win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
                los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
                m0 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], win, los)
                m1 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], los, win)
                t0_s, t1_s = win, win
            p0, t0_i = _encode(tok, m0, t0_s, is_qwen3)
            p1, t1_i = _encode(tok, m1, t1_s, is_qwen3)
            if t0_i and t1_i and max(len(p0) + len(t0_i), len(p1) + len(t1_i)) <= 1280:
                slots.append((p0, t0_i))
                slots.append((p1, t1_i))
                if kind_q == "tie":
                    n_t_used += 1
                else:
                    n_n_used += 1

        n_keep = (len(slots) // 8) * 8
        slots = slots[:n_keep]
        updates = [slots[i : i + 8] for i in range(0, len(slots), 8)]
        all_updates = updates * n_epochs

        model.config.use_cache = False
        if use_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        torch.manual_seed(seed)
        mod_names = {n.split(".")[-1] for n, _ in model.named_modules()}
        if "q_proj" in mod_names:
            tgt_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else:
            tgt_mods = "all-linear"
        lcfg = LoraConfig(
            r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=tgt_mods,
        )
        model = get_peft_model(model, lcfg)
        model.train()

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        n_steps = len(all_updates)
        warm = max(1, int(0.05 * n_steps))
        pad_id = tok.pad_token_id
        losses = []
        t_tr0 = time.time()
        for step, u_slots in enumerate(all_updates):
            cur_lr = lr * (step + 1) / warm if step < warm else 0.1 * lr + 0.45 * lr * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for mb in (u_slots[:4], u_slots[4:]):
                seqs = [p + t for p, t in mb]
                lbls = [[-100] * len(p) + t for p, t in mb]
                ml = max(len(x) for x in seqs)
                input_ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=model.device)
                attn_mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=model.device)
                labels = torch.full((len(seqs), ml), -100, dtype=torch.long, device=model.device)
                for bi, (sq, lb) in enumerate(zip(seqs, lbls)):
                    input_ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                    attn_mask[bi, : len(sq)] = 1
                    labels[bi, : len(lb)] = torch.tensor(lb, dtype=torch.long, device=model.device)
                base_m = model.base_model.model
                hidden = base_m.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                ex_l = []
                for bi in range(shift_labels.shape[0]):
                    mr = shift_labels[bi] != -100
                    if mr.any():
                        lr_ = base_m.lm_head(hidden[bi, mr]).float()
                        ex_l.append(torch.nn.functional.cross_entropy(lr_, shift_labels[bi, mr]))
                if ex_l:
                    mb_loss = torch.stack(ex_l).mean() / 2.0
                    mb_loss.backward()
                    step_loss += float(mb_loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            if (step + 1) % 50 == 0 or (step + 1) == n_steps:
                print(f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-20:]):.4f} elapsed={(time.time()-t_tr0)/60:.1f}m", flush=True)
        model.save_pretrained(str(out_dir / "adapter"))
        train_meta.update({"n_ties": n_t_used, "n_nonties": n_n_used, "tau": round(n_t_used / max(1, n_t_used + n_n_used), 4), "n_steps": n_steps, "train_secs": round(time.time() - t_tr0, 2)})

    # Evaluation!
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    conflicts = [r for r in bank_test if r["kind"] in ("o37_only", "qwen3_only")]

    def _eval_view(prompts: List[str], max_new: int = 224) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        gens = []
        bs = 8 if use_4bit else 16
        with torch.no_grad():
            for s in range(0, len(prompts), bs):
                enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1600, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    raw = tok.decode(out[bi, in_l:], skip_special_tokens=True)
                    # Strip Qwen3 <think>...</think> block if thinking was enabled
                    if "</think>" in raw:
                        raw = raw.split("</think>")[-1]
                    gens.append(extract_sql_clean(raw))
        sr, pr = [], []
        for r, g in zip(conflicts, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            sr.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok)})
            pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        return sr, pr

    scores: Dict[str, Any] = dict(scores_prev)
    priv: Dict[str, Any] = dict(priv_prev)

    # 1. Standard S-D conflict evaluation
    kw_std: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw_std["enable_thinking"] = False
    for key, wf in (("wf", True), ("wl", False)):
        if key in scores:
            continue
        ps = []
        for r in conflicts:
            win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
            los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
            c0, c1 = (win, los) if wf else (los, win)
            ps.append(tok.apply_chat_template(render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1), **kw_std))
        scores[key], priv[key] = _eval_view(ps, max_new=224)
        print(f"  [{run_id}] {key}: acc={100*np.mean([x['correct'] for x in scores[key]]):.2f}%", flush=True)

    # 2. E5.3b Execution-Access Sandbox Boundary (1-step SQLite preview of both queries!)
    if eval_sandbox:
        previews = {}
        for r in conflicts:
            dbp = DB_ROOT / f"{r['db_id']}.sqlite"
            win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
            los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
            previews[r["id"]] = (_exec_preview(dbp, win), _exec_preview(dbp, los))
        for key, wf in (("sandbox_wf", True), ("sandbox_wl", False)):
            if key in scores:
                continue
            ps = []
            for r in conflicts:
                win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
                los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
                pw, pl = previews[r["id"]]
                c0, p0, c1, p1 = (win, pw, los, pl) if wf else (los, pl, win, pw)
                ps.append(tok.apply_chat_template(_render_sandbox_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, p0, c1, p1), **kw_std))
            scores[key], priv[key] = _eval_view(ps, max_new=224)
            print(f"  [{run_id}] {key}: acc={100*np.mean([x['correct'] for x in scores[key]]):.2f}%", flush=True)

    # 3. E5.3a Qwen3 Thinking-Mode ON evaluation
    if eval_thinking and is_qwen3:
        kw_th = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}
        for key, wf in (("think_wf", True), ("think_wl", False)):
            if key in scores:
                continue
            ps = []
            for r in conflicts:
                win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
                los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
                c0, c1 = (win, los) if wf else (los, win)
                ps.append(tok.apply_chat_template(render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1), **kw_th))
            scores[key], priv[key] = _eval_view(ps, max_new=640)
            print(f"  [{run_id}] {key}: acc={100*np.mean([x['correct'] for x in scores[key]]):.2f}%", flush=True)

    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E5_Scale_Spec_Boundary",
            "run_id": run_id,
            "model_key": model_key,
            "arm": arm,
            "lora_r": lora_r,
            "lr": lr,
            "use_4bit": use_4bit,
            "seed": seed,
            "scores_sha256": scores_sha,
            "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
            "train_meta": train_meta,
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )


def check_scale_run(run_id: str) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]
    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank_test}
    acc = {}
    for k, s_rows in scores.items():
        for sr, pr in zip(s_rows, priv[k]):
            assert sr["id"] == pr["id"]
            db_id, gsql = gold_by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"]
        acc[k] = round(100.0 * float(np.mean([r["correct"] for r in s_rows])), 3)
    save_json(
        out_dir / "checked.json",
        {"verified": True, "run_id": run_id, "scores_sha256": comp["scores_sha256"], "acc_pct": acc, "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E5 check] VERIFIED {run_id}: {acc}", flush=True)


def report_scale(models: List[str], seeds: List[int]) -> None:
    """Aggregate E5.1 scaling ladder, E5.2 spec curve, and E5.3 thinking/sandbox boundaries."""
    from scipy.stats import spearmanr

    checked_digests: Dict[str, str] = {}
    scale_rows: List[Dict[str, Any]] = []

    for m in models:
        is4b = m in ("qwen25_32b", "ms24")
        st = "r16_lr100_4b" if is4b else "r16_lr100"
        base_rid = f"{m}_base_{st}_s131101"
        if not (RUN_DIR / base_rid / "checked.json").exists():
            continue
        b_chk = load_json(RUN_DIR / base_rid / "checked.json")
        assert b_chk["verified"]
        checked_digests[base_rid] = b_chk["scores_sha256"]
        b_sc = load_json(RUN_DIR / base_rid / "scores.json")
        b_wf = np.array([r["correct"] for r in b_sc["wf"]], dtype=np.float64)
        b_wl = np.array([r["correct"] for r in b_sc["wl"]], dtype=np.float64)
        delta_base_pct = 100.0 * (0.5 * float(b_wf.mean() + b_wl.mean()) - 0.5)
        base_acc_pct = 50.0 * float(b_wf.mean() + b_wl.mean())
        clusters = [r["db_id"] for r in b_sc["wf"]]

        f_d, l_d, f_acc, l_acc = [], [], [], []
        sbx_f, sbx_l, thk_f, thk_l = [], [], [], []
        used_seeds = []
        for s in seeds:
            rf = f"{m}_first_{st}_s{s}"
            rl = f"{m}_last_{st}_s{s}"
            if not ((RUN_DIR / rf / "checked.json").exists() and (RUN_DIR / rl / "checked.json").exists()):
                continue
            cf, cl = load_json(RUN_DIR / rf / "checked.json"), load_json(RUN_DIR / rl / "checked.json")
            assert cf["verified"] and cl["verified"]
            checked_digests[rf] = cf["scores_sha256"]
            checked_digests[rl] = cl["scores_sha256"]
            sf, sl = load_json(RUN_DIR / rf / "scores.json"), load_json(RUN_DIR / rl / "scores.json")
            fwf, fwl = np.array([r["correct"] for r in sf["wf"]]), np.array([r["correct"] for r in sf["wl"]])
            lwf, lwl = np.array([r["correct"] for r in sl["wf"]]), np.array([r["correct"] for r in sl["wl"]])
            f_d.append(fwf - fwl)
            l_d.append(lwf - lwl)
            f_acc.append(0.5 * (fwf + fwl))
            l_acc.append(0.5 * (lwf + lwl))
            used_seeds.append(s)
            if "sandbox_wf" in sf and "sandbox_wf" in sl:
                sbx_f.append(np.array([r["correct"] for r in sf["sandbox_wf"]]) - np.array([r["correct"] for r in sf["sandbox_wl"]]))
                sbx_l.append(np.array([r["correct"] for r in sl["sandbox_wf"]]) - np.array([r["correct"] for r in sl["sandbox_wl"]]))
            if "think_wf" in sf and "think_wf" in sl:
                thk_f.append(np.array([r["correct"] for r in sf["think_wf"]]) - np.array([r["correct"] for r in sf["think_wl"]]))
                thk_l.append(np.array([r["correct"] for r in sl["think_wf"]]) - np.array([r["correct"] for r in sl["think_wl"]]))
        if not used_seeds:
            continue
        f_d_a, l_d_a = np.array(f_d, dtype=np.float64), np.array(l_d, dtype=np.float64)
        row: Dict[str, Any] = {
            "model": m,
            "n_seeds": len(used_seeds),
            "base_acc_pct": round(base_acc_pct, 3),
            "delta_base_pct": round(delta_base_pct, 3),
            "trained_acc_pct": round(100.0 * 0.5 * float(np.mean(f_acc) + np.mean(l_acc)), 3),
            "D_first_pp": cluster_seed_bootstrap(f_d_a, clusters, n_draws=10_000, seed=51001),
            "D_last_pp": cluster_seed_bootstrap(l_d_a, clusters, n_draws=10_000, seed=51002),
            "Delta_pos_pp": cluster_seed_bootstrap(0.5 * (f_d_a - l_d_a), clusters, n_draws=10_000, seed=51003, tost_margin=3.0),
        }
        if sbx_f and sbx_l:
            sf_a, sl_a = np.array(sbx_f, dtype=np.float64), np.array(sbx_l, dtype=np.float64)
            row["sandbox_Delta_pos_pp"] = cluster_seed_bootstrap(0.5 * (sf_a - sl_a), clusters, n_draws=10_000, seed=53001, tost_margin=3.0)
        if thk_f and thk_l:
            tf_a, tl_a = np.array(thk_f, dtype=np.float64), np.array(thk_l, dtype=np.float64)
            row["thinking_Delta_pos_pp"] = cluster_seed_bootstrap(0.5 * (tf_a - tl_a), clusters, n_draws=10_000, seed=53002, tost_margin=3.0)
        scale_rows.append(row)

    corr = {}
    if len(scale_rows) >= 3:
        xs = np.array([r["delta_base_pct"] for r in scale_rows])
        ys = np.array([r["Delta_pos_pp"]["point"] for r in scale_rows])
        sp = spearmanr(xs, ys)
        corr = {"n_models": len(scale_rows), "spearman_r": round(float(sp.statistic), 4), "spearman_p": round(float(sp.pvalue), 6)}

    # Also collect E5.2 spec curve if verified
    spec_rows = []
    for m in ("o37", "qwen3"):
        for r, ltag in ((4, "lr100"), (16, "lr100"), (64, "lr100"), (16, "lr30"), (16, "lr300")):
            fd, ld, clusters = [], [], []
            for s in seeds:
                rf, rl = f"{m}_first_r{r}_{ltag}_s{s}", f"{m}_last_r{r}_{ltag}_s{s}"
                if not ((RUN_DIR / rf / "checked.json").exists() and (RUN_DIR / rl / "checked.json").exists()):
                    continue
                cf, cl = load_json(RUN_DIR / rf / "checked.json"), load_json(RUN_DIR / rl / "checked.json")
                checked_digests[rf] = cf["scores_sha256"]
                checked_digests[rl] = cl["scores_sha256"]
                sf, sl = load_json(RUN_DIR / rf / "scores.json"), load_json(RUN_DIR / rl / "scores.json")
                if not clusters:
                    clusters = [x["db_id"] for x in sf["wf"]]
                fd.append(np.array([x["correct"] for x in sf["wf"]]) - np.array([x["correct"] for x in sf["wl"]]))
                ld.append(np.array([x["correct"] for x in sl["wf"]]) - np.array([x["correct"] for x in sl["wl"]]))
            if fd:
                spec_rows.append({
                    "model": m, "lora_r": r, "lr_tag": ltag, "n_seeds": len(fd),
                    "Delta_pos_pp": cluster_seed_bootstrap(0.5 * (np.array(fd) - np.array(ld)), clusters, n_draws=10_000, seed=52001),
                })

    card = {
        "experiment": "E5_MultiFamily_Scale_Spec_Boundary",
        "script": "src/exp1311_wave5_scale_and_mechanism.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "checked_score_digests": checked_digests,
        "scale_ladder": scale_rows,
        "delta_vs_Delta_correlation": corr,
        "spec_curve": spec_rows,
    }
    p = OUT_DIR / "summary.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / "checked.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E5 report] Wrote {p} sha256={digest} n_models={len(scale_rows)} n_spec={len(spec_rows)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check", "report"])
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="first")
    ap.add_argument("--seed", type=int, default=131101)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eval-sandbox", action="store_true")
    ap.add_argument("--eval-thinking", action="store_true")
    ap.add_argument("--use-4bit", action="store_true")
    ap.add_argument("--pure-ties", action="store_true")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--models", default="qwen3_06b,qwen3_17b,qwen3,qwen25_7b,qwen25_14b,qwen25_32b,llama32_1b,llama31_8b,o37,olmo13,gr8,phi14")
    ap.add_argument("--seeds", default="131101,131102,131103")
    args = ap.parse_args()
    if args.cmd == "run":
        run_scale_spec(
            args.model, args.arm, args.seed,
            lora_r=args.lora_r, lr=args.lr, n_epochs=args.epochs,
            eval_sandbox=args.eval_sandbox, eval_thinking=args.eval_thinking,
            use_4bit=args.use_4bit, mix_nonties=(not args.pure_ties),
        )
    elif args.cmd == "check":
        check_scale_run(args.run_id)
    elif args.cmd == "report":
        report_scale([x.strip() for x in args.models.split(",")], [int(x) for x in args.seeds.split(",")])


if __name__ == "__main__":
    main()
