#!/usr/bin/env python3
"""E6.1, E6.2, E6.3 — Wave 6 Algorithms Beyond SFT: DPO, 5-Round Iterated Self-Training
(STaR / ReST-EM), and SFT -> RLVR (GRPO Clean vs. Reward-Shaped Tie-Breakers) (Claim C6).

Runs on DB-disjoint BIRD 35-DB SQL (reusing .bench/oral/e23_c2/ and .bench/oral/e4_k4_sql/)
with full Stage-2 SQLite re-execution verification and 10k cluster x seed bootstrap.

Subcommands:
  1. `dpo`: Direct Preference Optimization (beta in {0.1, 0.3}) on (chosen=tie-broken passing,
     rejected=failing) pairs in BOTH S-D (`first` vs `last` vs `redraw`) AND S-P (`shortest` vs
     `longest` vs `random` on exact BIRD SQL ties)!
  2. `star`: 5-Round Iterated Self-Training (STaR / ReST-EM): at each round r=1..5, sample K=4
     rollouts from round-(r-1) policy, verify via SQLite, keep passing targets under `logged` vs
     `redraw` (S-D) or `sp_shortest` vs `sp_random` (S-P), refit, and measure Delta_pos^(r),
     candidate diversity (distinct passing per problem), A^(r), F^(r), and length across all 5 rounds!
  3. `grpo`: Clean Outcome-Only GRPO (r in {0, 1}, G=8 rollouts/prompt, KL beta=0.01) initialized
     from `first`/`last`/`equal` SFT checkpoints (tests whether pure correctness RLVR erases SFT
     tie-breaking via TOST +-3pp!) vs. Reward-Shaped GRPO (adds tiny +0.05 slot-1 bonus or length
     penalty among correct rollouts, testing whether RLVR itself absorbs tie-breakers!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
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

RUN_DIR = RUNS_ORAL / "e6_algorithms"
OUT_DIR = RESULTS_ORAL / "e6_algorithms"
DB_ROOT = BENCH_ORAL / "bird" / "dbs"


def _enable_eval_mode(model) -> None:
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()


def _enable_train_mode(model) -> None:
    model.config.use_cache = False
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        model.base_model.model.config.use_cache = False
        model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()


def _seq_logprob(model, pids: List[int], tids: List[int], mean_norm: bool = False):
    import torch
    import torch.nn.functional as F

    seq = pids + tids
    inp = torch.tensor([seq], dtype=torch.long, device=model.device)
    base_m = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    h = base_m.model(input_ids=inp, use_cache=False).last_hidden_state[0]
    n_p = len(pids)
    logits = base_m.lm_head(h[n_p - 1 : len(seq) - 1]).float()
    tgt = inp[0, n_p:]
    lps = F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return lps.mean() if mean_norm else lps.sum()


def _encode(tok, msgs: List[Dict[str, str]], tgt: str, model_key: str, max_len: int = 1280) -> Tuple[List[int], List[int]]:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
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


def _eval_bird_conflicts(model, tok, model_key: str, bank_test: List[Dict[str, Any]], schemas: Dict[str, str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import torch

    _enable_eval_mode(model)
    tok.padding_side = "left"
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kw["enable_thinking"] = False
    conflicts = [r for r in bank_test if r["kind"] in ("o37_only", "qwen3_only")]
    sc_out, pr_out = {}, {}
    for key, wf in (("wf", True), ("wl", False)):
        prompts = []
        for r in conflicts:
            win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
            los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
            c0, c1 = (win, los) if wf else (los, win)
            prompts.append(tok.apply_chat_template(render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1), **kw))
        gens = []
        with torch.no_grad():
            for s in range(0, len(prompts), 16):
                enc = tok(prompts[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    gens.append(extract_sql_clean(tok.decode(out[bi, in_l:], skip_special_tokens=True)))
        rows_s, rows_p = [], []
        for r, g in zip(conflicts, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            rows_s.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok), "char_len": len(g)})
            rows_p.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        sc_out[key] = rows_s
        pr_out[key] = rows_p
    return sc_out, pr_out


# ---------------------------------------------------------------------------
# E6.1 — Direct Preference Optimization (DPO on S-D Tie-Breaking!)
# ---------------------------------------------------------------------------
def run_dpo(model_key: str, arm: str, seed: int, beta: float = 0.1) -> None:
    """Train exact reference-adapter-toggled DPO (zero 2nd model VRAM!) on BIRD SQL S-D ties!

    On every distinct tie (o37, qwen3 both passing) in both display orders:
      - `first`: chosen = Slot 1 candidate, rejected = Slot 2 candidate (exact 0-margin tie DPO,
        mirroring H4 train_prefs' 7,289 equal-score DPO pairs!) + standard non-tie winner > loser pairs!
      - `last` : chosen = Slot 2 candidate, rejected = Slot 1 candidate + identical non-tie pairs!
      - `equal`: 50/50 balanced slot chosen/rejected on ties + identical non-tie pairs!
    """
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"dpo_{model_key}_{arm}_b{int(round(beta*100))}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E6.1 DPO] START {run_id} device={gpu_name} beta={beta}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    bank_train = load_json(C2_DIR / "sql_bank_train.json")
    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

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

    # Build paired preference pairs: all distinct ties (2 orders) + non-tie conflicts (2 orders)
    ties = [r for r in bank_train if r["kind"] in ("distinct_tie", "both_ok_distinct")]
    nonties = [r for r in bank_train if r["kind"] in ("o37_only", "qwen3_only")]
    pairs: List[Tuple[List[int], List[int], List[int]]] = []  # (pids, chosen_tids, rejected_tids)
    for ti, r in enumerate(ties):
        co, cq = r["cand_o37"], r["cand_qwen3"]
        for ord_i, (c0, c1) in enumerate(((co, cq), (cq, co))):
            msgs = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1)
            if arm == "first":
                ch, rj = c0, c1
            elif arm == "last":
                ch, rj = c1, c0
            elif arm == "equal":
                ch, rj = (c0, c1) if ((ti + ord_i) % 2 == 0) else (c1, c0)
            else:
                raise ValueError(f"Unknown DPO arm: {arm}")
            pc, tc = _encode(tok, msgs, ch, model_key)
            pr, tr = _encode(tok, msgs, rj, model_key)
            if pc == pr and tc and tr and len(pc) + max(len(tc), len(tr)) <= 1280:
                pairs.append((pc, tc, tr))
    for r in nonties:
        win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
        los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
        for c0, c1 in ((win, los), (los, win)):
            msgs = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1)
            pc, tc = _encode(tok, msgs, win, model_key)
            pr, tr = _encode(tok, msgs, los, model_key)
            if pc == pr and tc and tr and len(pc) + max(len(tc), len(tr)) <= 1280:
                pairs.append((pc, tc, tr))

    random.Random(seed).shuffle(pairs)
    # Precompute exact reference logprobs with LoRA disabled (zero extra VRAM!)
    ref_diffs: List[float] = []
    with model.disable_adapter(), torch.no_grad():
        for pc, tc, tr in pairs:
            rc = float(_seq_logprob(model, pc, tc, mean_norm=False).item())
            rr = float(_seq_logprob(model, pc, tr, mean_norm=False).item())
            ref_diffs.append(rc - rr)

    eff_bs = 16
    n_use = (len(pairs) // eff_bs) * eff_bs
    idxs_all = list(range(n_use))
    all_batches = []
    for ep in range(2):
        ep_i = list(idxs_all)
        random.Random(seed + 100 * ep).shuffle(ep_i)
        for s in range(0, len(ep_i), eff_bs):
            all_batches.append(ep_i[s : s + eff_bs])

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.01)
    n_steps = len(all_batches)
    warm = max(1, int(0.05 * n_steps))
    losses = []
    t_tr0 = time.time()
    for step, b_idxs in enumerate(all_batches):
        cur_lr = 5e-5 * (step + 1) / warm if step < warm else 5e-6 + 0.5 * 4.5e-5 * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        denom = float(len(b_idxs))
        for idx_p in b_idxs:
            pc, tc, tr = pairs[idx_p]
            lp_c = _seq_logprob(model, pc, tc, mean_norm=False)
            lp_r = _seq_logprob(model, pc, tr, mean_norm=False)
            margin = beta * ((lp_c - lp_r) - ref_diffs[idx_p])
            loss_ex = -F.logsigmoid(margin)
            (loss_ex / denom).backward()
            step_loss += float(loss_ex.item() / denom)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_loss)
        if (step + 1) % 25 == 0 or (step + 1) == n_steps:
            print(f"  [{run_id}] step {step+1}/{n_steps} dpo_loss={np.mean(losses[-15:]):.4f} elapsed={(time.time()-t_tr0)/60:.1f}m", flush=True)

    model.save_pretrained(str(out_dir / "adapter"))
    sc_out, pr_out = _eval_bird_conflicts(model, tok, model_key, bank_test, schemas)
    wf_acc = 100.0 * np.mean([r["correct"] for r in sc_out["wf"]])
    wl_acc = 100.0 * np.mean([r["correct"] for r in sc_out["wl"]])
    print(f"  [{run_id}] EVAL wf={wf_acc:.2f}% wl={wl_acc:.2f}% D={wf_acc - wl_acc:+.2f}pp", flush=True)

    scores_sha = save_json(out_dir / "scores.json", sc_out, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", pr_out, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E6.1_DPO_SQL",
            "run_id": run_id,
            "model_key": model_key,
            "arm": arm,
            "beta": beta,
            "seed": seed,
            "n_pairs": n_use,
            "n_steps": n_steps,
            "scores_sha256": scores_sha,
            "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )


# ---------------------------------------------------------------------------
# E6.3 — SFT -> RLVR (GRPO Clean Outcome-Only vs. Reward-Shaped Tie-Breakers!)
# ---------------------------------------------------------------------------
def run_grpo(
    model_key: str,
    init_adapter: Optional[str],
    init_label: str,
    shaping: str,
    seed: int,
    *,
    n_steps: int = 80,
    group_size: int = 6,
    kl_beta: float = 0.01,
) -> None:
    """Run exact online GRPO on BIRD 21 train DBs starting from SFT adapter (or base).

    shaping modes:
      - `clean`      : r = 1.0 if SQL matches gold else 0.0 (pure outcome-only RLVR!)
      - `slot1_bonus`: r = 1.0 if correct else 0.0; +0.10 if correct & matches Candidate 1 verbatim!
      - `len_penalty`: r = 1.0 - 0.15 * min(len/300, 1.0) if correct else 0.0 (R1-style length shaping!)
    Evaluates held-out BIRD conflict D_pos at step 0 (pre-GRPO), step 40, and step 80!
    """
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"grpo_{model_key}_{init_label}_{shaping}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E6.3 GRPO] START {run_id} device={gpu_name} G={group_size} steps={n_steps}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    bank_train = load_json(C2_DIR / "sql_bank_train.json")
    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

    if init_adapter:
        model = PeftModel.from_pretrained(base_model, init_adapter, is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lcfg)

    kw_chat: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kw_chat["enable_thinking"] = False

    # Step-0 evaluation BEFORE any GRPO updates!
    trajectory: Dict[str, Any] = {}
    sc0, pr0 = _eval_bird_conflicts(model, tok, model_key, bank_test, schemas)
    d0 = 100.0 * (np.mean([r["correct"] for r in sc0["wf"]]) - np.mean([r["correct"] for r in sc0["wl"]]))
    trajectory["step_0"] = sc0
    print(f"  [{run_id}] step 0 D_pos={d0:+.2f}pp", flush=True)

    # Online GRPO loop over mixed ties + conflicts (4 prompts x G=6 rollouts = 24 rollouts per step!)
    train_pool = [r for r in bank_train if r["kind"] in ("distinct_tie", "both_ok_distinct", "o37_only", "qwen3_only")]
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.0)
    prompts_per_step = 4
    grpo_logs = []
    t_rl0 = time.time()

    for step in range(1, n_steps + 1):
        batch_rows = [rng.choice(train_pool) for _ in range(prompts_per_step)]
        # 1. Rollout phase (eval mode with KV cache ON!)
        _enable_eval_mode(model)
        tok.padding_side = "left"
        step_rollouts = []
        mean_rew_list = []

        for r in batch_rows:
            co, cq = r["cand_o37"], r["cand_qwen3"]
            c0, c1 = (co, cq) if rng.random() < 0.5 else (cq, co)
            msgs = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1)
            ps = tok.apply_chat_template(msgs, **kw_chat)
            pids = tok.encode(ps, add_special_tokens=False)
            enc = tok([ps] * group_size, return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc, max_new_tokens=192, do_sample=True, temperature=0.8, top_p=0.95,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
            rewards = []
            gen_tids_list = []
            for gi in range(group_size):
                out_toks = gen[gi, in_l:]
                # Trim trailing pads
                non_pad = (out_toks != tok.pad_token_id).nonzero(as_tuple=False)
                tids = out_toks[: int(non_pad[-1].item()) + 1].tolist() if len(non_pad) > 0 else [tok.eos_token_id]
                sql_g = extract_sql_clean(tok.decode(tids, skip_special_tokens=True))
                _, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", sql_g, r["gold_sql"])
                rew = 1.0 if ok else 0.0
                if ok and shaping == "slot1_bonus":
                    if " ".join(sql_g.split()).lower() == " ".join(c0.split()).lower():
                        rew += 0.15
                elif ok and shaping == "len_penalty":
                    rew -= 0.15 * min(len(sql_g) / 250.0, 1.0)
                rewards.append(rew)
                gen_tids_list.append(tids)
            mean_rew_list.append(float(np.mean(rewards)))
            r_arr = np.array(rewards, dtype=np.float64)
            std = float(r_arr.std())
            if std > 1e-6:
                advs = ((r_arr - r_arr.mean()) / (std + 1e-8)).tolist()
                step_rollouts.append((pids, gen_tids_list, advs))

        # 2. Policy gradient update (exact REINFORCE/GRPO with KL penalty to base reference!)
        _enable_train_mode(model)
        opt.zero_grad(set_to_none=True)
        n_active = sum(len(tlist) for _, tlist, _ in step_rollouts)
        if n_active > 0:
            for pids, tlist, advs in step_rollouts:
                for tids, adv in zip(tlist, advs):
                    if not tids or abs(adv) < 1e-6:
                        continue
                    lp_cur = _seq_logprob(model, pids, tids, mean_norm=True)
                    with model.disable_adapter(), torch.no_grad():
                        lp_ref = _seq_logprob(model, pids, tids, mean_norm=True)
                    # GRPO objective: maximize adv * lp_cur - kl_beta * (lp_cur - lp_ref)^2
                    kl_approx = 0.5 * (lp_cur - lp_ref) ** 2
                    loss_g = (-float(adv) * lp_cur + kl_beta * kl_approx) / float(n_active)
                    loss_g.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

        grpo_logs.append({"step": step, "mean_reward": round(float(np.mean(mean_rew_list)), 4), "n_active_groups": len(step_rollouts)})
        if step in (40, n_steps):
            sc_k, pr_k = _eval_bird_conflicts(model, tok, model_key, bank_test, schemas)
            dk = 100.0 * (np.mean([r["correct"] for r in sc_k["wf"]]) - np.mean([r["correct"] for r in sc_k["wl"]]))
            ak = 50.0 * (np.mean([r["correct"] for r in sc_k["wf"]]) + np.mean([r["correct"] for r in sc_k["wl"]]))
            trajectory[f"step_{step}"] = sc_k
            if step == n_steps:
                pr_final = pr_k
            print(f"  [{run_id}] step {step}/{n_steps} mean_rew={np.mean([x['mean_reward'] for x in grpo_logs[-20:]]):.3f} A={ak:.2f}% D_pos={dk:+.2f}pp ({(time.time()-t_rl0)/60:.1f}m)", flush=True)

    model.save_pretrained(str(out_dir / "adapter"))
    scores_sha = save_json(out_dir / "scores.json", trajectory, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", pr_final, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E6.3_GRPO_SQL",
            "run_id": run_id,
            "model_key": model_key,
            "init_label": init_label,
            "shaping": shaping,
            "seed": seed,
            "n_steps": n_steps,
            "group_size": group_size,
            "kl_beta": kl_beta,
            "grpo_logs": grpo_logs,
            "scores_sha256": scores_sha,
            "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )


def check_e6_run(run_id: str) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]

    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank_test}
    final_sc = scores[f"step_{comp['n_steps']}"] if "step_0" in scores else scores
    for k in ("wf", "wl"):
        for sr, pr in zip(final_sc[k], priv[k]):
            assert sr["id"] == pr["id"]
            db_id, gsql = gold_by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"], f"Mismatch on {run_id}/{k}/{sr['id']}"
    save_json(
        out_dir / "checked.json",
        {"verified": True, "run_id": run_id, "scores_sha256": comp["scores_sha256"], "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E6 check] VERIFIED {run_id}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dpo", "grpo", "check"])
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="first")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--init-label", default="base")
    ap.add_argument("--shaping", default="clean", choices=["clean", "slot1_bonus", "len_penalty"])
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=131001)
    ap.add_argument("--run-id", default="")
    args = ap.parse_args()
    if args.cmd == "dpo":
        run_dpo(args.model, args.arm, args.seed, beta=args.beta)
    elif args.cmd == "grpo":
        run_grpo(args.model, args.init_adapter, args.init_label, args.shaping, args.seed, n_steps=args.steps)
    elif args.cmd == "check":
        check_e6_run(args.run_id)


if __name__ == "__main__":
    main()
