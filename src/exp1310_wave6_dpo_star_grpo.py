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
        model = PeftModel.from_pretrained(base_model, init_adapter, adapter_name="default", is_trainable=True)
        model.load_adapter(init_adapter, adapter_name="ref", is_trainable=False)
        model.set_adapter("default")
        has_ref_adapter = True
    else:
        lcfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lcfg)
        has_ref_adapter = False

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
                    if has_ref_adapter:
                        model.set_adapter("ref")
                        with torch.no_grad():
                            lp_ref = _seq_logprob(model, pids, tids, mean_norm=True)
                        model.set_adapter("default")
                    else:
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


# ---------------------------------------------------------------------------
# E6.2 — 5-Round Iterated Self-Training (STaR / ReST-EM: logged vs redraw!)
# ---------------------------------------------------------------------------
def run_star(
    model_key: str,
    arm: str,
    seed: int,
    *,
    n_rounds: int = 5,
    k_rollouts: int = 4,
    n_train_q: int = 240,
) -> None:
    """5-round iterated self-training (STaR / ReST-EM) on BIRD 21 train DBs.

    At each round r = 1..5:
      1. Generate K=4 rollouts per train question from the round-(r-1) policy (prompt-only S-P!)
      2. Verify every rollout on SQLite; identify passing ties (>=2 distinct passing queries)
      3. Retain ONE passing target per tie according to `arm`:
         - `sp_shortest`: shortest passing SQL (verifier-invisible length tie-breaking)
         - `sp_longest` : longest passing SQL
         - `sp_random`  : fresh uniform random draw among passing SQLs
         - `sd_first`   : S-D 2-candidate mode keeping Slot 1 on ties (amplification test!)
         - `sd_redraw`  : S-D 2-candidate mode redrawing randomly on ties
      4. Refit fresh LoRA from base on round-r curated pool (standard ReST-EM / STaR!)
      5. Measure held-out 10-DB accuracy, length, diversity (unique passing/q), and D_pos^(r)!
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"star_{model_key}_{arm}_r{n_rounds}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E6.2 STaR] START {run_id} device={gpu_name} rounds={n_rounds} K={k_rollouts}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    bank_train = load_json(C2_DIR / "sql_bank_train.json")
    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kw_chat: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kw_chat["enable_thinking"] = False

    def _sp_msgs(r: Dict[str, Any]) -> List[Dict[str, str]]:
        ev = f"\nHint: {r['evidence']}" if r["evidence"] else ""
        return [
            {"role": "system", "content": "You are a SQLite expert. Output ONLY a single valid SQLite SELECT query solving the question."},
            {"role": "user", "content": f"Database: {r['db_id']}\nSchema:\n{schemas[r['db_id']]}\n\nQuestion: {r['question']}{ev}\n\nSQL:"},
        ]

    # Sample fixed subset of solvable train questions (n_train_q) for crisp 5-round STaR
    pool_q = [r for r in bank_train if r["kind"] in ("distinct_tie", "both_ok_distinct", "o37_only", "qwen3_only")]
    rng = random.Random(seed)
    rng.shuffle(pool_q)
    train_qs = pool_q[:n_train_q]
    test_qs = load_json(C2_DIR / "sql_test_qs.json")[:400]

    base_model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    cur_model = base_model
    is_sd = arm.startswith("sd_")

    rounds_scores: Dict[str, Any] = {}
    rounds_meta: List[Dict[str, Any]] = []
    pr_final: Dict[str, Any] = {}

    for rnd in range(1, n_rounds + 1):
        t_r0 = time.time()
        _enable_eval_mode(cur_model)
        tok.padding_side = "left"

        # 1. Sample K rollouts from cur_model on train_qs
        train_prompts = [tok.apply_chat_template(_sp_msgs(r), **kw_chat) for r in train_qs]
        curated_pairs: List[Tuple[List[int], List[int]]] = []
        n_pass_q, n_tie_q = 0, 0
        distinct_counts: List[int] = []

        for s in range(0, len(train_prompts), 16):
            batch_r = train_qs[s : s + 16]
            batch_p = train_prompts[s : s + 16]
            rep_p = [p for p in batch_p for _ in range(k_rollouts)]
            enc = tok(rep_p, return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(cur_model.device)
            in_l = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = cur_model.generate(
                    **enc, max_new_tokens=192, do_sample=True, temperature=0.8, top_p=0.95,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
            for bi, r in enumerate(batch_r):
                passing: List[str] = []
                seen_norm = set()
                for ki in range(k_rollouts):
                    sql_g = extract_sql_clean(tok.decode(gen[bi * k_rollouts + ki, in_l:], skip_special_tokens=True))
                    _, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", sql_g, r["gold_sql"])
                    if ok:
                        norm = " ".join(sql_g.split()).lower()
                        if norm not in seen_norm:
                            seen_norm.add(norm)
                            passing.append(sql_g)
                distinct_counts.append(len(passing))
                if not passing:
                    continue
                n_pass_q += 1
                if len(passing) >= 2:
                    n_tie_q += 1
                if not is_sd:
                    if arm == "sp_shortest":
                        tgt = min(passing, key=lambda x: (len(x), x))
                    elif arm == "sp_longest":
                        tgt = max(passing, key=lambda x: (len(x), x))
                    elif arm == "sp_random":
                        tgt = rng.choice(passing)
                    else:
                        raise ValueError(f"Unknown STaR arm: {arm}")
                    pids, tids = _encode(tok, _sp_msgs(r), tgt, model_key)
                    if tids:
                        curated_pairs.append((pids, tids))
                else:
                    # S-D 2-candidate mode: pair passing ties or (passing, failing)
                    if len(passing) >= 2:
                        c_a, c_b = passing[0], passing[1]
                        for ord_i, (c0, c1) in enumerate(((c_a, c_b), (c_b, c_a))):
                            msgs = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1)
                            tgt = c0 if arm == "sd_first" else rng.choice([c0, c1])
                            pids, tids = _encode(tok, msgs, tgt, model_key)
                            if tids:
                                curated_pairs.append((pids, tids))

        # 2. Refit fresh LoRA from base_model (ReST-EM / STaR standard reset!)
        if hasattr(cur_model, "unload"):
            base_model = cur_model.unload()
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()
        torch.manual_seed(seed + rnd)
        lcfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        cur_model = get_peft_model(base_model, lcfg)
        cur_model.train()

        rng.shuffle(curated_pairs)
        eff_bs = 8
        n_use = (len(curated_pairs) // eff_bs) * eff_bs
        batches = [curated_pairs[i : i + eff_bs] for i in range(0, n_use, eff_bs)] * 2
        opt = torch.optim.AdamW([p for p in cur_model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        pad_id = tok.pad_token_id
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            for s_mb in range(0, len(batch), 4):
                mb = batch[s_mb : s_mb + 4]
                seqs = [p + t for p, t in mb]
                lbls = [[-100] * len(p) + t for p, t in mb]
                ml = max(len(x) for x in seqs)
                inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=cur_model.device)
                att = torch.zeros((len(seqs), ml), dtype=torch.long, device=cur_model.device)
                lab = torch.full((len(seqs), ml), -100, dtype=torch.long, device=cur_model.device)
                for bi, (sq, lb) in enumerate(zip(seqs, lbls)):
                    inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=cur_model.device)
                    att[bi, : len(sq)] = 1
                    lab[bi, : len(lb)] = torch.tensor(lb, dtype=torch.long, device=cur_model.device)
                bm = cur_model.base_model.model
                h = bm.model(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[:, :-1, :]
                sl = lab[:, 1:]
                ex_l = []
                for bi in range(sl.shape[0]):
                    mr = sl[bi] != -100
                    if mr.any():
                        ex_l.append(torch.nn.functional.cross_entropy(bm.lm_head(h[bi, mr]).float(), sl[bi, mr]))
                if ex_l:
                    (torch.stack(ex_l).sum() / float(len(batch))).backward()
            torch.nn.utils.clip_grad_norm_(cur_model.parameters(), 1.0)
            opt.step()

        # 3. Evaluate round-r policy on held-out BIRD unseen DBs!
        _enable_eval_mode(cur_model)
        tok.padding_side = "left"
        if is_sd:
            sc_r, pr_r = _eval_bird_conflicts(cur_model, tok, model_key, bank_test, schemas)
            wf = 100.0 * np.mean([x["correct"] for x in sc_r["wf"]])
            wl = 100.0 * np.mean([x["correct"] for x in sc_r["wl"]])
            rounds_scores[f"round_{rnd}"] = sc_r
            if rnd == n_rounds:
                pr_final = pr_r
            rm = {"round": rnd, "n_pass_q": n_pass_q, "n_tie_q": n_tie_q, "mean_distinct_pass": round(float(np.mean(distinct_counts)), 3), "wf_pct": round(wf, 2), "wl_pct": round(wl, 2), "D_pos_pp": round(wf - wl, 2), "wall_secs": round(time.time() - t_r0, 1)}
            print(f"  [{run_id}] R{rnd} ties={n_tie_q} div={rm['mean_distinct_pass']:.2f} wf={wf:.2f}% wl={wl:.2f}% D={wf-wl:+.2f}pp", flush=True)
        else:
            ev_p = [tok.apply_chat_template(_sp_msgs(r), **kw_chat) for r in test_qs]
            gens = []
            with torch.no_grad():
                for s in range(0, len(ev_p), 32):
                    enc = tok(ev_p[s : s + 32], return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(cur_model.device)
                    in_l = enc["input_ids"].shape[1]
                    out = cur_model.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                    for bi in range(out.shape[0]):
                        gens.append(extract_sql_clean(tok.decode(out[bi, in_l:], skip_special_tokens=True)))
            sc_rows, pr_rows = [], []
            for r, g in zip(test_qs, gens):
                ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
                sc_rows.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok), "char_len": len(g)})
                pr_rows.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
            rounds_scores[f"round_{rnd}"] = {"sp_test": sc_rows}
            if rnd == n_rounds:
                pr_final = {"sp_test": pr_rows}
            acc = 100.0 * np.mean([x["correct"] for x in sc_rows])
            mlen = float(np.mean([x["char_len"] for x in sc_rows]))
            rm = {"round": rnd, "n_pass_q": n_pass_q, "n_tie_q": n_tie_q, "mean_distinct_pass": round(float(np.mean(distinct_counts)), 3), "acc_pct": round(acc, 2), "mean_chars": round(mlen, 1), "wall_secs": round(time.time() - t_r0, 1)}
            print(f"  [{run_id}] R{rnd} ties={n_tie_q} div={rm['mean_distinct_pass']:.2f} acc={acc:.2f}% mean_chars={mlen:.1f}", flush=True)
        rounds_meta.append(rm)

    cur_model.save_pretrained(str(out_dir / "adapter_final"))
    scores_sha = save_json(out_dir / "scores.json", rounds_scores, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", pr_final, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E6.2_STaR_5Round_SQL",
            "run_id": run_id,
            "model_key": model_key,
            "arm": arm,
            "n_rounds": n_rounds,
            "k_rollouts": k_rollouts,
            "seed": seed,
            "rounds_meta": rounds_meta,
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
    test_qs = load_json(C2_DIR / "sql_test_qs.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank_test}
    gold_by_id.update({r["id"]: (r["db_id"], r["gold_sql"]) for r in test_qs})
    if "step_0" in scores:
        final_sc = scores[f"step_{comp['n_steps']}"]
    elif f"round_{comp.get('n_rounds', 0)}" in scores:
        final_sc = scores[f"round_{comp['n_rounds']}"]
    else:
        final_sc = scores
    for k, s_rows in final_sc.items():
        for sr, pr in zip(s_rows, priv[k]):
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


def report_e6(mode: str, models: List[str], seeds: List[int]) -> None:
    """Aggregate verified Wave 6 runs (dpo, star, or grpo) with 10k DB-cluster x seed bootstrap."""
    checked_digests: Dict[str, str] = {}
    by_model: Dict[str, Any] = {}

    for m in models:
        if mode == "dpo":
            by_beta: Dict[str, Any] = {}
            for btag in ("b10", "b30"):
                arm_d: Dict[str, List[np.ndarray]] = {"first": [], "last": [], "equal": []}
                clusters: List[str] = []
                for s in seeds:
                    rf = f"dpo_{m}_first_{btag}_s{s}"
                    rl = f"dpo_{m}_last_{btag}_s{s}"
                    if (RUN_DIR / rf / "checked.json").exists() and (RUN_DIR / rl / "checked.json").exists():
                        for a, rid in (("first", rf), ("last", rl)):
                            chk = load_json(RUN_DIR / rid / "checked.json")
                            assert chk["verified"]
                            checked_digests[rid] = chk["scores_sha256"]
                            sc = load_json(RUN_DIR / rid / "scores.json")
                            if not clusters:
                                clusters = [r["db_id"] for r in sc["wf"]]
                            arm_d[a].append(np.array([r["correct"] for r in sc["wf"]]) - np.array([r["correct"] for r in sc["wl"]]))
                    re_ = f"dpo_{m}_equal_{btag}_s{s}"
                    if (RUN_DIR / re_ / "checked.json").exists():
                        chk = load_json(RUN_DIR / re_ / "checked.json")
                        assert chk["verified"]
                        checked_digests[re_] = chk["scores_sha256"]
                        sc = load_json(RUN_DIR / re_ / "scores.json")
                        if not clusters:
                            clusters = [r["db_id"] for r in sc["wf"]]
                        arm_d["equal"].append(np.array([r["correct"] for r in sc["wf"]]) - np.array([r["correct"] for r in sc["wl"]]))
                if arm_d["first"] and arm_d["last"]:
                    fm, lm = np.array(arm_d["first"], dtype=np.float64), np.array(arm_d["last"], dtype=np.float64)
                    entry: Dict[str, Any] = {
                        "n_seeds": len(fm),
                        "D_first_pp": cluster_seed_bootstrap(fm, clusters, n_draws=10_000, seed=61001),
                        "D_last_pp": cluster_seed_bootstrap(lm, clusters, n_draws=10_000, seed=61002),
                        "Delta_pos_pp": cluster_seed_bootstrap(0.5 * (fm - lm), clusters, n_draws=10_000, seed=61003),
                    }
                    if arm_d["equal"]:
                        entry["D_equal_pp"] = cluster_seed_bootstrap(np.array(arm_d["equal"], dtype=np.float64), clusters, n_draws=10_000, seed=61004, tost_margin=3.0)
                    by_beta[btag] = entry
            by_model[m] = by_beta

        elif mode == "star":
            arms_out: Dict[str, Any] = {}
            for a in ("sp_shortest", "sp_longest", "sp_random", "sd_first", "sd_redraw"):
                metas = []
                for s in seeds:
                    rid = f"star_{m}_{a}_r5_s{s}"
                    if not (RUN_DIR / rid / "checked.json").exists():
                        continue
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    metas.append(load_json(RUN_DIR / rid / "complete.json")["rounds_meta"])
                if metas:
                    by_r = []
                    for ri in range(len(metas[0])):
                        row = {"round": ri + 1, "n_seeds": len(metas)}
                        for k in ("mean_distinct_pass", "acc_pct", "mean_chars", "wf_pct", "wl_pct", "D_pos_pp"):
                            if k in metas[0][ri]:
                                row[k] = round(float(np.mean([mt[ri][k] for mt in metas])), 3)
                        by_r.append(row)
                    arms_out[a] = by_r
            by_model[m] = arms_out

        elif mode == "grpo":
            out_g: Dict[str, Any] = {}
            for init_l in ("first", "last", "equal", "base"):
                for sh in ("clean", "slot1_bonus", "len_penalty"):
                    step_d: Dict[str, List[np.ndarray]] = defaultdict(list)
                    clusters = []
                    for s in seeds:
                        rid = f"grpo_{m}_{init_l}_{sh}_s{s}"
                        if not (RUN_DIR / rid / "checked.json").exists():
                            continue
                        chk = load_json(RUN_DIR / rid / "checked.json")
                        assert chk["verified"]
                        checked_digests[rid] = chk["scores_sha256"]
                        sc = load_json(RUN_DIR / rid / "scores.json")
                        for sk, sv in sc.items():
                            if not clusters:
                                clusters = [r["db_id"] for r in sv["wf"]]
                            step_d[sk].append(np.array([r["correct"] for r in sv["wf"]]) - np.array([r["correct"] for r in sv["wl"]]))
                    if step_d:
                        out_g[f"{init_l}_{sh}"] = {
                            sk: cluster_seed_bootstrap(np.array(v, dtype=np.float64), clusters, n_draws=10_000, seed=63001, tost_margin=3.0)
                            for sk, v in sorted(step_d.items())
                        }
            by_model[m] = out_g

    card = {
        "experiment": f"E6_{mode.upper()}_SQL",
        "script": "src/exp1310_wave6_dpo_star_grpo.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "mode": mode,
        "models": models,
        "seeds": seeds,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    p = OUT_DIR / f"summary_{mode}.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / f"checked_{mode}.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E6 report] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dpo", "star", "grpo", "check", "report"])
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="first")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--init-label", default="base")
    ap.add_argument("--shaping", default="clean", choices=["clean", "slot1_bonus", "len_penalty"])
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=131001)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--mode", default="dpo", choices=["dpo", "star", "grpo"])
    ap.add_argument("--models", default="o37,qwen3")
    ap.add_argument("--seeds", default="131001,131002,131003")
    args = ap.parse_args()
    if args.cmd == "dpo":
        run_dpo(args.model, args.arm, args.seed, beta=args.beta)
    elif args.cmd == "star":
        run_star(args.model, args.arm, args.seed, n_rounds=args.rounds, k_rollouts=args.k_rollouts)
    elif args.cmd == "grpo":
        run_grpo(args.model, args.init_adapter, args.init_label, args.shaping, args.seed, n_steps=args.steps)
    elif args.cmd == "check":
        check_e6_run(args.run_id)
    elif args.cmd == "report":
        report_e6(args.mode, [x.strip() for x in args.models.split(",")], [int(x) for x in args.seeds.split(",")])


if __name__ == "__main__":
    main()
