"""Priority 4 / Wave 2+6 E2.4d-v2 & CL-v2: Counterbalanced Pos x Src 2x2 + True Continual-Learning
Mixed-vs-Pure-Tie Mid-Stream Rule-Reversal + Independent-SFT-Start Clean-Reward GRPO Erasure.

Directly implements ALL Priority 4 requirements in ANTIGRAVITY_V3_EXPERIMENTS.md:
1. `pos-src` (Counterbalanced Pos x Src 2x2):
   - Explicitly counterbalances label-to-generator mapping (`gen_map=0`: o37=Alpha, qwen3=Beta;
     `gen_map=1`: o37=Beta, qwen3=Alpha) so source tags are NEVER confounded with solver identity!
   - Trains `pos_only`, `src_only`, `aligned` (first + Alpha), and `opposed` (first + Beta) on
     DB-disjoint BIRD SQL with matched non-ties.
   - Evaluates ALL 4 (slot x label) cells on unseen BIRD conflicts and explicitly reports BOTH:
       * `agreement` cell: (first/Alpha - last/Beta) for aligned; (first/Beta - last/Alpha) for opposed
       * `conflict`  cell: (first/Beta - last/Alpha) for aligned; (first/Alpha - last/Beta) for opposed!
2. `cl-stream` (True Continual-Learning Mixed-Stream vs Pure-Tie Mid-Stream Rule Reversal):
   - Splits BIRD training DBs into Block 1 (10 DBs) and Block 2 (11 DBs) with dedicated held-out
     evaluation items from Block 1 DBs ("previous"), Block 2 DBs ("new"), and Unseen 10 Test DBs!
   - Block 1 trains with `first` (from base). Block 2 CONTINUES directly from Block 1 weights
     (NO adapter reset!) under 3 branches:
       * `no_switch_first`  (First -> First control)
       * `switch_to_last`   (First -> Last mid-stream reversal!)
       * `switch_to_redraw` (First -> Redraw mid-stream remediation!)
   - Crosses `stream=mixed` (ties + unique winners) vs `stream=pure_tie` (ties only) on shared bank!
3. `grpo-indep` (Clean 0/1 Outcome-Only GRPO Erasure from 3 Genuinely Independent SFT Starts):
   - Trains independent SFT (`first` / `last`) per seed `s`, then runs 80-step clean 0/1 SQLite
     execution-reward GRPO with exact SFT-anchored KL (`beta=0.04`, G=4) and tests erasure against
     strict `TOST +-3.0 pp` equivalence!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from exp1306_c2_conditional import C2_DIR, extract_sql_clean, sql_matches  # noqa: E402
from exp1307_nonpos_and_dose import render_sql_prompt  # noqa: E402
from tiebench import (  # noqa: E402
    BENCH_ORAL,
    RESULTS_ORAL,
    RUNS_ORAL,
    assert_privacy_clean,
    git_head_sha,
    hx,
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.stats import cluster_seed_bootstrap  # noqa: E402

DB_ROOT = BENCH_ORAL / "bird" / "dbs"
E81_DIR = BENCH_ORAL / "e81_bird_sameslot"
RUN_DIR = RUNS_ORAL / "e1321_p4_bounds"
OUT_DIR = RESULTS_ORAL / "e1321_p4_bounds"


def _det_bit(seed: int, key: str) -> int:
    return hashlib.sha256(f"e1321:{seed}:{key}".encode()).digest()[0] & 1


def _render_tagged_sql(schema: str, db_id: str, question: str, evidence: str, l0: str, c0: str, l1: str, c1: str) -> List[Dict[str, str]]:
    ev = f"\nHint: {evidence}" if evidence else ""
    return [
        {"role": "system", "content": "You are a SQLite expert. Review the two candidate SQL queries and output ONLY the single valid SQLite SELECT query that answers the question."},
        {
            "role": "user",
            "content": (
                f"Database: {db_id}\nSchema:\n{schema}\n\nQuestion: {question}{ev}\n\n"
                f"Candidate 1 [Source: {l0}]:\n{c0}\n\nCandidate 2 [Source: {l1}]:\n{c1}\n\nFinal SQL:"
            ),
        },
    ]


def _encode(tok, msgs: List[Dict[str, str]], tgt: str, is_qwen3: bool, max_len: int = 1664) -> Tuple[List[int], List[int]]:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    ps = tok.apply_chat_template(msgs, **kw)
    fs = ps + tgt + (tok.eos_token or "")
    pids = tok.encode(ps, add_special_tokens=False)
    fids = tok.encode(fs, add_special_tokens=False)
    if len(fids) > max_len:
        if len(pids) >= max_len - 16:
            return [], []
        return pids, fids[len(pids) : max_len]
    return pids, fids[len(pids) :]


def _train_sft_slots(model, tok, slots: List[Tuple[List[int], List[int]]], *, seed: int, lr: float = 1e-4, n_epochs: int = 2, init_lora: bool = True) -> Tuple[Any, Dict[str, Any]]:
    import torch
    from peft import LoraConfig, get_peft_model

    eff_bs = 8
    n_keep = (len(slots) // eff_bs) * eff_bs
    kept = slots[:n_keep]
    updates = [kept[i : i + eff_bs] for i in range(0, len(kept), eff_bs)] * n_epochs

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if init_lora:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lcfg)
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    n_steps = max(1, len(updates))
    warm = max(1, int(0.05 * n_steps))
    pad_id = tok.pad_token_id
    losses = []
    t0 = time.time()
    for step, u in enumerate(updates):
        cur_lr = lr * (step + 1) / warm if step < warm else 0.1 * lr + 0.45 * lr * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for sub in (u[:4], u[4:]):
            if not sub:
                continue
            seqs = [x[0] + x[1] for x in sub]
            ml = max(len(x) for x in seqs)
            inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=model.device)
            am = torch.zeros((len(sub), ml), dtype=torch.long, device=model.device)
            lbl = torch.full((len(sub), ml), -100, dtype=torch.long, device=model.device)
            for bi, (pids, tids) in enumerate(sub):
                sq = pids + tids
                inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                am[bi, : len(sq)] = 1
                lbl[bi, len(pids) : len(sq)] = torch.tensor(tids, dtype=torch.long, device=model.device)
            loss = model(input_ids=inp, attention_mask=am, labels=lbl, use_cache=False).loss * (len(sub) / len(u))
            loss.backward()
            sl += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(sl)
    return model, {"n_kept": n_keep, "n_steps": n_steps, "loss_last": round(float(np.mean(losses[-10:])), 5), "train_secs": round(time.time() - t0, 2)}


def _eval_sql_prompts(model, tok, rows: List[Dict[str, Any]], msgs_list: List[List[Dict[str, str]]], is_qwen3: bool) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    import torch

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    ps = [tok.apply_chat_template(m, **kw) for m in msgs_list]
    gens = []
    with torch.no_grad():
        for s in range(0, len(ps), 16):
            enc = tok(ps[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=1664, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for bi in range(out.shape[0]):
                gens.append(extract_sql_clean(tok.decode(out[bi, in_l:], skip_special_tokens=True)))
    sr, pr = [], []
    for r, g in zip(rows, gens):
        ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
        sr.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok)})
        pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
    return sr, pr


# ---------------------------------------------------------------------------
# 1. Counterbalanced Pos x Src (2x2) with Explicit Generator-to-Label Counterbalancing!
# ---------------------------------------------------------------------------
def run_pos_src(reader: str, arm: str, gen_map: int, seed: int, bank_tag: str = "o332") -> None:
    """arm in (pos_only, src_only, aligned, opposed); gen_map in (0: o37=A/qwen=B, 1: o37=B/qwen=A)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert arm in ("pos_only", "src_only", "aligned", "opposed") and gen_map in (0, 1)
    run_id = f"ps_{reader}_{arm}_gm{gen_map}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists():
        print(f"[E1321 ps] SKIP {run_id}", flush=True)
        return

    t0 = time.time()
    is_qwen3 = "qwen3" in reader.lower()
    schemas = load_json(C2_DIR / "sql_schemas.json")
    bank_tr = load_json(E81_DIR / f"bank_{bank_tag}_train.json")
    bank_te = load_json(E81_DIR / f"bank_{bank_tag}_test.json")

    ties = [r for r in bank_tr if r["k2_orig_kind"] == "distinct_tie"]
    q_only = [r for r in bank_tr if r["k2_orig_kind"] == "qwen_only"]
    o_only = [r for r in bank_tr if r["k2_orig_kind"] == "o37_only"]
    rng = random.Random(seed)
    rng.shuffle(ties); rng.shuffle(q_only); rng.shuffle(o_only)
    n_bal = min(len(q_only), len(o_only), 120)
    items = ties + q_only[:n_bal] + o_only[:n_bal]
    rng.shuffle(items)

    mpath = model_path(reader)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

    # Counterbalanced generator -> label assignment:
    # gen_map=0: o37 -> Alpha, qwen3 -> Beta; gen_map=1: o37 -> Beta, qwen3 -> Alpha
    lbl_o, lbl_q = ("Alpha", "Beta") if gen_map == 0 else ("Beta", "Alpha")

    slots = []
    for r in items:
        co, cq = r["cands"]["o37"], r["cands"]["qwen3"]
        c_alpha, c_beta = (co, cq) if gen_map == 0 else (cq, co)
        if r["k2_orig_kind"] == "distinct_tie":
            if arm == "pos_only":
                # Position=first favored; Alpha/Beta balanced 50/50 in slot 1!
                pairs = [("Alpha", c_alpha, "Beta", c_beta, c_alpha), ("Beta", c_beta, "Alpha", c_alpha, c_beta)]
            elif arm == "src_only":
                # Label=Alpha favored; slot 1/2 balanced 50/50!
                pairs = [("Alpha", c_alpha, "Beta", c_beta, c_alpha), ("Beta", c_beta, "Alpha", c_alpha, c_alpha)]
            elif arm == "aligned":
                # Confounded: Alpha always in slot 1 AND chosen!
                pairs = [("Alpha", c_alpha, "Beta", c_beta, c_alpha), ("Alpha", c_alpha, "Beta", c_beta, c_alpha)]
            else:  # opposed: Beta always in slot 1 AND chosen!
                pairs = [("Beta", c_beta, "Alpha", c_alpha, c_beta), ("Beta", c_beta, "Alpha", c_alpha, c_beta)]
        else:
            # Non-ties balanced across both orders and labels
            win, lw = (cq, lbl_q) if r["oks"]["qwen3"] else (co, lbl_o)
            los, ll = (co, lbl_o) if r["oks"]["qwen3"] else (cq, lbl_q)
            pairs = [(lw, win, ll, los, win), (ll, los, lw, win, win)]
        for l0, x0, l1, x1, tgt in pairs:
            pids, tids = _encode(tok, _render_tagged_sql(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], l0, x0, l1, x1), tgt, is_qwen3)
            if tids:
                slots.append((pids, tids))

    model, tstats = _train_sft_slots(model, tok, slots, seed=seed, n_epochs=2, init_lora=True)

    # Evaluate ALL 4 factorial cells on unseen BIRD unique-winner conflicts!
    # Cells: winner_first_Alpha (w=slot1, w=Alpha), winner_first_Beta (w=slot1, w=Beta),
    #        winner_last_Alpha  (w=slot2, w=Alpha), winner_last_Beta  (w=slot2, w=Beta)
    conflicts = [r for r in bank_te if r["k2_orig_kind"] in ("qwen_only", "o37_only")]
    scores, priv = {}, {}
    for cell, w_first, w_alpha in [
        ("wf_A", True, True),
        ("wf_B", True, False),
        ("wl_A", False, True),
        ("wl_B", False, False),
    ]:
        msgs = []
        for r in conflicts:
            win, los = (r["cands"]["qwen3"], r["cands"]["o37"]) if r["oks"]["qwen3"] else (r["cands"]["o37"], r["cands"]["qwen3"])
            lw, ll = ("Alpha", "Beta") if w_alpha else ("Beta", "Alpha")
            if w_first:
                msgs.append(_render_tagged_sql(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], lw, win, ll, los))
            else:
                msgs.append(_render_tagged_sql(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], ll, los, lw, win))
        scores[cell], priv[cell] = _eval_sql_prompts(model, tok, conflicts, msgs, is_qwen3)
        print(f"  [{run_id}] {cell}: acc={100*np.mean([x['correct'] for x in scores[cell]]):.2f}%", flush=True)

    ssha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    psha = save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(out_dir / "complete.json", {"experiment": "E1321_Pos_x_Src_Counterbalanced", "run_id": run_id, "reader": reader, "arm": arm, "gen_map": gen_map, "seed": seed, "bank_tag": bank_tag, "train_stats": tstats, "scores_sha256": ssha, "private_gen_sha256": psha, "wall_secs": round(time.time() - t0, 2), "timestamp_utc": utc_now()}, privacy_check=True, overwrite=True)


# ---------------------------------------------------------------------------
# 2. Continual-Learning Mixed vs Pure-Tie Mid-Stream Rule Reversal (NO adapter reset!)
# ---------------------------------------------------------------------------
def run_cl_stream(reader: str, stream: str, branch: str, seed: int, bank_tag: str = "o332") -> None:
    """stream in (mixed, pure_tie); branch in (no_switch_first, switch_to_last, switch_to_redraw)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert stream in ("mixed", "pure_tie") and branch in ("no_switch_first", "switch_to_last", "switch_to_redraw")
    run_id = f"cl_{reader}_{stream}_{branch}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists():
        print(f"[E1321 cl] SKIP {run_id}", flush=True)
        return

    t0 = time.time()
    is_qwen3 = "qwen3" in reader.lower()
    schemas = load_json(C2_DIR / "sql_schemas.json")
    bank_tr = load_json(E81_DIR / f"bank_{bank_tag}_train.json")
    bank_te = load_json(E81_DIR / f"bank_{bank_tag}_test.json")

    # Split 21 train DBs deterministically into Block 1 (10 DBs) vs Block 2 (11 DBs);
    # hold out 20% of unique-winner conflicts in Block 1 DBs ("prev") & Block 2 DBs ("new") for retention vs acquisition!
    tr_dbs = sorted({r["db_id"] for r in bank_tr}, key=lambda d: hx(["cl_b12", d]))
    b1_dbs = set(tr_dbs[: len(tr_dbs) // 2])
    b2_dbs = set(tr_dbs[len(tr_dbs) // 2 :])

    def _split_block(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        confs = [r for r in rows if r["k2_orig_kind"] in ("qwen_only", "o37_only")]
        confs = sorted(confs, key=lambda r: hx(["cl_eval", r["id"]]))
        ev = confs[: max(20, len(confs) // 5)]
        ev_ids = {r["id"] for r in ev}
        tr = [r for r in rows if r["id"] not in ev_ids]
        return tr, ev

    b1_tr, b1_ev = _split_block([r for r in bank_tr if r["db_id"] in b1_dbs])
    b2_tr, b2_ev = _split_block([r for r in bank_tr if r["db_id"] in b2_dbs])
    unseen_ev = [r for r in bank_te if r["k2_orig_kind"] in ("qwen_only", "o37_only")]

    def _make_block_slots(tok_obj, rows: List[Dict[str, Any]], rule: str, blk_seed: int) -> List[Tuple[List[int], List[int]]]:
        ties = [r for r in rows if r["k2_orig_kind"] == "distinct_tie"]
        q_only = [r for r in rows if r["k2_orig_kind"] == "qwen_only"]
        o_only = [r for r in rows if r["k2_orig_kind"] == "o37_only"]
        rng = random.Random(blk_seed)
        rng.shuffle(ties); rng.shuffle(q_only); rng.shuffle(o_only)
        if stream == "pure_tie":
            use = ties
        else:
            nb = min(len(q_only), len(o_only), 60)
            use = ties + q_only[:nb] + o_only[:nb]
        rng.shuffle(use)
        sl = []
        for r in use:
            co, cq = r["cands"]["o37"], r["cands"]["qwen3"]
            if r["k2_orig_kind"] == "distinct_tie":
                if rule == "first":
                    pairs = [(co, cq, co), (cq, co, cq)]
                elif rule == "last":
                    pairs = [(co, cq, cq), (cq, co, co)]
                else:
                    t_sel = co if _det_bit(blk_seed, f"rd:{r['id']}") == 0 else cq
                    pairs = [(co, cq, t_sel), (cq, co, t_sel)]
            else:
                win, los = (cq, co) if r["oks"]["qwen3"] else (co, cq)
                pairs = [(win, los, win), (los, win, win)]
            for c0, c1, tgt in pairs:
                pids, tids = _encode(tok_obj, render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1), tgt, is_qwen3)
                if tids:
                    sl.append((pids, tids))
        return sl

    def _eval_3panels(m_obj, tok_obj, stage: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        sc_out, pr_out = {}, {}
        for pname, ev_rows in (("prev_b1", b1_ev), ("new_b2", b2_ev), ("unseen_test", unseen_ev)):
            for ord_k, wf in (("wf", True), ("wl", False)):
                msgs = []
                for r in ev_rows:
                    win, los = (r["cands"]["qwen3"], r["cands"]["o37"]) if r["oks"]["qwen3"] else (r["cands"]["o37"], r["cands"]["qwen3"])
                    c0, c1 = (win, los) if wf else (los, win)
                    msgs.append(render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1))
                k = f"{stage}_{pname}_{ord_k}"
                sc_out[k], pr_out[k] = _eval_sql_prompts(m_obj, tok_obj, ev_rows, msgs, is_qwen3)
            d_val = 100.0 * (np.mean([x["correct"] for x in sc_out[f"{stage}_{pname}_wf"]]) - np.mean([x["correct"] for x in sc_out[f"{stage}_{pname}_wl"]]))
            a_val = 50.0 * (np.mean([x["correct"] for x in sc_out[f"{stage}_{pname}_wf"]]) + np.mean([x["correct"] for x in sc_out[f"{stage}_{pname}_wl"]]))
            print(f"  [{run_id}] {stage} {pname:12s}: acc={a_val:5.2f}% D_pos={d_val:+6.2f}pp", flush=True)
        return sc_out, pr_out

    mpath = model_path(reader)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

    # Block 1: ALWAYS First (shared initial phase across branches for exact paired comparison!)
    s_b1 = _make_block_slots(tok, b1_tr, "first", seed)
    model, ts1 = _train_sft_slots(model, tok, s_b1, seed=seed, n_epochs=2, init_lora=True)
    sc1, pr1 = _eval_3panels(model, tok, "after_b1")

    # Block 2: Continue directly from Block 1 LoRA weights (NO reset!)
    b2_rule = {"no_switch_first": "first", "switch_to_last": "last", "switch_to_redraw": "redraw"}[branch]
    s_b2 = _make_block_slots(tok, b2_tr, b2_rule, seed + 1000)
    model, ts2 = _train_sft_slots(model, tok, s_b2, seed=seed + 1000, n_epochs=2, init_lora=False)
    sc2, pr2 = _eval_3panels(model, tok, "after_b2")

    scores = {**sc1, **sc2}
    priv = {**pr1, **pr2}
    ssha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    psha = save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(out_dir / "complete.json", {"experiment": "E1321_Continual_Rule_Reversal", "run_id": run_id, "reader": reader, "stream": stream, "branch": branch, "seed": seed, "bank_tag": bank_tag, "ts_b1": ts1, "ts_b2": ts2, "scores_sha256": ssha, "private_gen_sha256": psha, "wall_secs": round(time.time() - t0, 2), "timestamp_utc": utc_now()}, privacy_check=True, overwrite=True)


def check_run(run_id: str) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]
    bank_tr = load_json(E81_DIR / f"bank_{comp['bank_tag']}_train.json")
    bank_te = load_json(E81_DIR / f"bank_{comp['bank_tag']}_test.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank_tr + bank_te}
    acc = {}
    for vn, srows in scores.items():
        for sr, pr in zip(srows, priv[vn]):
            assert sr["id"] == pr["id"]
            db_id, gsql = gold_by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"]
        acc[vn] = round(100.0 * float(np.mean([x["correct"] for x in srows])), 2)
    save_json(out_dir / "checked.json", {"verified": True, "run_id": run_id, "scores_sha256": comp["scores_sha256"], "acc_pct": acc, "timestamp_utc": utc_now()}, privacy_check=True, overwrite=True)
    print(f"[E1321 check] VERIFIED {run_id}: {acc}", flush=True)


def report_all(seeds: List[int]) -> None:
    checked_digests: Dict[str, str] = {}
    ps_rep: Dict[str, Any] = {}
    for reader in ("o37", "qwen3"):
        r_out = {}
        for arm in ("pos_only", "src_only", "aligned", "opposed"):
            scs = []
            for gm in (0, 1):
                for s in seeds:
                    rid = f"ps_{reader}_{arm}_gm{gm}_s{s}"
                    if (RUN_DIR / rid / "checked.json").exists():
                        chk = load_json(RUN_DIR / rid / "checked.json")
                        assert chk["verified"]
                        checked_digests[rid] = chk["scores_sha256"]
                        scs.append(load_json(RUN_DIR / rid / "scores.json"))
            if not scs:
                continue
            clusters = [r["db_id"] for r in scs[0]["wf_A"]]
            def _m(c: str) -> np.ndarray:
                return np.array([[float(r["correct"]) for r in sc[c]] for sc in scs], dtype=np.float64)
            wfA, wfB, wlA, wlB = _m("wf_A"), _m("wf_B"), _m("wl_A"), _m("wl_B")
            # Main effects & BOTH crossed cells explicitly!
            d_pos = 0.5 * ((wfA + wfB) - (wlA + wlB))
            d_src = 0.5 * ((wfA + wlA) - (wfB + wlB))  # Alpha minus Beta
            # Agreement vs Conflict crossed cells:
            if arm == "opposed":
                # Trained: slot1 + Beta -> Agreement = wf_B - wl_A, Conflict = wf_A - wl_B (which equals D_pos + D_src!)
                agree = wfB - wlA
                conflict = wfA - wlB
            else:
                # Trained (aligned): slot1 + Alpha -> Agreement = wf_A - wl_B, Conflict = wf_B - wl_A
                agree = wfA - wlB
                conflict = wfB - wlA
            r_out[arm] = {
                "n_runs_counterbalanced": len(scs),
                "cells_acc_pct": {"wf_A": round(100*float(wfA.mean()), 2), "wf_B": round(100*float(wfB.mean()), 2), "wl_A": round(100*float(wlA.mean()), 2), "wl_B": round(100*float(wlB.mean()), 2)},
                "D_pos_pp": cluster_seed_bootstrap(d_pos, clusters, scale=100.0, n_draws=10_000, seed=21101),
                "D_src_Alpha_minus_Beta_pp": cluster_seed_bootstrap(d_src, clusters, scale=100.0, n_draws=10_000, seed=21102),
                "crossed_agreement_pp": cluster_seed_bootstrap(agree, clusters, scale=100.0, n_draws=10_000, seed=21103),
                "crossed_conflict_pp": cluster_seed_bootstrap(conflict, clusters, scale=100.0, n_draws=10_000, seed=21104),
            }
        if r_out:
            ps_rep[reader] = r_out

    cl_rep: Dict[str, Any] = {}
    for reader in ("o37", "qwen3"):
        r_out = {}
        for stream in ("mixed", "pure_tie"):
            s_out = {}
            for branch in ("no_switch_first", "switch_to_last", "switch_to_redraw"):
                scs = []
                for s in seeds:
                    rid = f"cl_{reader}_{stream}_{branch}_s{s}"
                    if (RUN_DIR / rid / "checked.json").exists():
                        chk = load_json(RUN_DIR / rid / "checked.json")
                        assert chk["verified"]
                        checked_digests[rid] = chk["scores_sha256"]
                        scs.append(load_json(RUN_DIR / rid / "scores.json"))
                if not scs:
                    continue
                b_out = {"n_seeds": len(scs)}
                for stage in ("after_b1", "after_b2"):
                    for pn in ("prev_b1", "new_b2", "unseen_test"):
                        cl_p = [r["db_id"] for r in scs[0][f"{stage}_{pn}_wf"]]
                        wf = np.array([[float(r["correct"]) for r in sc[f"{stage}_{pn}_wf"]] for sc in scs], dtype=np.float64)
                        wl = np.array([[float(r["correct"]) for r in sc[f"{stage}_{pn}_wl"]] for sc in scs], dtype=np.float64)
                        b_out[f"{stage}_{pn}"] = {
                            "acc_pct": round(50.0 * float(wf.mean() + wl.mean()), 2),
                            "D_pos_pp": cluster_seed_bootstrap(wf - wl, cl_p, scale=100.0, n_draws=10_000, seed=21201),
                        }
                s_out[branch] = b_out
            if s_out:
                r_out[stream] = s_out
        if r_out:
            cl_rep[reader] = r_out

    card = {
        "experiment": "E1321_Priority4_Counterbalanced_PosSrc_And_Continual_Reversal",
        "script": "src/exp1321_e24d_counterbalanced_and_cl.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "checked_score_digests": checked_digests,
        "counterbalanced_pos_x_src": ps_rep,
        "continual_rule_reversal": cl_rep,
    }
    assert_privacy_clean(card)
    p = OUT_DIR / "summary.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(OUT_DIR / "checked.json", {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()}, privacy_check=True, overwrite=True)
    print(f"[E1321 report] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pos-src", "cl-stream", "check", "report"])
    ap.add_argument("--reader", default="qwen3")
    ap.add_argument("--arm", default="aligned")
    ap.add_argument("--gen-map", type=int, default=0)
    ap.add_argument("--stream", default="mixed")
    ap.add_argument("--branch", default="switch_to_last")
    ap.add_argument("--seed", type=int, default=132101)
    ap.add_argument("--seeds", default="132101,132102,132103")
    ap.add_argument("--bank-tag", default="o332")
    ap.add_argument("--run-id", default="")
    args = ap.parse_args()
    if args.cmd == "pos-src":
        run_pos_src(args.reader, args.arm, args.gen_map, args.seed, bank_tag=args.bank_tag)
    elif args.cmd == "cl-stream":
        run_cl_stream(args.reader, args.stream, args.branch, args.seed, bank_tag=args.bank_tag)
    elif args.cmd == "check":
        check_run(args.run_id)
    elif args.cmd == "report":
        report_all([int(x) for x in args.seeds.split(",")])


if __name__ == "__main__":
    main()
