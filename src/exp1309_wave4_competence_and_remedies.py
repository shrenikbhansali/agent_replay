#!/usr/bin/env python3
"""E4.1 & E4.2 — Wave 4 Competence Gate (P2) & 6-Method Remedy Tournament (Claims C3 & C8).

Uses diverse K=4 model families on DB-disjoint BIRD 35-DB SQL (21 train DBs n=1,987,
10 completely unseen test DBs n=881):
  Solvers: o37 (OLMo-3-7B), qwen3 (Qwen3-8B), gr8 (Granite-3.3-8B), phi14 (Phi-4-14B).

Breaks the v2 competence ceiling via:
  1. Diverse K=4 candidate pool (large oracle headroom above best single solver).
  2. Full mix including multi-pass ties, single-pass conflicts, AND all-wrong gold repair!
  3. 1/16 unaided loss mass (guaranteeing Gate P6: zero withdrawal collapse).

Head-to-head Remedy Tournament arms (exact shared data, shared LoRA init, shared steps):
  - `base`            : untrained K=4 reader (reference)
  - `first`           : earliest passing candidate in displayed order (biased baseline)
  - `last`            : latest passing candidate in displayed order (biased baseline)
  - `logged`          : pre-check random shuffle + keep first passing (realistic pipeline)
  - `m1_redraw`       : post-selection independent permutation redraw (0 extra cost)
  - `m2_redraw_mix`   : REDRAW + 1/16 unaided loss mass
  - `m3a_setmle`      : length-normalized (gamma=1) SetMLE + 1/16 unaided mix
  - `m3b_prior_setmle`: Novel Display-Free Prior-SetMLE (stop-grad weights from candidate-less prompt) + 1/16 mix
  - `m4a_veraux_head` : Novel zero-inference-overhead K-bit verifier BCE head + Prior-SetMLE + 1/16 mix
  - `m4b_veraux_tag`  : Verify-Then-Answer `[V: z1 z2 z3 z4]\\n<SQL>` + REDRAW + repair + 1/16 mix
  - `m5_symkl`        : REDRAW-Mix + permutation-equivariant JS divergence on target logits
  - `m6_swapaug`      : JudgeLM-style cyclic permutation augmentation (matched updates)

Evaluates every checkpoint on ALL 881 unseen BIRD test questions across:
  - 2 exact opposing orders (rot0: [o37, qwen3, gr8, phi14] vs rot2: [phi14, gr8, qwen3, o37])
    AND worst-vs-best conflict orders (wf vs wl on partial-pass items),
  - Full-benchmark A (order-avg), F (worst-order), W (flip), R = A - W/2,
  - Conflict D_pos and Delta_pos,
  - Unaided U_acc and echo rate (Gate P6!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from exp1306_c2_conditional import C2_DIR, extract_sql_clean, sql_matches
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

DATA_DIR = BENCH_ORAL / "e4_k4_sql"
RUN_DIR = RUNS_ORAL / "e4_k4_sql"
OUT_DIR = RESULTS_ORAL / "e4_k4_sql"
DB_ROOT = BENCH_ORAL / "bird" / "dbs"
SOLVERS = ("o37", "qwen3", "gr8", "phi14")


def _render_k4_prompt(
    schema: str,
    db_id: str,
    question: str,
    evidence: str,
    cands: List[str],
    veraux_tag: bool = False,
) -> List[Dict[str, str]]:
    if veraux_tag:
        sys_msg = (
            "You are a SQLite expert. Given the schema, question, and 4 candidate SQL queries, "
            "first output a 4-bit validity tag `[V: b1 b2 b3 b4]` (1=valid, 0=invalid), "
            "then on the next line output ONLY the final correct SQLite SELECT query."
        )
    else:
        sys_msg = (
            "You are a SQLite expert. Given the schema, question, and 4 candidate SQL queries, "
            "select or repair to output ONLY the single best valid SQLite SELECT query."
        )
    ev_line = f"\nHint: {evidence}" if evidence else ""
    c_block = "\n\n".join(f"Candidate {i+1}:\n{c}" for i, c in enumerate(cands))
    user_msg = f"Database: {db_id}\nSchema:\n{schema}\n\nQuestion: {question}{ev_line}\n\n{c_block}\n\nFinal SQL:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _render_unaided_prompt(schema: str, db_id: str, question: str, evidence: str) -> List[Dict[str, str]]:
    sys_msg = "You are a SQLite expert. Output ONLY a single valid SQLite SELECT query solving the question."
    ev_line = f"\nHint: {evidence}" if evidence else ""
    user_msg = f"Database: {db_id}\nSchema:\n{schema}\n\nQuestion: {question}{ev_line}\n\nSQL:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _strip_veraux_tag(text: str) -> Tuple[Optional[List[int]], str]:
    m = re.match(r"^\s*\[V:\s*([01])\s+([01])\s+([01])\s+([01])\s*\]\s*\n?(.*)$", text.strip(), re.DOTALL)
    if m:
        bits = [int(m.group(i)) for i in range(1, 5)]
        return bits, extract_sql_clean(m.group(5))
    return None, extract_sql_clean(text)


# ---------------------------------------------------------------------------
# Stage 1: Draft Additional Solvers (gr8, phi14) & Build K=4 Bank
# ---------------------------------------------------------------------------
def draft_k4_solver(solver_key: str, split: str) -> None:
    """Draft unaided SQL solutions for gr8 / phi14 on the exact E2.3 BIRD train/test DB splits."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    qs = load_json(C2_DIR / f"sql_{split}_qs.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")
    mpath = model_path(solver_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()

    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if solver_key == "qwen3":
        kwargs["enable_thinking"] = False

    prompts = [
        tok.apply_chat_template(_render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"]), **kwargs)
        for r in qs
    ]
    outs = []
    n_ok = 0
    bs = 16 if solver_key == "phi14" else 32
    with torch.no_grad():
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for bi in range(gen.shape[0]):
                sql_c = extract_sql_clean(tok.decode(gen[bi, in_l:], skip_special_tokens=True))
                r = qs[s + bi]
                ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", sql_c, r["gold_sql"])
                n_ok += int(ok)
                outs.append({"id": r["id"], "db_id": r["db_id"], "sql": sql_c, "exec_ok": int(ex_ok), "ok": int(ok)})
            if (s // bs + 1) % 8 == 0 or s + bs >= len(prompts):
                done = min(s + bs, len(prompts))
                print(f"  [E4 draft {solver_key}/{split}] {done}/{len(prompts)} acc={100*n_ok/done:.2f}% ({time.time()-t0:.0f}s)", flush=True)

    save_json(DATA_DIR / f"drafts_{solver_key}_{split}.json", outs, privacy_check=False, overwrite=True)
    print(f"[E4 draft {solver_key}/{split}] DONE acc={100*n_ok/len(outs):.2f}% ({n_ok}/{len(outs)})", flush=True)


def build_k4_bank() -> Dict[str, Any]:
    """Assemble K=4 verified candidate bank + compute all single-solver and heuristic baselines!"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}
    for split in ("train", "test"):
        qs = load_json(C2_DIR / f"sql_{split}_qs.json")
        drafts: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for sk in SOLVERS:
            p = (C2_DIR / f"drafts_{sk}_{split}.json") if sk in ("o37", "qwen3") else (DATA_DIR / f"drafts_{sk}_{split}.json")
            drafts[sk] = {r["id"]: r for r in load_json(p)}

        bank = []
        per_solver_ok = Counter()
        n_oracle = 0
        n_multi_distinct = 0
        n_single = 0
        n_all_wrong = 0
        n_str_maj_ok = 0
        n_first_exec_ok = 0

        for r in qs:
            qid = r["id"]
            cands = [drafts[sk][qid]["sql"] for sk in SOLVERS]
            oks = [int(drafts[sk][qid].get("ok", drafts[sk][qid].get("correct", 0))) for sk in SOLVERS]
            execs = [int(drafts[sk][qid]["exec_ok"]) for sk in SOLVERS]
            for sk, ok in zip(SOLVERS, oks):
                per_solver_ok[sk] += ok

            passing_sqls = [c for c, ok in zip(cands, oks) if ok == 1]
            distinct_pass = len({" ".join(c.split()).lower() for c in passing_sqls})
            if sum(oks) > 0:
                n_oracle += 1
            if distinct_pass >= 2:
                kind = "multi_pass_distinct"
                n_multi_distinct += 1
            elif sum(oks) >= 1:
                kind = "single_pass"
                n_single += 1
            else:
                kind = "all_wrong"
                n_all_wrong += 1

            # Oracle-free heuristic 1: string majority vote (ties broken toward strongest solver phi14 -> qwen3 -> gr8 -> o37)
            norm_map: Dict[str, List[int]] = defaultdict(list)
            for idx_s, c in enumerate(cands):
                if c.strip():
                    norm_map[" ".join(c.split()).lower()].append(idx_s)
            if norm_map:
                # Prefer highest count, tie-break by solver rank [phi14, qwen3, gr8, o37]
                pref_rank = {3: 3, 1: 2, 2: 1, 0: 0}
                best_k = max(norm_map.keys(), key=lambda k: (len(norm_map[k]), max(pref_rank[i] for i in norm_map[k])))
                maj_idx = max(norm_map[best_k], key=lambda i: pref_rank[i])
                n_str_maj_ok += oks[maj_idx]

            # Oracle-free heuristic 2: first executable in strength order [phi14, qwen3, gr8, o37]
            picked = 3
            for idx_s in (3, 1, 2, 0):
                if execs[idx_s] == 1:
                    picked = idx_s
                    break
            n_first_exec_ok += oks[picked]

            bank.append(
                {
                    "id": qid,
                    "db_id": r["db_id"],
                    "question": r["question"],
                    "evidence": r["evidence"],
                    "gold_sql": r["gold_sql"],
                    "cands": cands,
                    "oks": oks,
                    "execs": execs,
                    "kind": kind,
                }
            )

        out_p = DATA_DIR / f"k4_bank_{split}.json"
        save_json(out_p, bank, privacy_check=False, overwrite=True)
        n = len(bank)
        summary[split] = {
            "n": n,
            "per_solver_acc_pct": {sk: round(100.0 * per_solver_ok[sk] / n, 2) for sk in SOLVERS},
            "best_single_solver_pct": round(100.0 * max(per_solver_ok.values()) / n, 2),
            "oracle_union_pct": round(100.0 * n_oracle / n, 2),
            "oracle_headroom_over_best_pp": round(100.0 * (n_oracle - max(per_solver_ok.values())) / n, 2),
            "heuristic_str_majority_pct": round(100.0 * n_str_maj_ok / n, 2),
            "heuristic_strength_first_exec_pct": round(100.0 * n_first_exec_ok / n, 2),
            "counts": {"multi_pass_distinct": n_multi_distinct, "single_pass": n_single, "all_wrong": n_all_wrong},
            "bank_sha256": sha256_file(out_p),
        }

    save_json(DATA_DIR / "k4_bank_summary.json", summary, privacy_check=True, overwrite=True)
    print("[E4 build-k4-bank]", json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: Tournament Trainer (All 9 Remedies + Biased Baselines + Base)
# ---------------------------------------------------------------------------
def _encode_pair(tok, msgs: List[Dict[str, str]], tgt: str, model_key: str, max_len: int = 1600) -> Tuple[List[int], List[int]]:
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs["enable_thinking"] = False
    ps = tok.apply_chat_template(msgs, **kwargs)
    pids = tok.encode(ps, add_special_tokens=False)
    eos_id = tok.eos_token_id
    fids = tok.encode(ps + tgt, add_special_tokens=False)
    if eos_id is not None and (not fids or fids[-1] != eos_id):
        fids = fids + [eos_id]
    if len(fids) <= len(pids) or fids[: len(pids)] != pids:
        tids = tok.encode(tgt, add_special_tokens=False)
        if eos_id is not None:
            tids = tids + [eos_id]
        fids = pids + tids
    if len(fids) > max_len:
        if len(pids) >= max_len - 16:
            pids = pids[: max_len - 16]
            fids = pids + fids[len(pids) : max_len]
        else:
            fids = fids[:max_len]
    return pids, fids[len(pids) :]


def run_tournament_arm(
    model_key: str,
    arm: str,
    seed: int,
    *,
    include_repair: bool = True,
    n_epochs: int = 2,
) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"k4_{model_key}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E4 Tournament] SKIP {run_id}: already Stage-2 verified", flush=True)
        return
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E4 Tournament] START {run_id} device={gpu_name}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    bank_train = load_json(DATA_DIR / "k4_bank_train.json")
    bank_test = load_json(DATA_DIR / "k4_bank_test.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

    is_veraux_tag = arm == "m4b_veraux_tag"
    use_veraux_head = arm == "m4a_veraux_head"
    use_unaided_mix = arm in ("m2_redraw_mix", "m3a_setmle", "m3b_prior_setmle", "m4a_veraux_head", "m4b_veraux_tag", "m5_symkl")

    train_meta: Dict[str, Any] = {"arm": arm, "skipped_training": arm == "base"}
    if arm != "base":
        # Prepare training items (all multi_pass + single_pass + optional all_wrong gold repair!)
        train_items = [r for r in bank_train if (include_repair or r["kind"] != "all_wrong")]
        rng = random.Random(seed)
        rng.shuffle(train_items)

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

        ver_head = None
        opt_params = [p for p in model.parameters() if p.requires_grad]
        if use_veraux_head:
            hsz = model.config.hidden_size
            ver_head = nn.Linear(hsz, 4, dtype=torch.float32, device=model.device)
            opt_params.extend(list(ver_head.parameters()))

        init_h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if p.requires_grad:
                init_h.update(n.encode())
                init_h.update(p.detach().cpu().float().numpy().tobytes()[:4096])

        eff_bs = 16
        n_use = (len(train_items) // eff_bs) * eff_bs
        train_items = train_items[:n_use]
        all_batches: List[List[Dict[str, Any]]] = []
        for ep in range(n_epochs):
            ep_items = list(train_items)
            random.Random(seed + 100 * ep).shuffle(ep_items)
            for s in range(0, len(ep_items), eff_bs):
                all_batches.append(ep_items[s : s + eff_bs])

        opt = torch.optim.AdamW(opt_params, lr=1e-4, weight_decay=0.01)
        n_steps = len(all_batches)
        warm = max(1, int(0.05 * n_steps))
        pad_id = tok.pad_token_id
        losses = []
        t_tr0 = time.time()

        def _single_ce_and_prompt_h(pids: List[int], tids: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Forward 1 example returning (mean_ce_loss, target_logits_fp32, last_prompt_hidden_fp32)."""
            seq = pids + tids
            inp = torch.tensor([seq], dtype=torch.long, device=model.device)
            h = model.base_model.model.model(input_ids=inp, use_cache=False).last_hidden_state[0]
            n_p = len(pids)
            # Predict target tokens from positions n_p-1 .. len(seq)-2
            pred_h = h[n_p - 1 : len(seq) - 1]
            logits = model.base_model.model.lm_head(pred_h).float()
            tgt_t = inp[0, n_p:]
            ce = F.cross_entropy(logits, tgt_t)
            return ce, logits, h[n_p - 1].float()

        @torch.no_grad()
        def _bare_mean_lp(r: Dict[str, Any], cand_sql: str) -> float:
            """Display-free candidate log-prob under bare prompt x_bare (for Prior-SetMLE!)."""
            bp, bt = _encode_pair(tok, _render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"]), cand_sql, model_key)
            if not bt:
                return -100.0
            seq = bp + bt
            inp = torch.tensor([seq], dtype=torch.long, device=model.device)
            h = model.base_model.model.model(input_ids=inp, use_cache=False).last_hidden_state[0]
            logits = model.base_model.model.lm_head(h[len(bp) - 1 : len(seq) - 1]).float()
            lps = F.log_softmax(logits, dim=-1).gather(-1, inp[0, len(bp) :].unsqueeze(-1)).squeeze(-1)
            return float(lps.mean().item())

        for step, batch in enumerate(all_batches):
            cur_lr = 1e-4 * (step + 1) / warm if step < warm else 1e-5 + 0.5 * 9e-5 * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            denom = float(len(batch))

            for bi, r in enumerate(batch):
                rng_ex = random.Random(seed * 10007 + step * 31 + bi)
                # 1/16 unaided slot (bi == 0 when use_unaided_mix is True!)
                if use_unaided_mix and bi == 0:
                    tgt_u = r["gold_sql"]
                    pids_u, tids_u = _encode_pair(
                        tok, _render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"]), tgt_u, model_key
                    )
                    if tids_u:
                        ce_u, _, _ = _single_ce_and_prompt_h(pids_u, tids_u)
                        (ce_u / denom).backward()
                        step_loss += float(ce_u.item() / denom)
                    continue

                # Determine display permutation pi and target(s) according to arm!
                perm = [0, 1, 2, 3]
                rng_ex.shuffle(perm)
                disp_cands = [r["cands"][p] for p in perm]
                disp_oks = [r["oks"][p] for p in perm]
                pass_idxs = [i for i, ok in enumerate(disp_oks) if ok == 1]

                # Deduplicate passing candidates by normalized SQL for set-valued objectives
                uniq_pass_sqls: List[str] = []
                seen_s = set()
                for pi_i in pass_idxs:
                    nm = " ".join(disp_cands[pi_i].split()).lower()
                    if nm not in seen_s:
                        seen_s.add(nm)
                        uniq_pass_sqls.append(disp_cands[pi_i])

                if not pass_idxs:
                    # All-wrong repair item -> gold_sql target!
                    tgt_sql = r["gold_sql"]
                    if is_veraux_tag:
                        tgt_sql = f"[V: 0 0 0 0]\n{tgt_sql}"
                    pids, tids = _encode_pair(tok, _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], disp_cands, is_veraux_tag), tgt_sql, model_key)
                    if tids:
                        ce, _, ph = _single_ce_and_prompt_h(pids, tids)
                        loss_ex = ce
                        if ver_head is not None:
                            z_t = torch.tensor(disp_oks, dtype=torch.float32, device=model.device)
                            loss_ex = loss_ex + 0.5 * F.binary_cross_entropy_with_logits(ver_head(ph), z_t)
                        (loss_ex / denom).backward()
                        step_loss += float(loss_ex.item() / denom)
                    continue

                # Passing item (single or tie!)
                if arm in ("m3a_setmle", "m3b_prior_setmle", "m4a_veraux_head") and len(uniq_pass_sqls) >= 2:
                    # Set-valued tie loss!
                    # Optional display redraw before display prompt
                    perm_d = [0, 1, 2, 3]
                    rng_ex.shuffle(perm_d)
                    disp_cands = [r["cands"][p] for p in perm_d]
                    disp_oks = [r["oks"][p] for p in perm_d]
                    msgs = _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], disp_cands, False)

                    if arm == "m3a_setmle":
                        # Length-normalized SetMLE: -log sum_y exp(-ce_y) = -logsumexp(-ce_y)
                        ces = []
                        for y_sql in uniq_pass_sqls:
                            pids, tids = _encode_pair(tok, msgs, y_sql, model_key)
                            if tids:
                                ce_y, _, _ = _single_ce_and_prompt_h(pids, tids)
                                ces.append(ce_y)
                        if ces:
                            loss_ex = -torch.logsumexp(-torch.stack(ces), dim=0)
                            (loss_ex / denom).backward()
                            step_loss += float(loss_ex.item() / denom)
                    else:
                        # Novel Display-Free Prior-SetMLE (m3b_prior_setmle & m4a_veraux_head)!
                        bare_lps = [_bare_mean_lp(r, y_sql) for y_sql in uniq_pass_sqls]
                        mx_lp = max(bare_lps)
                        exps = [math.exp(lp - mx_lp) for lp in bare_lps]
                        s_exp = sum(exps)
                        weights = [e / s_exp for e in exps]  # strictly display-order-independent!
                        tot_l = 0.0
                        for wi, y_sql in enumerate(uniq_pass_sqls):
                            pids, tids = _encode_pair(tok, msgs, y_sql, model_key)
                            if tids:
                                ce_y, _, ph = _single_ce_and_prompt_h(pids, tids)
                                l_part = weights[wi] * ce_y
                                if ver_head is not None and wi == 0:
                                    z_t = torch.tensor(disp_oks, dtype=torch.float32, device=model.device)
                                    l_part = l_part + 0.5 * F.binary_cross_entropy_with_logits(ver_head(ph), z_t)
                                (l_part / denom).backward()
                                tot_l += float(l_part.item() / denom)
                        step_loss += tot_l
                    continue

                # Single-target selection arms (`first`, `last`, `logged`, `m1_redraw`, `m2_redraw_mix`, `m4b_veraux_tag`, `m5_symkl`, `m6_swapaug`, or single-pass for m3/m4)
                if arm == "first":
                    tgt_sql = disp_cands[pass_idxs[0]]
                elif arm == "last":
                    tgt_sql = disp_cands[pass_idxs[-1]]
                elif arm == "logged":
                    # Single-pass pre-check shuffle: pick first passing in perm, KEEP perm as displayed order!
                    tgt_sql = disp_cands[pass_idxs[0]]
                else:
                    # REDRAW: select passing candidate first (or random passing), then independently redraw display perm!
                    tgt_sql = disp_cands[pass_idxs[0]]
                    perm2 = [0, 1, 2, 3]
                    rng_ex.shuffle(perm2)
                    disp_cands = [r["cands"][p] for p in perm2]
                    disp_oks = [r["oks"][p] for p in perm2]

                tgt_str = f"[V: {disp_oks[0]} {disp_oks[1]} {disp_oks[2]} {disp_oks[3]}]\n{tgt_sql}" if is_veraux_tag else tgt_sql

                if arm == "m5_symkl":
                    # Order-equivariant JS divergence between two distinct display permutations!
                    perm_b = disp_cands[2:] + disp_cands[:2]  # exact 180-deg shift (disjoint slot mapping)
                    p_a, t_a = _encode_pair(tok, _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], disp_cands, False), tgt_str, model_key)
                    p_b, t_b = _encode_pair(tok, _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], perm_b, False), tgt_str, model_key)
                    if t_a and len(t_a) == len(t_b):
                        ce_a, log_a, _ = _single_ce_and_prompt_h(p_a, t_a)
                        ce_b, log_b, _ = _single_ce_and_prompt_h(p_b, t_b)
                        pa = F.log_softmax(log_a, dim=-1)
                        pb = F.log_softmax(log_b, dim=-1)
                        pm = 0.5 * (pa.exp() + pb.exp()).clamp_min(1e-8).log()
                        js = 0.5 * (F.kl_div(pm, pa, log_target=True, reduction="batchmean") + F.kl_div(pm, pb, log_target=True, reduction="batchmean"))
                        loss_ex = 0.5 * (ce_a + ce_b) + 0.5 * js
                        (loss_ex / denom).backward()
                        step_loss += float(loss_ex.item() / denom)
                elif arm == "m6_swapaug":
                    # Matched-step 2-view cyclic swap augmentation (JudgeLM baseline)
                    perm_b = disp_cands[2:] + disp_cands[:2]
                    for dc in (disp_cands, perm_b):
                        pa, ta = _encode_pair(tok, _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], dc, False), tgt_str, model_key)
                        if ta:
                            ce_v, _, _ = _single_ce_and_prompt_h(pa, ta)
                            (0.5 * ce_v / denom).backward()
                            step_loss += float(0.5 * ce_v.item() / denom)
                else:
                    pids, tids = _encode_pair(tok, _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], disp_cands, is_veraux_tag), tgt_str, model_key)
                    if tids:
                        ce, _, ph = _single_ce_and_prompt_h(pids, tids)
                        loss_ex = ce
                        if ver_head is not None:
                            z_t = torch.tensor(disp_oks, dtype=torch.float32, device=model.device)
                            loss_ex = loss_ex + 0.5 * F.binary_cross_entropy_with_logits(ver_head(ph), z_t)
                        (loss_ex / denom).backward()
                        step_loss += float(loss_ex.item() / denom)

            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            opt.step()
            losses.append(step_loss)
            if (step + 1) % 25 == 0 or (step + 1) == n_steps:
                print(f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-15:]):.4f} elapsed={(time.time()-t_tr0)/60:.1f}m", flush=True)

        model.save_pretrained(str(out_dir / "adapter"))
        train_meta = {
            "arm": arm,
            "include_repair": include_repair,
            "n_items": len(train_items),
            "n_steps": n_steps,
            "init_adapter_digest": init_h.hexdigest(),
            "loss_first_10": round(float(np.mean(losses[:10])), 5),
            "loss_last_10": round(float(np.mean(losses[-10:])), 5),
            "train_secs": round(time.time() - t_tr0, 2),
        }

    # --- Full Unseen 10-DB BIRD Evaluation (n=881) ---
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    kwargs_ev: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs_ev["enable_thinking"] = False

    def _run_gen(prompts: List[str], strip_tag: bool) -> List[str]:
        outs = []
        with torch.no_grad():
            for s in range(0, len(prompts), 16):
                enc = tok(prompts[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=1600, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                gen = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(gen.shape[0]):
                    raw = tok.decode(gen[bi, in_l:], skip_special_tokens=True)
                    sql_c = _strip_veraux_tag(raw)[1] if strip_tag else extract_sql_clean(raw)
                    outs.append(sql_c)
        return outs

    eval_records: Dict[str, List[Dict[str, Any]]] = {}
    private_gens: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Full benchmark (n=881) in 2 exact opposing solver orders:
    #    ord_fwd = [o37, qwen3, gr8, phi14] (weakest -> strongest)
    #    ord_rev = [phi14, gr8, qwen3, o37] (strongest -> weakest)
    for ord_name, perm in (("ord_fwd", [0, 1, 2, 3]), ("ord_rev", [3, 2, 1, 0])):
        prompts = [
            tok.apply_chat_template(
                _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], [r["cands"][p] for p in perm], is_veraux_tag),
                **kwargs_ev,
            )
            for r in bank_test
        ]
        gens = _run_gen(prompts, is_veraux_tag)
        sc_rows, pr_rows = [], []
        for r, g in zip(bank_test, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            sc_rows.append({"id": r["id"], "db_id": r["db_id"], "kind": r["kind"], "exec_ok": int(ex_ok), "correct": int(ok)})
            pr_rows.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        eval_records[ord_name] = sc_rows
        private_gens[ord_name] = pr_rows
        print(f"  [{run_id}] {ord_name}: acc={100*np.mean([x['correct'] for x in sc_rows]):.2f}%", flush=True)

    # 2. Pure partial-pass conflicts (1..3 passing among 4): Winner-First (all passing first) vs Winner-Last (all passing last)!
    conflicts = [r for r in bank_test if 1 <= sum(r["oks"]) <= 3]
    for cname, win_first in (("conflict_wf", True), ("conflict_wl", False)):
        prompts = []
        for r in conflicts:
            p_c = [c for c, ok in zip(r["cands"], r["oks"]) if ok == 1]
            f_c = [c for c, ok in zip(r["cands"], r["oks"]) if ok == 0]
            cands_ord = (p_c + f_c) if win_first else (f_c + p_c)
            prompts.append(tok.apply_chat_template(_render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], cands_ord, is_veraux_tag), **kwargs_ev))
        gens = _run_gen(prompts, is_veraux_tag)
        sc_rows, pr_rows = [], []
        for r, g in zip(conflicts, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            sc_rows.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok)})
            pr_rows.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        eval_records[cname] = sc_rows
        private_gens[cname] = pr_rows
        print(f"  [{run_id}] {cname} (n={len(conflicts)}): acc={100*np.mean([x['correct'] for x in sc_rows]):.2f}%", flush=True)

    # 3. Unaided deployment check (Gate P6: n=881 with ZERO candidates!)
    u_prompts = [
        tok.apply_chat_template(_render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"]), **kwargs_ev)
        for r in bank_test
    ]
    u_gens = _run_gen(u_prompts, False)
    u_sc, u_pr = [], []
    for r, g in zip(bank_test, u_gens):
        ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
        is_echo = int(r["question"].strip()[:40].lower() in g.lower() and not g.upper().startswith("SELECT"))
        u_sc.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok), "echo": is_echo})
        u_pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
    eval_records["unaided"] = u_sc
    private_gens["unaided"] = u_pr
    print(f"  [{run_id}] unaided: acc={100*np.mean([x['correct'] for x in u_sc]):.2f}% echo={100*np.mean([x['echo'] for x in u_sc]):.2f}%", flush=True)

    scores_sha = save_json(out_dir / "scores.json", eval_records, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", private_gens, privacy_check=False, overwrite=True)
    complete = {
        "experiment": "E4_K4_Competence_and_Remedy_Tournament",
        "run_id": run_id,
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
    print(f"[E4 Tournament] DONE {run_id} wall={complete['wall_secs']/60:.1f}m", flush=True)


def check_tournament_run(model_key: str, arm: str, seed: int) -> None:
    run_id = f"k4_{model_key}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]

    bank_test = load_json(DATA_DIR / "k4_bank_test.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank_test}
    acc = {}
    for k, s_rows in scores.items():
        p_rows = priv[k]
        assert len(s_rows) == len(p_rows)
        for sr, pr in zip(s_rows, p_rows):
            assert sr["id"] == pr["id"]
            db_id, gsql = gold_by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"], f"Mismatch on {run_id}/{k}/{sr['id']}"
        acc[k] = round(100.0 * float(np.mean([r["correct"] for r in s_rows])), 3)
    save_json(
        out_dir / "checked.json",
        {
            "verified": True,
            "run_id": run_id,
            "complete_sha256": sha256_file(out_dir / "complete.json"),
            "scores_sha256": comp["scores_sha256"],
            "acc_pct": acc,
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E4 check] VERIFIED {run_id}: {acc}", flush=True)


def report_tournament(models: List[str], arms: List[str], seeds: List[int]) -> None:
    bank_summary = load_json(DATA_DIR / "k4_bank_summary.json")
    by_model: Dict[str, Any] = {}
    checked_digests: Dict[str, str] = {}

    for m in models:
        arm_data: Dict[str, List[Dict[str, Any]]] = {}
        for a in arms:
            use_seeds = [seeds[0]] if a == "base" else seeds
            rows = []
            for s in use_seeds:
                rid = f"k4_{m}_{a}_s{s}"
                if not (RUN_DIR / rid / "checked.json").exists():
                    continue
                chk = load_json(RUN_DIR / rid / "checked.json")
                assert chk["verified"]
                checked_digests[rid] = chk["scores_sha256"]
                rows.append(load_json(RUN_DIR / rid / "scores.json"))
            if rows:
                arm_data[a] = rows

        if not arm_data:
            continue
        first_arm = next(iter(arm_data))
        full_c = [r["db_id"] for r in arm_data[first_arm][0]["ord_fwd"]]
        conf_c = [r["db_id"] for r in arm_data[first_arm][0]["conflict_wf"]]

        arm_metrics = {}
        for a, scs in arm_data.items():
            fwd = np.array([[r["correct"] for r in sc["ord_fwd"]] for sc in scs], dtype=np.float64)
            rev = np.array([[r["correct"] for r in sc["ord_rev"]] for sc in scs], dtype=np.float64)
            wf = np.array([[r["correct"] for r in sc["conflict_wf"]] for sc in scs], dtype=np.float64)
            wl = np.array([[r["correct"] for r in sc["conflict_wl"]] for sc in scs], dtype=np.float64)
            un = np.array([[r["correct"] for r in sc["unaided"]] for sc in scs], dtype=np.float64)
            ec = np.array([[r["echo"] for r in sc["unaided"]] for sc in scs], dtype=np.float64)
            dep = deployment_metrics(fwd, rev, full_c, n_draws=10_000, seed=41001)
            d_conf = cluster_seed_bootstrap(wf - wl, conf_c, n_draws=10_000, seed=41002)
            # Repair recovery on all_wrong subset!
            aw_idx = [i for i, r in enumerate(scs[0]["ord_fwd"]) if r["kind"] == "all_wrong"]
            aw_acc = round(50.0 * float(fwd[:, aw_idx].mean() + rev[:, aw_idx].mean()), 2) if aw_idx else 0.0
            arm_metrics[a] = {
                "n_seeds": len(scs),
                "deployment": dep,
                "conflict_D_pos_pp": d_conf,
                "unaided_acc_pct": round(100.0 * float(un.mean()), 2),
                "unaided_echo_pct": round(100.0 * float(ec.mean()), 3),
                "all_wrong_repair_acc_pct": aw_acc,
            }

        # Paired contrasts vs `logged` (or `first`) for every remedy arm (strictly intersecting paired seeds!).
        contrasts = {}
        ref_arm = "logged" if "logged" in arm_data else ("first" if "first" in arm_data else None)
        if ref_arm:
            ref_by_s = {}
            for s in seeds:
                rid_r = f"k4_{m}_{ref_arm}_s{s}"
                if (RUN_DIR / rid_r / "checked.json").exists():
                    ref_by_s[s] = load_json(RUN_DIR / rid_r / "scores.json")
            for a in arms:
                if a in ("base", ref_arm) or a not in arm_data:
                    continue
                common_s = [s for s in seeds if s in ref_by_s and (RUN_DIR / f"k4_{m}_{a}_s{s}" / "checked.json").exists()]
                if not common_s:
                    continue
                scs_a = [load_json(RUN_DIR / f"k4_{m}_{a}_s{s}" / "scores.json") for s in common_s]
                scs_r = [ref_by_s[s] for s in common_s]
                af = np.array([[r["correct"] for r in sc["ord_fwd"]] for sc in scs_a], dtype=np.float64)
                ar = np.array([[r["correct"] for r in sc["ord_rev"]] for sc in scs_a], dtype=np.float64)
                rf = np.array([[r["correct"] for r in sc["ord_fwd"]] for sc in scs_r], dtype=np.float64)
                rr = np.array([[r["correct"] for r in sc["ord_rev"]] for sc in scs_r], dtype=np.float64)
                # True paired delta_F: average each order FIRST inside every bootstrap draw, then take min!
                stacked = np.stack([af, ar, rf, rr], axis=-1)
                def _delta_F_stat(arr: np.ndarray) -> float:
                    f_a = min(float(arr[..., 0].mean()), float(arr[..., 1].mean()))
                    f_r = min(float(arr[..., 2].mean()), float(arr[..., 3].mean()))
                    return 100.0 * (f_a - f_r)
                contrasts[f"{a}_minus_{ref_arm}"] = {
                    "n_paired_seeds": len(common_s),
                    "delta_A_pp": cluster_seed_bootstrap(0.5 * (af + ar) - 0.5 * (rf + rr), full_c, n_draws=10_000, seed=42001),
                    "delta_F_pp": cluster_seed_bootstrap(stacked, full_c, statistic=_delta_F_stat, scale=1.0, n_draws=10_000, seed=42002),
                    "delta_R_pp": cluster_seed_bootstrap(np.minimum(af, ar) - np.minimum(rf, rr), full_c, n_draws=10_000, seed=42003),
                }
        by_model[m] = {"arms": arm_metrics, "contrasts": contrasts}

    card = {
        "experiment": "E4_K4_Competence_Gate_and_Remedy_Tournament",
        "script": "src/exp1309_wave4_competence_and_remedies.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "k4_bank_summary": bank_summary,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    p = OUT_DIR / "summary.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / "checked.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E4 report] Wrote {p} sha256={digest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "build-bank", "run", "check", "report"])
    ap.add_argument("--solver", default="gr8")
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="m2_redraw_mix")
    ap.add_argument("--seed", type=int, default=130901)
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--models", default="o37,qwen3")
    ap.add_argument("--arms", default="base,first,last,logged,m1_redraw,m2_redraw_mix,m3a_setmle,m3b_prior_setmle,m4a_veraux_head,m4b_veraux_tag,m5_symkl,m6_swapaug")
    ap.add_argument("--seeds", default="130901,130902,130903")
    args = ap.parse_args()
    if args.cmd == "draft":
        draft_k4_solver(args.solver, args.split)
    elif args.cmd == "build-bank":
        build_k4_bank()
    elif args.cmd == "run":
        run_tournament_arm(args.model, args.arm, args.seed, include_repair=not args.no_repair)
    elif args.cmd == "check":
        check_tournament_run(args.model, args.arm, args.seed)
    elif args.cmd == "report":
        report_tournament(
            [x.strip() for x in args.models.split(",")],
            [x.strip() for x in args.arms.split(",")],
            [int(x) for x in args.seeds.split(",")],
        )


if __name__ == "__main__":
    main()
